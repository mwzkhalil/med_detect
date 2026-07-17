from flask import Flask, request, jsonify, send_file, Response
from flask_cors import CORS
from openai import OpenAI
import base64
import json
import re
import io
import os
import time
import logging
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image

try:
    import fitz  # PyMuPDF — pure Python, no Poppler needed
    _FITZ_AVAILABLE = True
except ImportError:
    _FITZ_AVAILABLE = False

load_dotenv()

# ---------------------------------------------------------------------------
# Logging — traces every step of file processing so issues can be diagnosed.
# Writes to both the console and a rotating-ish app.log file.
# ---------------------------------------------------------------------------
LOG_FILE = Path("app.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger("verifier")
# Quiet the noisy HTTP client libs so our traces stand out
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("werkzeug").setLevel(logging.WARNING)

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = Path("Training_data")
UPLOAD_DIR.mkdir(exist_ok=True)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# OpenRouter vision model for document analysis
OPENROUTER_VISION_MODEL = "google/gemma-4-26b-a4b-it:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB

_openrouter_client = None


def get_openrouter_client() -> OpenAI:
    global _openrouter_client
    if _openrouter_client is None:
        # max_retries=0: the SDK does its own long retry-after waits AND our
        # call_vision_model retries on top, which compounds into huge delays.
        # Disable the SDK's retries so our loop is the single source of truth.
        _openrouter_client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
            max_retries=0,
        )
    return _openrouter_client


DOC_PROMPTS = {
    "physical_exam": """You are verifying a Physical Examination Report / Annual Employee Physical Health Statement for a nursing/medical staff member.

Today's date: {today}

Check for ALL of the following:
1. Tuberculosis Screening Questionnaire - is it present and filled out with YES/NO answers?
2. Habituation Statement - is "Free of Habituation" checked or stated anywhere on the document?
3. Physician Signature - is there a handwritten physician's signature (not just printed/typed text)?
4. Sign, Stamp & Date - ALL THREE must be present:
   - STAMP: A physical rubber ink stamp or embossed seal showing the physician's name, license number, or clinic/practice name. A handwritten signature or printed text does NOT qualify as a stamp. Only mark stamp found if you can clearly see an ink impression or embossed seal.
   - SIGN: A handwritten signature from the physician.
   - DATE: A date must be present AND within 1 year of today ({today}).

CRITICAL RULES:
- Do NOT assume or infer a stamp is present. If you cannot clearly see a rubber stamp impression or embossed seal, set sign_stamp_date.found to false.
- A signature alone is NOT a stamp. They are two separate requirements.
- If the stamp is missing, sign_stamp_date.found must be false and overall_valid must be false.
- Only set overall_valid to true if ALL four items above are present and valid.

Respond ONLY with valid JSON in this exact format:
{{
  "tb_questionnaire": {{"found": true/false, "detail": "brief explanation"}},
  "habituation_statement": {{"found": true/false, "detail": "brief explanation"}},
  "physician_signature": {{"found": true/false, "detail": "brief explanation"}},
  "sign_stamp_date": {{"found": true/false, "stamp_present": true/false, "signature_present": true/false, "within_year": true/false, "date_found": "date if visible or null", "detail": "brief explanation"}},
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "quantiferon_tb": """You are verifying a QuantiFERON TB test result for a nursing/medical staff member.

Today's date: {today}

Rules:
1. Identify the test result - Negative, Positive, or Unknown.
2. If the result is NEGATIVE, it is good to go — set overall_valid to true and needs_review to false.
3. If the result is POSITIVE, flag it for manual review — set overall_valid to false and needs_review to true. Note whether an accompanying Chest X-Ray is present (a positive QuantiFERON + Chest X-Ray may be valid for 10 years, but still requires review).
4. If the result is Unknown/unreadable, set overall_valid to false and needs_review to true.

Respond ONLY with valid JSON in this exact format:
{{
  "result": "Negative" or "Positive" or "Unknown",
  "test_date": "date if visible or null",
  "chest_xray_present": true/false,
  "needs_review": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "mmr": """You are verifying an MMR (Measles, Mumps, Rubella) immunity test result for a nursing/medical staff member.

Today's date: {today}

Check for:
1. Test date - is it within the last 10 years?
2. Rubella result - should be >0.99 (immune). Look for "Rubella" value.
3. Measles / Rubeola result - should be >16.4 (immune). Note: Measles and Rubeola are the same thing.
4. Mumps result - should be >11.5 (immune).

Respond ONLY with valid JSON in this exact format:
{{
  "test_date": "date if visible or null",
  "within_ten_years": true/false,
  "rubella": {{"value": number or null, "result": "Immune/Non-Immune/Unknown", "threshold": 0.99, "passed": true/false}},
  "measles_rubeola": {{"value": number or null, "result": "Immune/Non-Immune/Unknown", "threshold": 16.4, "passed": true/false}},
  "mumps": {{"value": number or null, "result": "Immune/Non-Immune/Unknown", "threshold": 11.5, "passed": true/false}},
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "sure_registry": """You are verifying a Sure Registry check document for a nursing/medical staff member.

Only TWO things are required for this document to be valid:
1. It must be a Sure Registry check document.
2. The staff member's name must be visible.

The registry STATUS (e.g. "Clear" / "Unknown") is NOT required — do not fail the document based on the status value.
Set overall_valid to true when it is a registry document AND the name is visible.

Respond ONLY with valid JSON in this exact format:
{{
  "is_sure_registry": true/false,
  "name_visible": true/false,
  "date_found": "date if visible or null",
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "proof_of_identity": """You are verifying a Proof of Identity document for a nursing/medical staff member.

You may be shown the FRONT side, the BACK side, or BOTH sides of the document.

Today's date: {today}

Check for:
1. Document type (Driver's License, State ID, etc.)
2. Is the FRONT side present (photo, name, ID number)?
3. Is the BACK side present?
4. Is the person's name visible?
5. Is it expired? Check the expiration date vs today.
6. Is it a government-issued photo ID?

Respond ONLY with valid JSON in this exact format:
{{
  "document_type": "type of document",
  "front_present": true/false,
  "back_present": true/false,
  "name_visible": true/false,
  "expiration_date": "date if visible or null",
  "is_expired": true/false,
  "is_government_issued": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "social_security": """You are verifying a Social Security Card for a nursing/medical staff member.

Check for:
1. Is this a Social Security Card?
2. Is the front side present?
3. Is the back side present?
4. Is there a signature on the card?
5. Does the card say "VALID FOR WORK ONLY WITH DHS AUTHORIZATION"? If yes, Employment Authorization (front and back) is required.
6. If a US Passport is provided, the back of the Social Security card and signature are not required.

Respond ONLY with valid JSON in this exact format:
{{
  "is_social_security_card": true/false,
  "front_present": true/false,
  "back_present": true/false,
  "signed": true/false,
  "dhs_authorization_required": true/false,
  "dhs_auth_text_found": "exact text found or null",
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "hha_pca_certificate": """You are verifying an HHA (Home Health Aide) or PCA (Personal Care Aide) Certificate or Registry document for nursing/medical staff.

Only TWO things are required for this document to be valid:
1. It must be an HHA certificate, PCA certificate, or both. (HHA only, PCA only, or both — all are acceptable.)
2. The person's name must be on the document.

A certificate or registry number is OPTIONAL — record it if visible, but it is NOT required for validity.
Set overall_valid to true when it is an HHA/PCA document AND the name is visible.

Respond ONLY with valid JSON in this exact format:
{{
  "document_type": "HHA Certificate" or "PCA Certificate" or "HHA and PCA Certificate" or "Registry" or "Unknown",
  "is_hha_or_pca": true/false,
  "name_visible": true/false,
  "certificate_number": "number if visible or null",
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "orientation": """You are verifying an Orientation document for a nursing/medical staff member (caregiver).

Check for:
1. Is this an orientation completion document?
2. Is the caregiver's name (the employee/participant) present?
3. Is there a caregiver/employee signature?
4. Is there a date?
5. Is there an instructor/trainer signature?

Respond ONLY with valid JSON in this exact format:
{{
  "is_orientation_doc": true/false,
  "caregiver_name_present": true/false,
  "caregiver_signed": true/false,
  "date_present": true/false,
  "instructor_signed": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "i9": """You are verifying an I-9 (Employment Eligibility Verification) form for a nursing/medical staff member.

Check for:
1. Is this an I-9 form?
2. Is Section 1 (Employee) filled out — is the employee's name present?
3. Is Section 1 signed by the employee?

NOTE: Section 2 (Employer) is NOT required for this verification — ignore it.

Respond ONLY with valid JSON in this exact format:
{{
  "is_i9_form": true/false,
  "employee_name_present": true/false,
  "employee_signed": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "doh_102": """You are verifying a DOH-102 form (New York State Department of Health Health Care Worker Acknowledgment) for a nursing/medical staff member.

The DOH-102 must be WET SIGNED (hand-signed by the applicant — not typed or digitally stamped).

Check for ALL of the following:
1. First Name — is the applicant's first name written or printed on the form?
2. Last Name — is the applicant's last name written or printed on the form?
3. Applicant Signature — is there a handwritten (wet) signature from the applicant?
4. Is this clearly a DOH-102 form? (look for NY DOH, Health Care Worker, or form number 102)

Respond ONLY with valid JSON in this exact format:
{{
  "is_doh_102": true/false,
  "first_name_present": true/false,
  "last_name_present": true/false,
  "applicant_signature": true/false,
  "name_found": "full name if visible or null",
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "reference_letter": """You are verifying a Reference Letter for a nursing/medical staff applicant.

Today's date: {today}

Check for ALL of the following:
1. Is this a reference or character letter?
2. Is the applicant's (subject's) name mentioned?
3. Is the reference writer's name visible?
4. Is the reference writer's contact information (phone, email, or address) present?
5. Is the letter signed by the reference writer?
6. Is there a date on the letter?
7. Is it on official letterhead or from a professional source?

Respond ONLY with valid JSON in this exact format:
{{
  "is_reference_letter": true/false,
  "applicant_name_present": true/false,
  "writer_name_present": true/false,
  "contact_info_present": true/false,
  "is_signed": true/false,
  "date_present": true/false,
  "on_letterhead": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "employment_verification": """You are verifying an Employment Verification Letter for a nursing/medical staff applicant.

Today's date: {today}

Check for ALL of the following:
1. Is this an employment verification or work history letter?
2. Is the applicant/employee's name present?
3. Is the employer or company name present?
4. Are dates of employment (start date, end date or "current") mentioned?
5. Is the letter signed or stamped by an employer representative (HR, supervisor, etc.)?
6. Is there contact information for the employer?

Respond ONLY with valid JSON in this exact format:
{{
  "is_employment_verification": true/false,
  "employee_name_present": true/false,
  "employer_name_present": true/false,
  "employment_dates_present": true/false,
  "signed_or_stamped": true/false,
  "contact_info_present": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "paraprofessional_competency": """You are verifying an Initial Paraprofessional Competency document for a nursing/medical staff applicant.

Check for ALL of the following:
1. Is this a Paraprofessional Competency or skills evaluation form?
2. Is the employee/applicant's name present?
3. Is the form signed by the employee?
4. Is there a supervisor or evaluator signature?
5. Is there a date?
6. Are competency items/skills sections filled out (not all blank)?

Respond ONLY with valid JSON in this exact format:
{{
  "is_competency_form": true/false,
  "name_present": true/false,
  "employee_signed": true/false,
  "supervisor_signed": true/false,
  "date_present": true/false,
  "sections_filled": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "hha_pca_application": """You are verifying an HHA (Home Health Aide) or PCA (Personal Care Aide) Job Application form for a nursing/medical staff applicant.

Check for:
1. Is this an HHA or PCA application form?
2. Is the applicant's name filled in?
3. Is the applicant's signature present?
4. Is there a date on the form?

Respond ONLY with valid JSON in this exact format:
{{
  "is_application_form": true/false,
  "applicant_name_present": true/false,
  "applicant_signed": true/false,
  "date_present": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "w4": """You are verifying a W-4 (Employee's Withholding Certificate) federal tax form for a nursing/medical staff member.

Check for:
1. Is this a W-4 form (IRS Employee's Withholding Certificate)?
2. Is the employee's name filled in?
3. Is the employee's signature present?

Respond ONLY with valid JSON in this exact format:
{{
  "is_w4_form": true/false,
  "name_present": true/false,
  "employee_signed": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "direct_deposit": """You are verifying a Direct Deposit Authorization form or a VOID check for a nursing/medical staff member.

Check for ALL of the following:
1. Is this a Direct Deposit form or a voided check?
2. If a form: is the employee's name present?
3. Is a bank routing number visible (9-digit number)?
4. Is a bank account number visible?
5. If it is a form: is there an employee signature?
6. If it is a voided check: is "VOID" written across it?

Respond ONLY with valid JSON in this exact format:
{{
  "document_type": "Direct Deposit Form" or "VOID Check" or "Unknown",
  "name_present": true/false,
  "routing_number_present": true/false,
  "account_number_present": true/false,
  "signed_or_voided": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "employment_authorization": """You are verifying an Employment Authorization Document (EAD Card) — also known as a work permit — for a nursing/medical staff member.

You may be shown the FRONT side, the BACK side, or BOTH sides of the card.

Check for ALL of the following:
1. Is this an Employment Authorization Document / EAD Card / Form I-766?
2. Is the front of the card visible (photo, name, card number)?
3. Is the back of the card visible (signature strip, category code)?
4. Is the employee's name visible?
5. Is there an expiration date — and is it NOT expired as of today {today}?
6. Is the card issued by USCIS / US Government?

Respond ONLY with valid JSON in this exact format:
{{
  "is_ead_card": true/false,
  "front_present": true/false,
  "back_present": true/false,
  "name_visible": true/false,
  "expiration_date": "date if visible or null",
  "is_expired": true/false,
  "is_government_issued": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "us_passport": """You are verifying a United States Passport for a nursing/medical staff member.

Today's date: {today}

Check for ALL of the following:
1. Is this a US Passport (book or card)?
2. Is the bearer's name visible?
3. Is there a photo?
4. Is there an expiration date — and is it NOT expired as of today?
5. Is it issued by the US Government / US Department of State?

Respond ONLY with valid JSON in this exact format:
{{
  "is_us_passport": true/false,
  "passport_type": "Passport Book" or "Passport Card" or "Unknown",
  "name_visible": true/false,
  "photo_present": true/false,
  "expiration_date": "date if visible or null",
  "is_expired": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}""",

    "general_signed": """You are verifying a document that must be signed for nursing/medical staff onboarding.

Document type hint: {doc_type_hint}

Check for:
1. Is this the correct type of document?
2. Is there an employee/applicant signature?
3. Is there a date?
4. Are all required fields filled in (not left blank)?

Respond ONLY with valid JSON in this exact format:
{{
  "document_identified": "what type of document this appears to be",
  "is_signed": true/false,
  "date_present": true/false,
  "appears_complete": true/false,
  "overall_valid": true/false,
  "summary": "one sentence summary"
}}"""
}


def safe_filename(filename: str) -> str:
    """Strip directory components to prevent path traversal attacks."""
    return Path(filename).name


# Downscale targets keep vision-model token usage (and rate-limit pressure) low.
# Documents stay readable at these sizes while using far fewer image tokens.
IMG_VERIFY_DIM = 1280    # longest side for verification (text must stay readable)
IMG_CLASSIFY_DIM = 768   # longest side for classification (only needs the gist)


def _downscale_img(img, max_dim: int):
    """Resize a PIL image so its longest side is at most max_dim (keeps aspect ratio)."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)


def _img_to_png_bytes(img, max_dim: int) -> bytes:
    """Flatten transparency, downscale, and encode a PIL image as PNG bytes."""
    if img.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        mask = img.split()[-1] if img.mode in ("RGBA", "LA") else None
        background.paste(img, mask=mask)
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img = _downscale_img(img, max_dim)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def load_first_page_image(file_data: bytes, filename: str):
    """Return the first page/image of an upload as a PIL Image (PDF -> first page)."""
    if filename.lower().endswith(".pdf"):
        imgs = pdf_to_images(file_data)
        if not imgs:
            raise ValueError("PDF conversion produced no images.")
        return imgs[0]
    return Image.open(io.BytesIO(file_data))


def pdf_to_images(pdf_data: bytes):
    """Convert PDF bytes to list of PIL Images using PyMuPDF (no Poppler needed)."""
    if not _FITZ_AVAILABLE:
        raise Exception(
            "PyMuPDF not installed. Run: pip install pymupdf"
        )
    try:
        doc = fitz.open(stream=pdf_data, filetype="pdf")
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        doc.close()
        return images
    except Exception as e:
        raise Exception(f"Error converting PDF: {e}") from e


def convert_image_to_png(image_data: bytes) -> bytes:
    """Convert any PIL-readable image to downscaled PNG bytes."""
    img = Image.open(io.BytesIO(image_data))
    return _img_to_png_bytes(img, IMG_VERIFY_DIM)


class RateLimitError(Exception):
    """Raised when the OpenRouter rate limit cannot be retried within a sensible time."""

    def __init__(self, message: str, retry_after: float = 0.0, is_daily: bool = False):
        super().__init__(message)
        self.retry_after = retry_after
        self.is_daily = is_daily


# Don't bother retrying if the API tells us to wait longer than this (seconds).
MAX_RETRY_WAIT = 90.0


def _parse_retry_after(err: str) -> float:
    """Extract the 'try again in ...' wait time (seconds) from a 429 message.
    Handles both 'in 9.6s' and 'in 29m21.18s' formats. Returns 0 if not found."""
    m = re.search(r"try again in (?:(\d+)m)?\s*(\d+(?:\.\d+)?)s", err)
    if not m:
        return 0.0
    minutes = float(m.group(1)) if m.group(1) else 0.0
    seconds = float(m.group(2))
    return minutes * 60.0 + seconds


def call_vision_model(prompt: str, images: list[tuple[bytes, str]], _max_retries: int = 4) -> str:
    """Send one or more images + prompt to OpenRouter vision model.
    Retries SHORT per-minute rate limits, but fails fast on daily-quota limits
    or any wait longer than MAX_RETRY_WAIT (retrying those just wastes time).
    images: list of (image_bytes, mime_type) tuples.
    """
    client = get_openrouter_client()
    content = [{"type": "text", "text": prompt}]
    total_img_kb = 0
    for img_bytes, mime in images:
        total_img_kb += len(img_bytes) / 1024.0
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })

    log.info("    -> LLM call: %d image(s), %.0f KB total, prompt %d chars",
             len(images), total_img_kb, len(prompt))

    for attempt in range(_max_retries):
        t0 = time.time()
        try:
            response = client.chat.completions.create(
                model=OPENROUTER_VISION_MODEL,
                messages=[{"role": "user", "content": content}],
                temperature=0.1,
                max_tokens=2048,
            )
            elapsed = time.time() - t0
            usage = getattr(response, "usage", None)
            if usage is not None:
                log.info("    <- LLM ok in %.1fs (tokens: prompt=%s, completion=%s, total=%s)",
                         elapsed,
                         getattr(usage, "prompt_tokens", "?"),
                         getattr(usage, "completion_tokens", "?"),
                         getattr(usage, "total_tokens", "?"))
            else:
                log.info("    <- LLM ok in %.1fs", elapsed)

            choices = getattr(response, "choices", None) or []
            if not choices:
                raise ValueError("OpenRouter returned no choices (empty model response)")
            message = getattr(choices[0], "message", None)
            content = getattr(message, "content", None) if message is not None else None
            if not content or not str(content).strip():
                # Free-tier providers sometimes return blank content; retry.
                raise ValueError("OpenRouter returned empty message content")
            return str(content).strip()
        except Exception as exc:
            err = str(exc)
            is_empty = "empty" in err.lower() or "no choices" in err.lower()
            is_rate_limit = "429" in err or "rate_limit_exceeded" in err
            if not is_rate_limit and not is_empty:
                log.error("    !! LLM call failed: %s", err)
                raise

            if is_empty:
                if attempt < _max_retries - 1:
                    wait = 2.0 * (attempt + 1)
                    log.warning(
                        "    !! empty model response attempt %d/%d — waiting %.1fs then retrying",
                        attempt + 1, _max_retries, wait,
                    )
                    time.sleep(wait)
                    continue
                log.error("    !! LLM call failed after empty responses: %s", err)
                raise

            wait = _parse_retry_after(err)
            is_daily = "per day" in err or "TPD" in err or "RPD" in err

            # Fail fast: daily quota exhausted, or the required wait is too long.
            if is_daily or wait > MAX_RETRY_WAIT:
                mins = wait / 60.0
                kind = "Daily token quota exhausted" if is_daily else "Rate limit"
                log.error("    !! %s — would need to wait %.0fs (%.1f min). Not retrying.",
                          kind, wait, mins)
                raise RateLimitError(
                    f"{kind}. OpenRouter says retry in ~{mins:.0f} min. "
                    f"Wait for the quota to reset or try again later.",
                    retry_after=wait, is_daily=is_daily,
                )

            # Short per-minute limit: retry after the suggested (or backoff) wait.
            if attempt < _max_retries - 1:
                if wait <= 0:
                    wait = 15.0 * (attempt + 1)
                wait += 2.0
                log.warning("    !! RATE LIMIT (429) attempt %d/%d — waiting %.1fs then retrying",
                            attempt + 1, _max_retries, wait)
                time.sleep(wait)
                continue

            log.error("    !! LLM call still rate-limited after %d attempts", _max_retries)
            raise RateLimitError(
                "Rate limited repeatedly. Please wait a minute and try again.",
                retry_after=wait,
            )


def _extract_json_payload(raw: str):
    """Parse JSON object or array from a model reply (tolerates fences / prose)."""
    text = raw.strip()
    text = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Prefer an object if present; otherwise try an array.
    obj_start, obj_end = text.find("{"), text.rfind("}")
    arr_start, arr_end = text.find("["), text.rfind("]")
    candidates = []
    if obj_start >= 0 and obj_end > obj_start:
        candidates.append(text[obj_start : obj_end + 1])
    if arr_start >= 0 and arr_end > arr_start:
        candidates.append(text[arr_start : arr_end + 1])
    for chunk in candidates:
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            continue
    raise json.JSONDecodeError("No JSON found", text, 0)


def _merge_verification_results(results: list[dict]) -> dict:
    """Merge per-image verification dicts into one result.

    Used when the model returns a JSON array (one object per image) or when
    several certificates are evaluated separately. Booleans / found flags OR
    together so one good page can approve the slot.
    """
    merged: dict = {}
    summaries: list[str] = []
    for r in results:
        if r.get("summary"):
            summaries.append(str(r["summary"]))
        for k, v in r.items():
            if k == "summary":
                continue
            if k not in merged:
                merged[k] = v
                continue
            cur = merged[k]
            if isinstance(v, bool) and isinstance(cur, bool):
                merged[k] = cur or v
            elif isinstance(v, dict) and isinstance(cur, dict):
                combined = {**cur, **v}
                if "found" in cur or "found" in v:
                    combined["found"] = bool(cur.get("found")) or bool(v.get("found"))
                if "passed" in cur or "passed" in v:
                    combined["passed"] = bool(cur.get("passed")) or bool(v.get("passed"))
                if "stamp_present" in cur or "stamp_present" in v:
                    combined["stamp_present"] = bool(cur.get("stamp_present")) or bool(v.get("stamp_present"))
                if "signature_present" in cur or "signature_present" in v:
                    combined["signature_present"] = (
                        bool(cur.get("signature_present")) or bool(v.get("signature_present"))
                    )
                if "within_year" in cur or "within_year" in v:
                    combined["within_year"] = bool(cur.get("within_year")) or bool(v.get("within_year"))
                merged[k] = combined
            elif cur in (None, "", "Unknown", "unknown") and v not in (None, "", "Unknown", "unknown"):
                merged[k] = v
    if any(r.get("overall_valid") is True for r in results):
        merged["overall_valid"] = True
    valid = next((r for r in results if r.get("overall_valid")), None)
    if valid and valid.get("summary"):
        merged["summary"] = valid["summary"]
    elif summaries:
        merged["summary"] = " | ".join(summaries[:3])
    return merged


def _normalize_verification_result(data) -> dict:
    """Ensure analyze_document always returns a single dict."""
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        dicts = [x for x in data if isinstance(x, dict)]
        if not dicts:
            raise ValueError("Model returned an empty JSON list")
        if len(dicts) == 1:
            return dicts[0]
        return _merge_verification_results(dicts)
    raise ValueError(f"Model returned unexpected JSON type: {type(data).__name__}")


def analyze_document(images: list[tuple[bytes, str]], doc_type: str):
    """Send one or more document images to OpenRouter for structured verification."""
    today = datetime.now().strftime("%B %d, %Y")
    prompt_template = DOC_PROMPTS.get(doc_type, DOC_PROMPTS["general_signed"])
    prompt = prompt_template.format(today=today, doc_type_hint=doc_type)
    if len(images) > 1:
        prompt += (
            "\n\nMultiple images are attached. They may be pages/sides of the same "
            "document OR separate documents of this type (e.g. HHA + PCA certificates). "
            "Ignore any image that is clearly a different document type. "
            "Respond with ONE JSON object only (never a JSON array), combining evidence "
            "across the relevant images."
        )

    raw = call_vision_model(prompt, images)
    try:
        return _normalize_verification_result(_extract_json_payload(raw))
    except (json.JSONDecodeError, ValueError):
        log.error("    JSON parse failed for doc_type=%s. Raw model output: %s",
                  doc_type, raw[:300])
        raise


# Free / small vision models often cap how many images they accept per request.
MAX_VISION_IMAGES = 5


def prepare_image_bytes(file_data: bytes, filename: str) -> tuple[bytes, int]:
    """Convert uploaded file (image or PDF) to PNG bytes. Returns (png_bytes, num_pages).
    For PDFs this returns only the first page (used by classify / gallery)."""
    if filename.lower().endswith(".pdf"):
        imgs = pdf_to_images(file_data)
        if not imgs:
            raise ValueError("PDF conversion produced no images.")
        return _img_to_png_bytes(imgs[0], IMG_VERIFY_DIM), len(imgs)
    return convert_image_to_png(file_data), 1


def prepare_verify_images(
    file_data: bytes, filename: str, max_pages: int = MAX_VISION_IMAGES
) -> tuple[list[tuple[bytes, str]], int]:
    """Convert an upload into vision-ready PNG pages for verification.

    Multi-page PDFs send up to max_pages (signatures/stamps are often not on page 1).
    Returns ([(png_bytes, mime), ...], total_page_count).
    """
    if filename.lower().endswith(".pdf"):
        imgs = pdf_to_images(file_data)
        if not imgs:
            raise ValueError("PDF conversion produced no images.")
        pages = imgs[:max_pages]
        return (
            [(_img_to_png_bytes(im, IMG_VERIFY_DIM), "image/png") for im in pages],
            len(imgs),
        )
    return [(convert_image_to_png(file_data), "image/png")], 1


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    html_path = Path("index_upload.html")
    if html_path.exists():
        return Response(
            html_path.read_text(encoding="utf-8"),
            mimetype="text/html; charset=utf-8",
        )
    return "Upload interface not found.", 404


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return ("", 204)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "openrouter_configured": bool(OPENROUTER_API_KEY),
        "model": OPENROUTER_VISION_MODEL,
    })


@app.route("/api/verify", methods=["POST"])
def verify_document():
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY not configured on server"}), 500

    # Accept both single "file" and multiple "files[]"
    raw_files = request.files.getlist("files[]")
    if not raw_files:
        single = request.files.get("file")
        if not single or single.filename == "":
            return jsonify({"error": "No file uploaded"}), 400
        raw_files = [single]

    doc_type = request.form.get("doc_type", "general_signed")
    images: list[tuple[bytes, str]] = []

    t0 = time.time()
    log.info("VERIFY single doc_type='%s' — %d file(s)", doc_type, len(raw_files))

    for f in raw_files:
        data = f.read()
        fname = safe_filename(f.filename)
        if len(data) > MAX_FILE_SIZE:
            log.warning("  '%s' too large", fname)
            return jsonify({"error": f"File '{f.filename}' too large (max 20 MB)"}), 413
        try:
            pages, total_pages = prepare_verify_images(data, fname)
            images.extend(pages)
            log.info(
                "  loaded '%s' (%d/%d page(s), %.0f KB)",
                fname,
                len(pages),
                total_pages,
                sum(len(b) for b, _ in pages) / 1024,
            )
        except Exception as e:
            log.error("  could not process '%s': %s", fname, e)
            return jsonify({"error": f"Could not process '{fname}': {e}"}), 400

    if not images:
        return jsonify({"error": "No processable images found"}), 400

    # Hard cap — free/small vision models reject requests with too many images.
    if len(images) > MAX_VISION_IMAGES:
        log.warning(
            "  truncating %d images to %d (model image limit)",
            len(images), MAX_VISION_IMAGES,
        )
        images = images[:MAX_VISION_IMAGES]

    try:
        result = analyze_document(images, doc_type)
        log.info("VERIFY '%s' -> valid=%s in %.1fs",
                 doc_type, result.get("overall_valid"), time.time() - t0)
        return jsonify({"success": True, "doc_type": doc_type, "result": result})
    except RateLimitError as e:
        log.error("VERIFY '%s' rate-limited: %s", doc_type, e)
        return jsonify({"error": str(e), "rate_limited": True}), 429
    except json.JSONDecodeError as e:
        log.error("VERIFY '%s' JSON parse error: %s", doc_type, e)
        return jsonify({"error": f"Could not parse model response as JSON: {e}"}), 500
    except Exception as e:
        log.error("VERIFY '%s' failed: %s", doc_type, e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/analyze-image", methods=["POST"])
def analyze_image():
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY not configured on server"}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    analysis_type = request.form.get("analysis_type", "general")
    custom_prompt = request.form.get("custom_prompt", "").strip()

    file_data = file.read()
    if len(file_data) > MAX_FILE_SIZE:
        return jsonify({"error": "File too large (max 20 MB)"}), 413

    filename = safe_filename(file.filename)

    try:
        image_bytes, num_pages = prepare_image_bytes(file_data, filename)
        is_pdf = filename.lower().endswith(".pdf")

        saved_filename = f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        saved_path = UPLOAD_DIR / saved_filename
        saved_path.write_bytes(image_bytes)

        if custom_prompt:
            prompt = custom_prompt
        elif analysis_type == "objects":
            prompt = (
                "Identify and list all objects, items, and elements visible in this image. "
                "For each object provide: 1) Name, 2) Location in image, 3) Estimated size/proportion, "
                "4) Color/material if visible."
            )
        elif analysis_type == "text":
            prompt = (
                "Extract and read all text visible in this image. Organize by sections or paragraphs "
                "if applicable. Provide the complete text content found."
            )
        elif analysis_type == "faces":
            prompt = (
                "Analyze any faces visible in this image. For each face describe: 1) Position in image, "
                "2) Approximate age range, 3) Expression/emotion, 4) Notable features. "
                "Also mention the total number of people visible."
            )
        else:
            prompt = (
                "Provide a detailed analysis of this image. Describe: 1) Main subject/content, "
                "2) Objects and elements present, 3) Colors and composition, 4) Any text visible, "
                "5) Overall context or scene. Be thorough and descriptive."
            )

        analysis_text = call_vision_model(prompt, [(image_bytes, "image/png")])

        return jsonify({
            "success": True,
            "filename": saved_filename,
            "saved_path": str(saved_path),
            "analysis_type": analysis_type,
            "file_type": "PDF" if is_pdf else "Image",
            "pages": num_pages,
            "analysis": analysis_text,
            "model": OPENROUTER_VISION_MODEL,
            "timestamp": datetime.now().isoformat(),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload-image", methods=["POST"])
def upload_image():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    file_data = file.read()
    if len(file_data) > MAX_FILE_SIZE:
        return jsonify({"error": "File too large (max 20 MB)"}), 413

    filename = safe_filename(file.filename)
    is_pdf = filename.lower().endswith(".pdf")

    try:
        image_bytes, num_pages = prepare_image_bytes(file_data, filename)
    except Exception as e:
        return jsonify({"error": f"Could not process file: {e}"}), 400

    try:
        saved_filename = f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        saved_path = UPLOAD_DIR / saved_filename
        saved_path.write_bytes(image_bytes)

        return jsonify({
            "success": True,
            "filename": saved_filename,
            "saved_path": str(saved_path),
            "file_type": "PDF" if is_pdf else "Image",
            "pages": num_pages,
            "timestamp": datetime.now().isoformat(),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/list-images", methods=["GET"])
def list_images():
    try:
        images = []
        for img_file in sorted(UPLOAD_DIR.glob("image_*"), reverse=True)[:50]:
            images.append({
                "filename": img_file.name,
                "path": str(img_file),
                "size": img_file.stat().st_size,
                "modified": datetime.fromtimestamp(img_file.stat().st_mtime).isoformat(),
            })
        return jsonify({"success": True, "images": images})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/image/<filename>", methods=["GET"])
def get_image(filename):
    # Sanitize to prevent path traversal
    safe_name = safe_filename(filename)
    file_path = UPLOAD_DIR / safe_name
    if not file_path.exists():
        return jsonify({"error": "Image not found"}), 404
    # Determine correct MIME type from extension
    ext = file_path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return send_file(file_path, mimetype=mime)


# Doc types where multiple files are pages/sides of ONE document
_MULTIPAGE_TYPES = {"proof_of_identity", "employment_authorization", "social_security"}

# Doc types that can appear as two separate document instances
_DUAL_TYPES = {
    "reference_letter":        ["reference_letter",        "reference_letter_2"],
    "employment_verification":  ["employment_verification",  "employment_verification_2"],
}

_VALID_TYPES_STR = (
    "physical_exam, quantiferon_tb, mmr, sure_registry, proof_of_identity, "
    "social_security, employment_authorization, us_passport, doh_102, i9, w4, "
    "hha_pca_application, hha_pca_certificate, paraprofessional_competency, "
    "orientation, reference_letter, employment_verification, direct_deposit, unknown"
)


def classify_document_type(png_bytes: bytes) -> tuple[str, str]:
    """Ask the vision model what type of document this is. Returns (doc_type, confidence)."""
    prompt = (
        "You are a document classifier for nursing/medical staff onboarding.\n\n"
        "Identify the document type from the list below and respond ONLY with valid JSON.\n\n"
        "Valid types:\n"
        f"{_VALID_TYPES_STR}\n\n"
        "Disambiguation rules (important):\n"
        "- social_security = Social Security card (says Social Security).\n"
        "- sure_registry = NY Sure / state registry clearance printout — NOT an SS card, "
        "NOT an HHA/PCA certificate.\n"
        "- hha_pca_certificate = HHA or PCA training/certificate card.\n"
        "- quantiferon_tb = QuantiFERON / TB Gold lab result (blood test).\n"
        "- mmr = Measles/Mumps/Rubella antibody titer lab result.\n"
        "- physical_exam = physical exam form, annual health statement, or TB screening "
        "questionnaire form (not a lab printout).\n"
        "- proof_of_identity = driver's license / state ID photo card.\n"
        "- employment_authorization = EAD (I-766) or green card / permanent resident card.\n"
        "- i9 = Form I-9 Employment Eligibility Verification.\n"
        "- doh_102 = NY DOH-102 health care worker acknowledgment.\n\n"
        'Respond ONLY with JSON: {"doc_type": "<type>", "confidence": "high|medium|low"}'
    )
    try:
        raw = call_vision_model(prompt, [(png_bytes, "image/png")])
        data = _normalize_verification_result(_extract_json_payload(raw))
        return data.get("doc_type", "unknown"), data.get("confidence", "low")
    except Exception as e:
        log.error("    classify failed: %s", e)
        return "unknown", "low"


# How many images to classify in a single LLM call. Image tokens are cheap, so
# batching many per request dramatically cuts the request count (the real
# bottleneck is the provider's requests-per-minute limit, not tokens).
CLASSIFY_BATCH_SIZE = 5


def classify_documents_batch(pngs: list[bytes]) -> list[tuple[str, str]]:
    """Classify several images in ONE LLM call. Returns (doc_type, confidence)
    per image, in the same order as the input list."""
    n = len(pngs)
    if n == 0:
        return []
    if n == 1:
        return [classify_document_type(pngs[0])]

    prompt = (
        "You are a document classifier for nursing/medical staff onboarding.\n"
        f"There are {n} document images attached, in order (image 1 first, image {n} last).\n"
        "For EACH image, identify its document type from this list:\n"
        f"{_VALID_TYPES_STR}\n\n"
        "Disambiguation rules (important):\n"
        "- social_security = Social Security card (says Social Security).\n"
        "- sure_registry = NY Sure / state registry clearance — NOT an SS card.\n"
        "- hha_pca_certificate = HHA or PCA training/certificate card.\n"
        "- quantiferon_tb = QuantiFERON / TB Gold lab result.\n"
        "- mmr = Measles/Mumps/Rubella antibody titer lab result.\n"
        "- physical_exam = physical exam / annual health statement / TB questionnaire form "
        "(not a lab printout).\n"
        "- proof_of_identity = driver's license / state ID.\n"
        "- employment_authorization = EAD (I-766) or green card.\n"
        "Classify each image independently — do not force different docs into the same type.\n\n"
        f"Respond ONLY with a JSON array of exactly {n} objects, in image order:\n"
        '[{"index": 1, "doc_type": "<type>", "confidence": "high|medium|low"}, ...]'
    )
    try:
        raw = call_vision_model(prompt, [(p, "image/png") for p in pngs])
        arr = _extract_json_payload(raw)
        if not isinstance(arr, list):
            raise ValueError("batch classify expected a JSON array")
        out: list[tuple[str, str]] = [("unknown", "low")] * n
        for item in arr:
            if not isinstance(item, dict):
                continue
            try:
                i = int(item.get("index", 0)) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= i < n:
                out[i] = (item.get("doc_type", "unknown"), item.get("confidence", "low"))
        return out
    except RateLimitError:
        # Don't fall back to per-image — that would burn even more requests.
        raise
    except Exception as e:
        log.error("    batch classify failed (%s) — falling back to per-image", e)
        return [classify_document_type(p) for p in pngs]


def classify_all(pngs: list[bytes]) -> list[tuple[str, str]]:
    """Classify a full list of images using batched calls."""
    results: list[tuple[str, str]] = []
    total = len(pngs)
    for start in range(0, total, CLASSIFY_BATCH_SIZE):
        chunk = pngs[start:start + CLASSIFY_BATCH_SIZE]
        t0 = time.time()
        log.info("  classify batch images %d-%d (%d in one call)...",
                 start + 1, start + len(chunk), len(chunk))
        results.extend(classify_documents_batch(chunk))
        log.info("  classify batch done in %.1fs", time.time() - t0)
    return results


@app.route("/api/bulk-verify", methods=["POST"])
def bulk_verify():
    """Identify every uploaded file, then verify each document ONE BY ONE
    (fully sequential to stay under the API rate limit) and return the
    complete report at the end.
    """
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY not configured on server"}), 500

    raw_files = request.files.getlist("files[]")
    if not raw_files:
        return jsonify({"error": "No files uploaded"}), 400

    run_start = time.time()
    log.info("=" * 70)
    log.info("BULK-VERIFY (all-at-once) started — %d file(s) received", len(raw_files))

    # Load each file once. Classification uses page 1; verification uses all
    # pages (up to MAX_VISION_IMAGES per file) so signatures/stamps on later
    # pages are not missed.
    file_images = []
    for f in raw_files:
        data = f.read()
        fname = safe_filename(f.filename)
        if len(data) > MAX_FILE_SIZE:
            log.warning("  SKIP '%s' — too large (%.1f MB > 20 MB limit)",
                        fname, len(data) / 1024 / 1024)
            continue
        try:
            verify_pages, total_pages = prepare_verify_images(data, fname)
            cls_png = verify_pages[0][0]
            # Prefer a smaller classify image when the verify image is large.
            img = load_first_page_image(data, fname)
            orig_w, orig_h = img.size
            cls_png = _img_to_png_bytes(img, IMG_CLASSIFY_DIM)
            file_images.append({
                "name": fname,
                "classify_png": cls_png,
                "verify_pngs": [b for b, _ in verify_pages],
            })
            log.info(
                "  LOADED '%s' (%dx%d, %d/%d page(s) -> classify %.0f KB / verify %.0f KB)",
                fname, orig_w, orig_h, len(verify_pages), total_pages,
                len(cls_png) / 1024,
                sum(len(b) for b, _ in verify_pages) / 1024,
            )
        except Exception as e:
            log.error("  FAILED to process '%s': %s", fname, e)
            continue

    if not file_images:
        log.error("BULK-VERIFY aborted — no processable files")
        return jsonify({"error": "No processable files"}), 400

    # 1) Classify files in BATCHES (many images per call) to minimise requests
    log.info("-" * 70)
    log.info("PHASE 1: Classifying %d file(s) in batches of %d",
             len(file_images), CLASSIFY_BATCH_SIZE)
    try:
        cls_results = classify_all([fi["classify_png"] for fi in file_images])
    except RateLimitError as e:
        log.error("BULK-VERIFY aborted during classification: %s", e)
        return jsonify({"error": str(e), "rate_limited": True}), 429
    classifications = []
    for fi, (dt, conf) in zip(file_images, cls_results):
        fi["doc_type"] = dt
        classifications.append({"name": fi["name"], "doc_type": dt, "confidence": conf})
        log.info("  '%s' -> %s (confidence: %s)", fi["name"], dt, conf)

    # 2) Group the verify images by detected document type
    groups: dict[str, list[bytes]] = {}
    for fi in file_images:
        if fi["doc_type"] != "unknown":
            groups.setdefault(fi["doc_type"], []).extend(fi["verify_pngs"])
    unknown_count = sum(1 for fi in file_images if fi["doc_type"] == "unknown")
    log.info("  Grouped into %d document type(s); %d file(s) unidentified",
             len(groups), unknown_count)

    # 3) Build the verification task list (split dual docs into separate slots)
    tasks: list[tuple[str, list[bytes], str]] = []  # (result_slot_id, images, prompt_type)
    for doc_type, images in groups.items():
        # Cap images per verification call (model limit).
        images = images[:MAX_VISION_IMAGES]
        if doc_type in _DUAL_TYPES:
            slots = _DUAL_TYPES[doc_type]
            for i, img_bytes in enumerate(images):
                if i < len(slots):
                    tasks.append((slots[i], [img_bytes], doc_type))
        else:
            tasks.append((doc_type, images, doc_type))

    # 4) Verify every document one by one
    log.info("-" * 70)
    log.info("PHASE 2: Verifying %d document(s) one by one", len(tasks))
    results: dict[str, dict] = {}
    rate_limit_msg = None
    for idx, (slot_id, images, prompt_type) in enumerate(tasks, 1):
        t0 = time.time()
        log.info("  [%d/%d] verifying '%s' (%d image(s))...",
                 idx, len(tasks), slot_id, len(images))
        try:
            res = analyze_document([(b, "image/png") for b in images], prompt_type)
            if not isinstance(res, dict):
                res = _normalize_verification_result(res)
            results[slot_id] = res
            log.info("  [%d/%d] '%s' -> valid=%s in %.1fs",
                     idx, len(tasks), slot_id, res.get("overall_valid"), time.time() - t0)
        except RateLimitError as e:
            # Daily/long limit — stop hammering; return what we have so far.
            rate_limit_msg = str(e)
            log.error("  [%d/%d] '%s' rate-limited — stopping early: %s",
                      idx, len(tasks), slot_id, e)
            break
        except Exception as e:
            results[slot_id] = {"error": str(e), "overall_valid": False, "summary": str(e)}
            log.error("  [%d/%d] '%s' FAILED in %.1fs: %s",
                      idx, len(tasks), slot_id, time.time() - t0, e)

    log.info("-" * 70)
    log.info("BULK-VERIFY done in %.1fs — %d classified, %d verified%s",
             time.time() - run_start, len(classifications), len(results),
             " (stopped early: rate limit)" if rate_limit_msg else "")
    log.info("=" * 70)
    payload = {"success": True, "classifications": classifications, "results": results}
    if rate_limit_msg:
        payload["rate_limited"] = True
        payload["error"] = rate_limit_msg
    return jsonify(payload)


@app.route("/api/bulk-classify", methods=["POST"])
def bulk_classify():
    """Classify each uploaded file sequentially and return doc types.
    The frontend then verifies each doc one at a time using /api/verify.
    """
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY not configured on server"}), 500

    raw_files = request.files.getlist("files[]")
    if not raw_files:
        return jsonify({"error": "No files uploaded"}), 400

    run_start = time.time()
    log.info("=" * 70)
    log.info("BULK-CLASSIFY (live mode) started — %d file(s) received", len(raw_files))

    file_images = []
    for f in raw_files:
        data = f.read()
        fname = safe_filename(f.filename)
        if len(data) > MAX_FILE_SIZE:
            log.warning("  SKIP '%s' — too large (%.1f MB)", fname, len(data) / 1024 / 1024)
            continue
        try:
            png_bytes, _ = prepare_image_bytes(data, fname)
            file_images.append({"name": fname, "png": png_bytes})
            log.info("  LOADED '%s' (%.0f KB)", fname, len(png_bytes) / 1024)
        except Exception as e:
            log.error("  FAILED to process '%s': %s", fname, e)
            continue

    if not file_images:
        log.error("BULK-CLASSIFY aborted — no processable files")
        return jsonify({"error": "No processable files"}), 400

    # Classify in BATCHES (many images per call) to minimise request count
    try:
        cls_results = classify_all([fi["png"] for fi in file_images])
    except RateLimitError as e:
        log.error("BULK-CLASSIFY aborted: %s", e)
        return jsonify({"error": str(e), "rate_limited": True}), 429
    classifications = []
    for fi, (doc_type, confidence) in zip(file_images, cls_results):
        classifications.append({
            "name": fi["name"],
            "doc_type": doc_type,
            "confidence": confidence,
        })
        log.info("  '%s' -> %s (confidence: %s)", fi["name"], doc_type, confidence)

    log.info("BULK-CLASSIFY done in %.1fs — frontend will now verify each doc",
             time.time() - run_start)
    log.info("=" * 70)
    return jsonify({"success": True, "classifications": classifications})


if __name__ == "__main__":
    app.run(debug=True, port=5000)