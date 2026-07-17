"""Full test suite for MedDoc Verifier — OpenRouter Gemma 4"""
import sys
import requests
import time
import os

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:5000"

RESET  = "\033[0m"
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

OK_ICON    = "[VALID]  "
FAIL_ICON  = "[INVALID]"
ERR_ICON   = "[ERROR]  "
PASS_ICON  = "[OK]     "

passed = 0
failed = 0
errors = 0


def sep(title=""):
    print()
    print(CYAN + "=" * 72 + RESET)
    if title:
        print(CYAN + BOLD + f"  {title}" + RESET)
        print(CYAN + "=" * 72 + RESET)


def post_verify(path, doc_type, label):
    global passed, failed, errors
    with open(path, "rb") as f:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            mime = "application/pdf"
        elif ext == ".png":
            mime = "image/png"
        else:
            mime = "image/jpeg"
        r = requests.post(
            f"{BASE}/api/verify",
            files={"file": (os.path.basename(path), f, mime)},
            data={"doc_type": doc_type},
            timeout=60,
        )
    d = r.json()
    result = d.get("result", {})
    is_valid = result.get("overall_valid")
    summary = result.get("summary", "")

    if not d.get("success"):
        status_str = RED + ERR_ICON + RESET
        errors += 1
    elif is_valid:
        status_str = GREEN + OK_ICON + RESET
        passed += 1
    else:
        status_str = YELLOW + FAIL_ICON + RESET
        failed += 1

    print(f"  {status_str} {DIM}|{RESET} {doc_type:<22} {DIM}|{RESET} {label}")
    if summary:
        print(f"           {DIM}Summary: {summary}{RESET}")
    elif d.get("error"):
        print(f"           {RED}Error:   {d['error'][:120]}{RESET}")

    # Show key sub-fields compactly
    skip_keys = {"summary", "overall_valid"}
    highlights = []
    for k, v in result.items():
        if k in skip_keys:
            continue
        if isinstance(v, bool):
            icon = GREEN + "✓" + RESET if v else RED + "✗" + RESET
            highlights.append(f"{k.replace('_',' ')}:{icon}")
        elif isinstance(v, dict) and "passed" in v:
            icon = GREEN + "✓" + RESET if v["passed"] else RED + "✗" + RESET
            val_str = f"({v.get('value', '?')})" if v.get("value") is not None else ""
            highlights.append(f"{k.replace('_',' ')}{val_str}:{icon}")
    if highlights:
        print(f"           {DIM}" + "  ".join(highlights) + RESET)
    return d


def post_analyze(path, atype, label):
    global passed, errors
    with open(path, "rb") as f:
        ext = os.path.splitext(path)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        r = requests.post(
            f"{BASE}/api/analyze-image",
            files={"file": (os.path.basename(path), f, mime)},
            data={"analysis_type": atype},
            timeout=60,
        )
    d = r.json()
    if d.get("success"):
        print(f"  {GREEN}{PASS_ICON}{RESET} {DIM}|{RESET} {atype:<22} {DIM}|{RESET} {label}")
        snippet = d["analysis"][:200].replace("\n", " ").strip()
        print(f"           {DIM}{snippet}...{RESET}")
        passed += 1
    else:
        print(f"  {RED}{ERR_ICON}{RESET} {DIM}|{RESET} {atype:<22} {DIM}|{RESET} {label}")
        print(f"           {RED}{d.get('error', '')[:120]}{RESET}")
        errors += 1
    return d


# ── Health check ──────────────────────────────────────────────────────────────
sep("0. HEALTH CHECK")
try:
    h = requests.get(f"{BASE}/api/health", timeout=10).json()
    configured = h.get("openrouter_configured", False)
    model = h.get("model", "unknown")
    icon = "[OK]" if configured else "[FAIL]"
    print(f"  {GREEN if configured else RED}{icon} OpenRouter configured: {configured}{RESET}")
    print(f"  {CYAN}   Model: {model}{RESET}")
except Exception as e:
    print(f"  {RED}[ERROR] Cannot reach server: {e}{RESET}")
    raise SystemExit(1)

# ── Section 1: Testing_data PDFs ──────────────────────────────────────────────
sep("1. DOCUMENT VERIFICATION — Testing_data PDFs")
pdf_tests = [
    ("Testing_data/01_Candidate_Acknowledgment_Privacy_Notice.pdf", "general_signed",  "01 Candidate Acknowledgment"),
    ("Testing_data/02_Privacy_Practices_Notice.pdf",                "general_signed",  "02 Privacy Practices Notice"),
    ("Testing_data/03_Physical_Examination_Report.pdf",             "physical_exam",   "03 Physical Exam Report"),
    ("Testing_data/04_Annual_Employee_Assessment_EZ_Living.pdf",    "general_signed",  "04 Annual Employee Assessment"),
    ("Testing_data/05_TB_Screening_Questionnaire.pdf",              "general_signed",  "05 TB Screening Questionnaire"),
    ("Testing_data/06_Influenza_Vaccination_Declination.pdf",       "general_signed",  "06 Influenza Declination"),
    ("Testing_data/07_Lab_Results_QuantiFERON_Rubella_Page1.pdf",   "quantiferon_tb",  "07 QuantiFERON Lab Page 1"),
    ("Testing_data/08_Lab_Results_QuantiFERON_Rubella_Page2.pdf",   "mmr",             "08 Rubella Lab Page 2"),
    ("Testing_data/09_Lab_Results_Measles_Antibodies.pdf",          "mmr",             "09 Measles Antibodies"),
]
for path, dtype, label in pdf_tests:
    try:
        post_verify(path, dtype, label)
        time.sleep(0.4)
    except Exception as e:
        errors += 1
        print(f"  {RED}{ERR_ICON} | {dtype:<22} | {label} -> {e}{RESET}")

# ── Section 2: Training_data real scans ───────────────────────────────────────
sep("2. DOCUMENT VERIFICATION — Training_data real scans")
scan_tests = [
    ("Training_data/Physical exam.png",
     "physical_exam",    "Physical Exam scan"),
    ("Training_data/MMR.png",
     "mmr",              "MMR result"),
    ("Training_data/MMR same.png",
     "mmr",              "MMR same (duplicate)"),
    ("Training_data/Quantiferon we should have a negative result.png",
     "quantiferon_tb",   "QuantiFERON negative"),
    ("Training_data/With Positive Quantiferon need chect xray.png",
     "quantiferon_tb",   "QuantiFERON positive + CXR"),
    ("Training_data/tb Questionnaire.png",
     "general_signed",   "TB Questionnaire"),
    ("Training_data/TB Screen Questionnaire - Should be dated, signed - it is valid for a year..png",
     "general_signed",   "TB Screen dated/signed"),
    ("Training_data/SS.png",
     "social_security",  "Social Security Card"),
    ("Training_data/SS same.png",
     "social_security",  "SS same (duplicate)"),
    ("Training_data/ID.png",
     "proof_of_identity","Proof of Identity"),
    ("Training_data/Employment Authorization Card.png",
     "proof_of_identity","Employment Auth Card"),
    ("Training_data/Employment Authorization Card same.png",
     "proof_of_identity","Employment Auth same"),
    ("Training_data/green card.png",
     "proof_of_identity","Green Card"),
]
for path, dtype, label in scan_tests:
    try:
        post_verify(path, dtype, label)
        time.sleep(0.4)
    except Exception as e:
        errors += 1
        print(f"  {RED}{ERR_ICON} | {dtype:<22} | {label} -> {e}{RESET}")

# ── Section 3: Image analysis modes ──────────────────────────────────────────
sep("3. IMAGE ANALYSIS — different modes")
analysis_tests = [
    ("Training_data/Physical exam.png", "general", "Physical exam — general"),
    ("Training_data/MMR.png",           "text",    "MMR lab sheet — text OCR"),
    ("Training_data/ID.png",            "objects", "ID card — objects"),
]
for path, atype, label in analysis_tests:
    try:
        post_analyze(path, atype, label)
        time.sleep(0.4)
    except Exception as e:
        errors += 1
        print(f"  {RED}{ERR_ICON} | {atype:<22} | {label} -> {e}{RESET}")

# ── Summary ───────────────────────────────────────────────────────────────────
sep("RESULTS SUMMARY")
total = passed + failed + errors
print(f"  Total tests : {total}")
print(f"  {GREEN}Passed (valid) : {passed}{RESET}")
print(f"  {YELLOW}Invalid docs   : {failed}{RESET}  (AI flagged these as incomplete/expired)")
print(f"  {RED}Errors         : {errors}{RESET}")
print()
