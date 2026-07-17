# 🚀 Image Detection Pipeline - Quick Start Guide

## What You Have

A complete image analysis system with:
- ✅ Flask backend with Gemini Vision AI integration
- ✅ Modern web UI with drag-and-drop image upload
- ✅ Multiple analysis modes (general, objects, text, faces)
- ✅ Document verification for 10+ document types
- ✅ Image gallery and history
- ✅ Automatic image storage in Training_data folder

## 5-Minute Setup

### Step 1: Get Gemini API Key
1. Go to https://ai.google.dev
2. Click "Get API Key"
3. Create a new key (it's free!)
4. Copy your API key

### Step 2: Configure API Key
1. Open `.env` file in project root
2. Replace `your_gemini_api_key_here` with your actual key:
   ```
   GEMINI_API_KEY=sk-xxx...
   ```
3. Save the file

### Step 3: Start the Server

**Option A - Command Line:**
```bash
conda activate kavida
python app.py
```

**Option B - Windows Batch (Double-click):**
- Double-click `start_server.bat`

**Option C - PowerShell:**
```powershell
.\start_server.ps1
```

### Step 4: Open in Browser
- Go to: **http://localhost:5000**
- You should see the Image Detection Pipeline dashboard

## First Test

1. **Check API Status:**
   - Click Settings tab
   - Click "Check API Status"
   - Should see: ✅ API is properly configured

2. **Try Image Analysis:**
   - Go to "Upload & Analyze" tab
   - Select "General" analysis
   - Upload any image (JPG, PNG, etc.)
   - Click "Analyze Image"
   - Wait for Gemini to analyze
   - See detailed analysis results

3. **Check Saved Images:**
   - Click "Image Gallery" tab
   - See all uploaded images
   - Click to preview

## Available Features

### 📤 Upload & Analyze
- **General**: Full image analysis
- **Objects**: Identify what's in the image
- **Text OCR**: Extract all visible text
- **Faces**: Analyze people in images
- **Custom**: Write your own prompt

### 📄 Document Verification
Automatic validation of:
- Medical reports
- TB/MMR tests
- ID documents
- Work certificates
- And 6+ more

### 🗂️ Image Gallery
- View all uploaded images
- Browse history
- Last 50 images shown

## Troubleshooting

### "GEMINI_API_KEY not configured"
- ✅ Check `.env` file exists
- ✅ Verify API key is correct (not placeholder)
- ✅ Restart Flask server

### "Cannot connect to API"
- ✅ Check internet connection
- ✅ Verify API key has quota
- ✅ Try again in a moment

### Images not saving
- ✅ Training_data folder must exist (auto-created)
- ✅ Folder must be writable
- ✅ Check disk space

## File Structure

```
Image_detection/
├── app.py                 ← Main Flask server
├── index_upload.html      ← Web interface (auto-served)
├── requirements.txt       ← Dependencies
├── .env                   ← Your API key (keep secret!)
├── README.md             ← Full documentation
├── setup_check.py        ← Verify setup
├── start_server.bat      ← Windows batch launcher
├── start_server.ps1      ← PowerShell launcher
├── Training_data/        ← Your uploaded images
└── .gitignore           ← Don't commit .env
```

## API Endpoints

```
POST /api/analyze-image       - Analyze images
POST /api/upload-image        - Upload without analysis
GET  /api/list-images         - See uploaded images
GET  /api/image/<filename>    - Get image
POST /api/verify              - Verify documents
GET  /api/health              - Check API status
GET  /                        - Web interface
```

## Next Steps

1. ✅ Copy your Gemini API key
2. ✅ Update `.env` file
3. ✅ Run `python app.py`
4. ✅ Open http://localhost:5000
5. ✅ Start uploading images!

## Tips & Tricks

💡 **For best results:**
- Use clear, well-lit images
- High resolution = better results
- Specific analysis types work better than "general"
- Use custom prompts for specialized analysis

🎯 **Document verification:**
- Best with clear, flat scans
- Proper lighting helps
- All 4 corners visible
- Recent/valid documents

📊 **Batch processing:**
- Upload multiple times
- All images saved in Training_data
- Gallery shows last 50

## Getting Help

- **Gemini API Issues:** https://ai.google.dev/docs
- **Flask Issues:** https://flask.palletsprojects.com/
- **Image Upload Issues:** Check browser console (F12)

---

**You're all set! 🎉 Start analyzing images with AI!**

Questions? Check the full README.md file for detailed documentation.
