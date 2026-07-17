# Image Detection Pipeline with Gemini Vision

A complete image analysis pipeline using Flask and Google's Gemini Vision API. Upload images and get intelligent analysis powered by generative AI.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Conda environment "Kavida" (already installed)
- Gemini API key

### Setup

1. **Activate the Conda environment:**
   ```bash
   conda activate kavida
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Key:**
   - Get your Gemini API key from [https://ai.google.dev](https://ai.google.dev)
   - Open the `.env` file in the project root
   - Replace `your_gemini_api_key_here` with your actual API key:
     ```
     GEMINI_API_KEY=your_actual_api_key_here
     ```
   - Save the file

4. **Run the server:**
   ```bash
   python app.py
   ```

5. **Access the interface:**
   - Open your browser and go to: `http://localhost:5000`
   - You should see the Image Detection Pipeline dashboard

## 📋 Features

### Upload & Analyze
- **General Analysis**: Comprehensive image analysis covering all aspects
- **Object Detection**: Identify and locate objects in images
- **Text OCR**: Extract and read all visible text
- **Face Analysis**: Analyze faces and their characteristics
- **Custom Prompts**: Write your own analysis instructions

### Image Gallery
- View all uploaded images
- Browse image history (last 50 images)
- See upload timestamps and file information

### Document Verification
Support for multiple document types:
- Physical Examination Reports
- QuantiFERON TB Tests
- MMR Immunity Tests
- Sure Registry Checks
- Proof of Identity
- Social Security Cards
- HHA/PCA Certificates
- Orientation Documents
- I-9 Forms
- General Signed Documents

### Settings
- Check API configuration status
- View setup instructions
- Verify Gemini API connectivity

## 📁 Project Structure

```
Image_detection/
├── app.py                 # Flask application with all endpoints
├── index_upload.html      # Web interface
├── requirements.txt       # Python dependencies
├── .env                   # API configuration (create this)
├── Training_data/         # Uploaded images stored here
└── README.md             # This file
```

## 🔌 API Endpoints

### Image Analysis
- **POST** `/api/analyze-image` - Analyze an image
  - Form data: `file` (image), `analysis_type` (general|objects|text|faces), `custom_prompt` (optional)
  - Returns: analysis results and saved filename

### Image Upload
- **POST** `/api/upload-image` - Upload without analysis
  - Form data: `file` (image)
  - Returns: filename and saved path

### Image Management
- **GET** `/api/list-images` - List all uploaded images
- **GET** `/api/image/<filename>` - Retrieve a specific image

### Document Verification
- **POST** `/api/verify` - Verify a document
  - Form data: `file`, `doc_type`
  - Returns: verification results in JSON

### System
- **GET** `/api/health` - Check API status and configuration

## 🎯 Usage Examples

### Example 1: Analyze a Product Image
1. Go to "Upload & Analyze" tab
2. Select "General" analysis type
3. Upload a product photo
4. Click "Analyze Image"
5. Get detailed analysis of the product

### Example 2: Extract Text from Document
1. Go to "Upload & Analyze" tab
2. Select "Text OCR" analysis type
3. Upload a document image
4. Wait for text extraction
5. Copy the extracted text

### Example 3: Verify Medical Document
1. Go to "Document Verify" tab
2. Select appropriate document type (e.g., "Physical Examination Report")
3. Upload the document image
4. Get structured verification results

## 🛠️ Troubleshooting

### "GEMINI_API_KEY not configured"
- Make sure `.env` file exists in the project root
- Verify your API key is correctly set
- Restart the Flask server after updating `.env`

### API errors
- Check your internet connection
- Verify Gemini API key has appropriate permissions
- Check API quota on your Google AI account

### Images not saving
- Ensure `Training_data` directory exists and is writable
- Check disk space availability
- Verify Flask has write permissions to the directory

## 📊 Supported Image Formats
- JPEG (.jpg, .jpeg)
- PNG (.png)
- GIF (.gif)
- WebP (.webp)

## 🔒 Security Notes
- Keep your `.env` file safe - never commit it to version control
- API key should be treated as a secret
- All uploads are stored locally in `Training_data` directory

## 📝 Environment Variables
```
GEMINI_API_KEY=your_api_key_here
```

## 🎓 Gemini Vision Model Info
- Model: `gemini-1.5-flash` (fast and efficient)
- Supports: Images up to 4MB
- Instant analysis and structured responses

## 💡 Tips
- Use specific analysis types for better results
- For complex analysis, use custom prompts
- Check Settings tab to verify API is working
- Gallery shows last 50 uploaded images

## 📞 Support
For issues with Gemini API, visit: https://ai.google.dev/docs

---

**Happy Analyzing! 🎉**
