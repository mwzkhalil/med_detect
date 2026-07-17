#!/usr/bin/env python3
"""
Setup verification script for Image Detection Pipeline
Checks all dependencies and configuration
"""

import sys
import os
from pathlib import Path

def check_python_version():
    """Check Python version"""
    print("🔍 Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"   ✅ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        print(f"   ❌ Python {version.major}.{version.minor} - Need 3.8+")
        return False

def check_packages():
    """Check if required packages are installed"""
    print("\n🔍 Checking required packages...")
    required = {
        'flask': 'Flask',
        'flask_cors': 'Flask-CORS',
        'google.generativeai': 'google-generativeai',
        'PIL': 'Pillow',
        'dotenv': 'python-dotenv'
    }
    
    all_ok = True
    for module, package_name in required.items():
        try:
            __import__(module)
            print(f"   ✅ {package_name} - Installed")
        except ImportError:
            print(f"   ❌ {package_name} - NOT installed")
            all_ok = False
    
    if not all_ok:
        print("\n   Run: pip install -r requirements.txt")
    
    return all_ok

def check_env_file():
    """Check .env file and API key"""
    print("\n🔍 Checking .env configuration...")
    env_path = Path(".env")
    
    if not env_path.exists():
        print("   ❌ .env file not found")
        return False
    
    print("   ✅ .env file exists")
    
    try:
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.environ.get("GEMINI_API_KEY", "")
        
        if not api_key or api_key == "your_gemini_api_key_here":
            print("   ❌ GEMINI_API_KEY not configured")
            print("      Get key from: https://ai.google.dev")
            return False
        
        if len(api_key) < 20:
            print("   ⚠️  GEMINI_API_KEY looks too short")
            return False
        
        print("   ✅ GEMINI_API_KEY configured")
        return True
    
    except Exception as e:
        print(f"   ❌ Error reading .env: {e}")
        return False

def check_directories():
    """Check required directories"""
    print("\n🔍 Checking directories...")
    
    training_data = Path("Training_data")
    if training_data.exists():
        print("   ✅ Training_data directory exists")
        return True
    else:
        print("   ⚠️  Creating Training_data directory...")
        try:
            training_data.mkdir(exist_ok=True)
            print("   ✅ Training_data directory created")
            return True
        except Exception as e:
            print(f"   ❌ Could not create directory: {e}")
            return False

def check_html_file():
    """Check if HTML interface exists"""
    print("\n🔍 Checking HTML interface...")
    
    html_path = Path("index_upload.html")
    if html_path.exists():
        print("   ✅ index_upload.html exists")
        return True
    else:
        print("   ❌ index_upload.html not found")
        return False

def test_api_import():
    """Test if we can import and configure Gemini"""
    print("\n🔍 Testing Gemini API import...")
    try:
        import google.generativeai as genai
        print("   ✅ google.generativeai imported successfully")
        return True
    except Exception as e:
        print(f"   ❌ Error importing API: {e}")
        return False

def main():
    """Run all checks"""
    print("=" * 50)
    print("🚀 Image Detection Pipeline - Setup Check")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version()),
        ("Package Dependencies", check_packages()),
        ("Environment File", check_env_file()),
        ("Directories", check_directories()),
        ("HTML Interface", check_html_file()),
        ("API Import", test_api_import()),
    ]
    
    print("\n" + "=" * 50)
    print("📋 Summary:")
    print("=" * 50)
    
    passed = sum(1 for _, result in checks if result)
    total = len(checks)
    
    for name, result in checks:
        status = "✅" if result else "❌"
        print(f"{status} {name}")
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n✨ All checks passed! You're ready to go!")
        print("\nStart the server with:")
        print("   python app.py")
        print("\nThen open: http://localhost:5000")
        return 0
    else:
        print("\n⚠️  Some checks failed. Please review above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
