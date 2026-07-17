#!/usr/bin/env python3
"""
Extract pages from PDF and save to Testing_data folder using PyPDF2
"""

import os
import sys
from pathlib import Path
from PyPDF2 import PdfReader, PdfWriter

def extract_pdf_pages(pdf_path, output_dir):
    """Extract all pages from PDF as separate files"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📄 Processing PDF: {pdf_path}")
    print(f"💾 Output directory: {output_dir}")
    print()
    
    # Page naming map based on medical document types
    page_names = {
        0: "01_Candidate_Acknowledgment_Privacy_Notice",
        1: "02_Privacy_Practices_Notice",
        2: "03_Physical_Examination_Report",
        3: "04_Annual_Employee_Assessment_EZ_Living",
        4: "05_TB_Screening_Questionnaire",
        5: "06_Influenza_Vaccination_Declination",
        6: "07_Lab_Results_QuantiFERON_Rubella_Page1",
        7: "08_Lab_Results_QuantiFERON_Rubella_Page2",
        8: "09_Lab_Results_Measles_Antibodies",
    }
    
    try:
        pdf = PdfReader(pdf_path)
        num_pages = len(pdf.pages)
        
        print(f"✅ PDF loaded successfully!")
        print(f"📊 Total pages found: {num_pages}")
        print()
        
        extracted_files = []
        
        for page_num in range(num_pages):
            page_name = page_names.get(page_num, f"page_{page_num + 1:02d}")
            filename = f"{page_name}.pdf"
            filepath = output_path / filename
            
            # Extract individual page
            writer = PdfWriter()
            writer.add_page(pdf.pages[page_num])
            
            with open(filepath, 'wb') as output_file:
                writer.write(output_file)
            
            extracted_files.append(filename)
            print(f"✅ Page {page_num + 1:2d}: {filename}")
        
        print()
        print("=" * 60)
        print(f"📊 Extraction Complete!")
        print("=" * 60)
        print(f"Total pages extracted: {len(extracted_files)}")
        print(f"Output location: {output_path.absolute()}")
        print()
        print("✨ All pages saved to Testing_data folder!")
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    # Find the PDF file in current directory
    pdf_files = list(Path(".").glob("*.pdf"))
    
    if not pdf_files:
        print("❌ No PDF files found in current directory")
        return 1
    
    pdf_path = str(pdf_files[0])
    output_dir = "Testing_data"
    
    print()
    print("=" * 60)
    print("📄 PDF Page Extractor")
    print("=" * 60)
    print()
    
    success = extract_pdf_pages(pdf_path, output_dir)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
