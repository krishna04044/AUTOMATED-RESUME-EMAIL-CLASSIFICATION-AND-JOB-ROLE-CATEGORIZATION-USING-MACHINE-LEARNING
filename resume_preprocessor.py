"""
Resume Text Extraction and Preprocessing
Handles OCR and text preprocessing for resume classification
"""

import re
import json
from pathlib import Path
import pytesseract
from PIL import Image
import string

# Configure Tesseract path (adjust if needed)
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_text_from_image(image_path):
    """
    Extract text from resume image using OCR
    
    Args:
        image_path: Path to resume image file
    
    Returns:
        Extracted text string
    """
    try:
        img = Image.open(image_path)
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Perform OCR
        text = pytesseract.image_to_string(img, lang='eng')
        
        return text
    except Exception as e:
        print(f"Error extracting text from {image_path}: {e}")
        return ""

def preprocess_text(text):
    """
    Preprocess extracted text for model input
    Same preprocessing as used in training
    
    Args:
        text: Raw extracted text
    
    Returns:
        Preprocessed text string
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def process_resume(image_path, output_dir=None):
    """
    Complete pipeline: Extract text from image and preprocess
    
    Args:
        image_path: Path to resume image
        output_dir: Optional directory to save extracted/preprocessed text
    
    Returns:
        dict with 'filename', 'extracted_text', 'preprocessed_text'
    """
    image_path = Path(image_path)
    filename = image_path.name
    
    print(f"Processing: {filename}")
    
    # Extract text
    print("  - Extracting text via OCR...")
    extracted_text = extract_text_from_image(image_path)
    
    # Preprocess
    print("  - Preprocessing text...")
    preprocessed_text = preprocess_text(extracted_text)
    
    result = {
        'filename': filename,
        'extracted_text': extracted_text,
        'preprocessed_text': preprocessed_text
    }
    
    # Save if output directory provided
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f"{image_path.stem}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"  - Saved to: {output_file}")
    
    return result

def batch_process_resumes(image_folder, output_dir=None):
    """
    Process multiple resume images
    
    Args:
        image_folder: Folder containing resume images
        output_dir: Optional directory to save results
    
    Returns:
        List of processed resume dictionaries
    """
    image_folder = Path(image_folder)
    image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']
    
    image_files = []
    for ext in image_extensions:
        image_files.extend(image_folder.glob(f"*{ext}"))
    
    print(f"\nFound {len(image_files)} resume images")
    print("="*60)
    
    results = []
    for image_path in image_files:
        result = process_resume(image_path, output_dir)
        results.append(result)
        print()
    
    return results

if __name__ == "__main__":
    # Example usage
    print("Resume Preprocessor Module")
    print("Import this module to use OCR and preprocessing functions")
