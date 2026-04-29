"""
Quick Example Script - Resume Classification
Demonstrates how to use the resume classification system
"""

import os
from pathlib import Path

def setup_directories():
    """Create necessary directories"""
    dirs = [
        r"d:\Resume Detection Revamped\models",
        r"d:\Resume Detection Revamped\uploaded_resumes",
        r"d:\Resume Detection Revamped\classification_results"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✓ Created: {dir_path}")

def main():
    print("="*60)
    print("RESUME CLASSIFICATION - QUICK START")
    print("="*60)
    
    # Setup directories
    print("\nSetting up directories...")
    setup_directories()
    
    print("\n" + "="*60)
    print("STEPS TO USE:")
    print("="*60)
    
    print("\n1. INSTALL DEPENDENCIES:")
    print("   Run: pip install -r requirements.txt")
    print("   This includes PyTorch for the HAN model.")
    
    print("\n2. TEST THE MODEL:")
    print("   Run: python test_han.py")
    print("   Verify HAN model is working correctly.")
    
    print("\n3. TRAIN THE HAN MODEL:")
    print("   Run: python train_han_classifier.py")
    print("   This will train the HAN model on your preprocessed resume data.")
    print("   Training takes ~30-45 minutes with GPU.")
    
    print("\n4. ADD RESUMES TO CLASSIFY:")
    print("   Place resume images in: uploaded_resumes/")
    print("   Supported formats: PNG, JPG, JPEG, TIFF, BMP")
    
    print("\n5. CLASSIFY RESUMES:")
    print("   Run: python classify_resumes_han.py")
    print("   Results will be saved in: classification_results/")
    print("   Includes attention visualizations!")
    
    print("\n" + "="*60)
    print("TIPS:")
    print("="*60)
    print("- GPU is recommended for faster training")
    print("- Ensure resumes are clear and readable")
    print("- Install Tesseract OCR if not already installed")
    print("- See HAN_README.md for detailed HAN documentation")
    print("- Expected accuracy: 91-96% with HAN model")
    
    print("\n✓ Ready to go!")

if __name__ == "__main__":
    main()
