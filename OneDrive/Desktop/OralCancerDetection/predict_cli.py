import argparse
import sys
import os

# Add src to path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import predict_image (TensorFlow) FIRST to avoid DLL conflicts
from src.predict import predict_image

import cv2
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Oral Cancer Detection Prediction CLI")
    parser.add_argument("image_path", help="Path to the image file to predict")
    args = parser.parse_args()

    image_path = args.image_path

    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
        sys.exit(1)

    print(f"Processing image: {image_path}")
    
    try:
        label, confidence, overlay_pil = predict_image(image_path)
        
        print("-" * 30)
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2f}%")
        print("-" * 30)

        if overlay_pil:
            output_path = "prediction_overlay.png"
            overlay_pil.save(output_path)
            print(f"Grad-CAM overlay saved to {output_path}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
