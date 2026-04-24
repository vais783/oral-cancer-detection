
import os
import sys
import numpy as np
import cv2

# Force flush of stdout
sys.stdout.reconfigure(line_buffering=True)

print(f"CWD: {os.getcwd()}")
sys.path.insert(0, os.getcwd())

try:
    import src.predict
    print(f"Loaded src.predict from: {src.predict.__file__}")
    
    from src.predict import predict_image
    
    # Create a dummy image to test prediction without needing a file on disk if possible, 
    # but the function reads from disk. So use a real file.
    dataset_dir = "dataset"
    sample_image = None
    for root, dirs, files in os.walk(dataset_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                sample_image = os.path.join(root, file)
                break
        if sample_image:
            break
            
    if not sample_image:
        print("No sample image found")
        sys.exit(1)
        
    print(f"Testing on {sample_image}")
    result = predict_image(sample_image)
    print("Prediction returned")
    
except Exception as e:
    print(f"CRITICAL ERROR: {e}")
    import traceback
    traceback.print_exc()
