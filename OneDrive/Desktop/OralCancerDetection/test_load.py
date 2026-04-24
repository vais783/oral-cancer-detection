
import os
import sys
import subprocess

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    import seaborn as sns
except ImportError:
    pass

try:
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix
except ImportError:
    pass

import numpy as np
import matplotlib.pyplot as plt
from src.preprocessing import load_images_from_folder
from src.model import build_cnn_model

# from tensorflow.keras.models import load_model # Not used

print("Imports done.")
try:
    # Try loading weights instead of full model to bypass config issues
    print("Building model structure...")
    model = build_cnn_model(input_shape=(128, 128, 3), num_classes=2)
    
    print("Loading weights...")
    model.load_weights("results/oral_cancer_cnn_model.h5")
    
    print("Model weights loaded successfully!")
    
    # Verify prediction
    dummy_input = np.zeros((1, 128, 128, 3))
    model.predict(dummy_input)
    print("Prediction test success!")
    
except Exception as e:
    import traceback
    with open("error.log", "w", encoding="utf-8") as f:
        traceback.print_exc(file=f)
    print(f"Failed: {e}")
