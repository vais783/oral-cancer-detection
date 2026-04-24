
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
import sys
import os

# Add current directory to sys.path
sys.path.append(os.getcwd())

try:
    from src.predict import predict_image
    print("Imports successful!")
except Exception as e:
    print(f"Import failed: {e}")
    sys.exit(1)
