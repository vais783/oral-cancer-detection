# src/preprocessing.py

import cv2
import numpy as np
import os

def load_and_preprocess_image(image_path, target_size=(128, 128)):
    """Loads an image, resizes it, and normalizes pixel values."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = cv2.resize(image, target_size)
    image = (image / 127.5) - 1.0  # Normalize to [-1, 1] for MobileNetV2
    return image

def load_images_from_folder(folder_path, target_size=(128, 128)):
    """Loads and preprocesses all images from a folder (non-recursive)."""
    images = []
    labels = []

    for label in os.listdir(folder_path):
        label_path = os.path.join(folder_path, label)
        if not os.path.isdir(label_path):
            continue
        for filename in os.listdir(label_path):
            img_path = os.path.join(label_path, filename)
            try:
                img = load_and_preprocess_image(img_path, target_size)
                images.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Skipping {img_path}: {e}")
    
    return np.array(images), np.array(labels)
