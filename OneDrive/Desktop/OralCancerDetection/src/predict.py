# src/predict.py

import os
import sys
import numpy as np
print("DEBUG: src.predict module loaded")

# Attempt to fix DLL load failure by mirroring main.py import order
try:
    import sklearn
except ImportError:
    pass

import cv2
from src.preprocessing import load_and_preprocess_image
from src.model import build_cnn_model

# Model loading
class_labels = ['CANCER', 'NON CANCER']
_MODEL = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        try:
            # Build structure and load weights (safer than load_model for config mismatch)
            _MODEL = build_cnn_model(input_shape=(128, 128, 3), num_classes=2)
            _MODEL.load_weights("results/oral_cancer_cnn_model.h5")
        except Exception as e:
            raise ImportError(f"Failed to load model: {e}")
    return _MODEL

def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None):
    """Generates a Grad-CAM heatmap for the top predicted class."""
    import tensorflow as tf
    
    img_tensor = tf.convert_to_tensor(img_array)
    
    # Find the last conv layer if not provided
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D,)):
                last_conv_layer_name = layer.name
                break
    last_conv_layer = model.get_layer(last_conv_layer_name)

    grad_model = tf.keras.models.Model(
        [model.inputs], [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        top_pred_index = tf.argmax(predictions[0])
        top_class_channel = predictions[:, top_pred_index]

    grads = tape.gradient(top_class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    return heatmap

def apply_heatmap_on_image(original_bgr, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET, threshold=0.45):
    """
    Applies Grad-CAM heatmap overlay and draws a boundary around the high-activation region.
    """
    # Resize heatmap to match image dimensions
    heatmap = cv2.resize(heatmap, (original_bgr.shape[1], original_bgr.shape[0]))
    
    # Normalize heatmap just in case
    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)
    
    # 1. Create Heatmap Overlay
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    
    # Create a mask for the heatmap (show it where activation > 0.2 to avoid cluttering background)
    heatmap_mask = (heatmap > 0.2).astype(np.uint8) * 255
    
    # 2. Blend Heatmap
    # We apply the heatmap to the whole image but weighted by the heatmap intensity might be better?
    # Simple approach: standard cv2.addWeighted for the whole image makes everything colored.
    # Better approach: Masked blending.
    
    overlay = original_bgr.copy()
    
    # Blend only where heatmap is significant
    # Or just blend everything and let the dark parts of the heatmap (blue) show?
    # Standard Grad-CAM usually blends the whole image.
    overlay = cv2.addWeighted(heatmap_color, alpha, original_bgr, 1 - alpha, 0)
    
    # 3. Draw Boundary (Contour detection on high-activation region)
    # Threshold for "Cancerous Region" boundary
    _, binary_mask = cv2.threshold(heatmap, threshold, 1, cv2.THRESH_BINARY)
    binary_mask = np.uint8(binary_mask)
    
    # Morphological operations to smooth the mask and fill holes
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours
    if contours:
        # Cyan color for boundary, thicker line
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 3)
        
        # Optional: Add label near the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        cv2.putText(overlay, "Suspicious Area", (x, y - 10), cv2.AUTH_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return overlay

def predict_image(image_path):
    """Predicts the class and returns label, confidence and overlay PIL image (if cancer)."""
    model = _get_model()
    import tensorflow as tf

    # Load original image (for visualization)
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Create model input
    img = load_and_preprocess_image(image_path, target_size=(128, 128))
    img_input = np.expand_dims(img, axis=0).astype(np.float32)

    predictions = model.predict(img_input)
    predicted_class = int(np.argmax(predictions))
    confidence = float(np.max(predictions)) * 100.0

    label = class_labels[predicted_class]

    # Generate Grad-CAM overlay for any prediction (user request)
    overlay_pil = None
    try:
        print("DEBUG: Calling make_gradcam_heatmap...")
        heatmap = make_gradcam_heatmap(img_input, model)
        print("DEBUG: Heatmap generated.")
        
        print("DEBUG: Calling apply_heatmap_on_image...")
        overlay_bgr = apply_heatmap_on_image(orig_bgr, heatmap, alpha=0.45)
        print("DEBUG: Overlay generated.")
        
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image

        overlay_pil = Image.fromarray(overlay_rgb)
    except Exception as e:
        print(f"Error generating overlay: {e}")
        import traceback
        traceback.print_exc()
        overlay_pil = None

    return label, confidence, overlay_pil
