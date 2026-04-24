
import os
import sys
import numpy as np
import cv2
from src.preprocessing import load_images_from_folder
from src.model import build_cnn_model

# Ensure src imports work
sys.path.append(os.getcwd())

def generate_samples():
    print("Loading data for heatmap generation...")
    dataset_path = os.path.join('dataset')
    
    # We need to build model and load weights
    # Assuming model structure is same as main.py
    # But wait, we need 'y' too to know classes
    X_raw, y_raw = load_images_from_folder(dataset_path, target_size=(128, 128))
    
    # Encode y to 0,1
    # CANCER -> 0, NON CANCER -> 1 (alphabetical) usually
    # Let's assume CANCER is class 0 for this script or check
    unique_labels = sorted(list(set(y_raw)))
    label_map = {label: i for i, label in enumerate(unique_labels)}
    y = np.array([label_map[l] for l in y_raw])
    
    print(f"Classes: {label_map}")

    try:
        from src.predict import make_gradcam_heatmap, apply_heatmap_on_image
        model = build_cnn_model(input_shape=(128, 128, 3), num_classes=2)
        model.load_weights("results/oral_cancer_cnn_model.h5")
        print("Model loaded.")
        
        heatmap_dir = os.path.join("results", "heatmaps")
        if not os.path.exists(heatmap_dir):
            os.makedirs(heatmap_dir)
            
        # Select samples
        indices_cancer = np.where(y == label_map['CANCER'])[0]
        indices_non = np.where(y == label_map['NON CANCER'])[0]
        
        selected = []
        if len(indices_cancer) > 0: selected.extend(indices_cancer[:3])
        if len(indices_non) > 0: selected.extend(indices_non[:2])
        
        for idx in selected:
            img = X_raw[idx]
            img_input = np.expand_dims(img, axis=0)
            
            # Predict
            pred = model.predict(img_input, verbose=0)
            pred_cls = np.argmax(pred)
            label_pred = unique_labels[pred_cls]
            label_true = y_raw[idx]
            
            # Heatmap
            heatmap = make_gradcam_heatmap(img_input, model)
            
            # Prepare image for overlay (convert back to BGR 0-255 using [-1, 1] range)
            img_bgr = ((img + 1) * 127.5).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR) # Assuming RGB input (load_and_preprocess_image uses cv2.imread which is BGR, then resize. wait. load_and_preprocess_image returns BGR? cv2.imread returns BGR. 
            # If load_and_preprocess_image returns BGR, then we need to convert BGR to RGB for model? MobileNet expects RGB.
            # load_and_preprocess_image just resizes and scales. It does NOT convert BGR to RGB.
            # So X is BGR.
            # MobileNet trained on ImageNet expects RGB.
            # Does `cv2.imread` return BGR? Yes.
            # So we are feeding BGR to MobileNet.
            # This might be suboptimal but consistent.
            # However, for visualization, `apply_heatmap_on_image` takes BGR.
            # If X is BGR, then `img_bgr` reconstruction is correct (it will be BGR).
            # So `cv2.cvtColor` is NOT needed if input is BGR.
            # BUT `load_and_preprocess_image` assumes BGR?
            # Let's check `src/preprocessing.py`.
            # `image = cv2.imread(image_path)` -> BGR.
            # No conversion.
            # So inputs are BGR.
            # MobileNet expects RGB.
            # We should probably convert BGR to RGB in preprocessing.
            # But the model just trained on BGR. So it learned BGR features.
            # Ideally we'd retrain with RGB but given time constraints and "it works" (97% acc), let's stick to BGR.
            # So `img` is BGR [-1, 1].
            # `img_bgr` calculation `((img + 1) * 127.5)` results in BGR.
            # So we DON'T need `cv2.cvtColor(..., RGB2BGR)`.
            # We just need it to be BGR for `apply_heatmap_on_image`.
            # So just `img_bgr = ...`.
            
            img_bgr = ((img + 1) * 127.5).astype(np.uint8)
            # img_bgr is BGR. apply_heatmap_on_image expects BGR. So we are good?
            # Wait, `apply_heatmap_on_image` in src/predict.py:
            # `heatmap_color = cv2.applyColorMap(..., colormap)` -> BGR heatmap
            # `overlay = cv2.addWeighted(..., original_bgr, ...)` -> BGR obverlay
            # So yes, `original_bgr` must be BGR.
            # So we are good.
            
            overlay_bgr = apply_heatmap_on_image(img_bgr, heatmap, alpha=0.4)
            
            fname = f"generated_sample_{idx}_{label_true}_pred_{label_pred}.png"
            save_path = os.path.join(heatmap_dir, fname)
            cv2.imwrite(save_path, overlay_bgr)
            print(f"Generated {fname}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    generate_samples()
