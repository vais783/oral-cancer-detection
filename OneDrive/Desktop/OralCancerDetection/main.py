# main.py

import os
import sys
import subprocess

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    import seaborn as sns
except ImportError:
    print("Seaborn not found. Installing...")
    install("seaborn")
    import seaborn as sns

try:
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score, roc_curve, auc, roc_auc_score
except ImportError:
    print("Scikit-learn not found. Installing...")
    install("scikit-learn")
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score, roc_curve, auc, roc_auc_score

import numpy as np
import matplotlib.pyplot as plt
from src.preprocessing import load_images_from_folder
from src.model import build_cnn_model


# ... (imports remain)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", type=str, help="Path to image for prediction")
    args = parser.parse_args()

    # Define common variables/imports that might be needed
    # (Already imported at top level)

    if args.predict:
        # Prediction Mode
        image_path = args.predict
        if not os.path.exists(image_path):
            print(f"Error: File not found: {image_path}")
            sys.exit(1)
        
        # Load model explicitly here to avoid running training code
        # But imports are already done.
        
        try:
            # We need predict_image logic here or import it.
            # Importing src.predict might trigger the DLL issue if we are not careful?
            # But main.py imports work?
            # main.py imports src.model (TF) and src.preprocessing (CV2).
            # So main.py environment is safe.
            # We can just import predict_image from src.predict?
            # Wait, src.predict imports TF.
            # If we import src.predict here, it should be fine because main.py *already* loaded TF and CV2 via other imports successfully?
            # Actually main.py loads src.model (TF) and src.preprocessing (CV2).
            # So TF and CV2 are loaded.
            # So importing src.predict should be fine.
            
            from src.predict import predict_image
            label, confidence, overlay_pil = predict_image(image_path)
            
            # Print structured output for GUI to parse
            print("---PREDICTION_START---")
            print(f"LABEL:{label}")
            print(f"CONFIDENCE:{confidence:.2f}")
            
            overlay_path = "prediction_result.png"
            if overlay_pil:
                overlay_pil.save(overlay_path)
                print(f"OVERLAY:{os.path.abspath(overlay_path)}")
            else:
                 print("OVERLAY:NONE")
            print("---PREDICTION_END---")
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            sys.exit(1)
            
    else:
        # ... (Existing Training Logic)
        # Set dataset path
        dataset_path = os.path.join('dataset')

        # Load images and labels
        print("Loading images...")
        X, y = load_images_from_folder(dataset_path, target_size=(128, 128))
        print(f"Total images loaded: {len(X)}")

        # Encode labels (CANCER, NON CANCER → 0, 1)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

        # Build model
        model = build_cnn_model(input_shape=(128, 128, 3), num_classes=2)

        # Train model
        print("Training model...")
        history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

        # Save model
        model.save("results/oral_cancer_cnn_model.h5")
        print("Model training complete and saved to results/")

        # Make predictions on test set
        print("\nEvaluating model on test set...")
        y_pred_probs = model.predict(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Calculate ROC and AUC
        if len(np.unique(y_test)) == 2:
             fpr, tpr, thresholds = roc_curve(y_test, y_pred_probs[:, 0], pos_label=0)
             roc_auc = auc(fpr, tpr)
             print(f"Test AUC (Cancer class): {roc_auc:.4f}")
        else:
             roc_auc = 0.5 # Fallback
             print("Test AUC: N/A (single class or issue)")

        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Test Precision: {precision:.4f}")
        print(f"Test Recall: {recall:.4f}")
        print(f"Test F1-Score: {f1:.4f}")

        # Create visualizations
        fig = plt.figure(figsize=(16, 12))

        # 1. Accuracy plot
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
        ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Loss plot
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
        ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
        ax2.set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Metrics comparison
        ax3 = plt.subplot(2, 3, 3)
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
        values = [accuracy, precision, recall, f1, roc_auc]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        bars = ax3.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.5)
        ax3.set_title('Test Set Metrics', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Score')
        ax3.set_ylim([0, 1])
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. Confusion Matrix
        ax4 = plt.subplot(2, 3, 4)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax4,
                    xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
        ax4.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        ax4.set_ylabel('True Label')
        ax4.set_xlabel('Predicted Label')

        # 5. ROC Curve
        ax5 = plt.subplot(2, 3, 5)
        if len(np.unique(y_test)) == 2:
            ax5.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        ax5.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax5.set_xlim([0.0, 1.0])
        ax5.set_ylim([0.0, 1.05])
        ax5.set_xlabel('False Positive Rate')
        ax5.set_ylabel('True Positive Rate')
        ax5.set_title('Receiver Operating Characteristic (Cancer)', fontsize=12, fontweight='bold')
        ax5.legend(loc="lower right")
        ax5.grid(True, alpha=0.3)

        # 6. Class distribution
        ax6 = plt.subplot(2, 3, 6)
        unique, counts = np.unique(y_test, return_counts=True)
        labels_dist = ['Non-Cancer', 'Cancer']
        colors_dist = ['#2ca02c', '#d62728']
        wedges, texts, autotexts = ax6.pie(counts, labels=labels_dist, autopct='%1.1f%%',
                                             colors=colors_dist, startangle=90, textprops={'fontsize': 10})
        ax6.set_title('Test Set Class Distribution', fontsize=12, fontweight='bold')
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        plt.tight_layout()
        plt.savefig('results/model_performance_graphs.png', dpi=300, bbox_inches='tight')
        print("\nGraphs saved to results/model_performance_graphs.png")
        # plt.show() # Disabled to avoid blocking execution if headless
        
        # --- Generate Sample Heatmaps ---
        print("\nGenerating sample heatmaps for test set...")
        heatmap_dir = os.path.join("results", "heatmaps")
        if not os.path.exists(heatmap_dir):
            os.makedirs(heatmap_dir)
            
        try:
            from src.predict import make_gradcam_heatmap, apply_heatmap_on_image
            import cv2
            
            # Select a few indices to visualize (e.g., first 5)
            visual_indices = []
            # Find indices for class 0 (Cancer) and 1 (Non-Cancer)
            indices_0 = np.where(y_test == 0)[0]
            indices_1 = np.where(y_test == 1)[0]
            
            if len(indices_0) > 0: visual_indices.extend(indices_0[:3]) # 3 Cancer
            if len(indices_1) > 0: visual_indices.extend(indices_1[:2]) # 2 Non-Cancer
            
            for idx in visual_indices:
                img_tensor = np.expand_dims(X_test[idx], axis=0) # (1, 128, 128, 3)
                
                # Predict
                pred = model.predict(img_tensor, verbose=0)
                pred_cls = np.argmax(pred)
                true_cls = y_test[idx]
                
                label_pred = label_encoder.inverse_transform([pred_cls])[0]
                label_true = label_encoder.inverse_transform([true_cls])[0]
                
                # Generate Heatmap
                heatmap = make_gradcam_heatmap(img_tensor, model)
                
                # Prepare image for overlay (convert back to BGR 0-255 using [-1, 1] range)
                img_bgr = ((X_test[idx] + 1) * 127.5).astype(np.uint8)
                img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)
                
                overlay_bgr = apply_heatmap_on_image(img_bgr, heatmap, alpha=0.4)
                
                # Save
                fname = f"sample_{idx}_True_{label_true}_Pred_{label_pred}.png"
                save_path = os.path.join(heatmap_dir, fname)
                cv2.imwrite(save_path, overlay_bgr)
                print(f"Saved heatmap: {save_path}")
                
        except Exception as e:
            print(f"Error generating sample heatmaps: {e}")
        
        print("\n" + "="*50)
        print("TRAINING COMPLETE!")
        print("="*50)
