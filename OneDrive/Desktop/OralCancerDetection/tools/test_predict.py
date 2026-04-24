from src.predict import predict_image
import os

dataset_dir = os.path.join('dataset')
# search for an image file in subfolders
for root, dirs, files in os.walk(dataset_dir):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(root, f)
            try:
                label, conf, overlay = predict_image(path)
                print(f"Test image: {path}")
                print(f"Prediction: {label}  Confidence: {conf:.2f}%")
                if overlay is not None:
                    out_path = os.path.join('results', 'overlay_test.png')
                    overlay.save(out_path)
                    print(f"Overlay saved to {out_path}")
                else:
                    print("No overlay generated (non-cancer or error)")
                raise SystemExit
            except Exception as e:
                print('Failed on', path, e)
                continue
print('No valid image found in dataset')
