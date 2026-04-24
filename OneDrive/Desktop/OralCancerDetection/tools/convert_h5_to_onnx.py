"""Small helper to convert a Keras H5 model to ONNX.
Usage: run inside the venv where TensorFlow is importable.

python tools/convert_h5_to_onnx.py
"""
import os
import sys

MODEL_H5 = os.path.join('results', 'oral_cancer_cnn_model.h5')
MODEL_ONNX = os.path.join('results', 'oral_cancer_cnn_model.onnx')

if not os.path.exists(MODEL_H5):
    print('H5 model not found at', MODEL_H5)
    sys.exit(1)

try:
    import tensorflow as tf
except Exception as e:
    print('Failed to import TensorFlow:', e)
    print('Run this script in an environment where TensorFlow can be imported.')
    sys.exit(1)

try:
    import tf2onnx
except Exception:
    print('Please install tf2onnx: pip install tf2onnx')
    sys.exit(1)

print('Loading Keras model...')
model = tf.keras.models.load_model(MODEL_H5)

print('Converting to ONNX...')
spec = (tf.TensorSpec((None,)+model.input_shape[1:], tf.float32, name='input'),)
output_path = MODEL_ONNX
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=output_path)
print('Saved ONNX model to', output_path)