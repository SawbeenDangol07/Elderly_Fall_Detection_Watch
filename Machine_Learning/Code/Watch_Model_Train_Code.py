import os
import numpy as np
import tensorflow as tf
from google.colab import drive
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, GlobalAveragePooling1D, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# 1. Setup & Data Loading
# ==========================================
drive.mount('/content/drive')
base_path = '/content/drive/MyDrive/Colab Notebooks/Fall Detection/Three Classes/'
out_dir   = '/content/drive/MyDrive/Colab Notebooks'

def load_bin(name, dtype):
    with open(os.path.join(base_path, name), 'rb') as f:
        return np.frombuffer(f.read(), dtype=dtype)

y_train = load_bin('y_train_3', np.uint8)
y_val   = load_bin('y_val_3',   np.uint8)
y_test  = load_bin('y_test_3',  np.uint8)

X_train = load_bin('x_train_3', np.float32).reshape(-1, 512, 1)
X_val   = load_bin('x_val_3',   np.float32).reshape(-1, 512, 1)
X_test  = load_bin('x_test_3',  np.float32).reshape(-1, 512, 1)

raw_weights = np.loadtxt(os.path.join(base_path, 'weights_3.txt'))
class_weights = {0: raw_weights[0], 1: raw_weights[1]}

# ==========================================
# 2. Build & Train 1D-CNN Model
# ==========================================
model = Sequential([
    Input(shape=(512, 1)),
    Conv1D(32, 7, strides=2, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(2),

    Conv1D(64, 5, strides=2, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(2),

    Conv1D(128, 3, activation='relu'),
    GlobalAveragePooling1D(),

    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

early_stop = EarlyStopping(monitor='val_auc', patience=3, restore_best_weights=True, mode='max')

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=2048,
    class_weight=class_weights,
    callbacks=[early_stop]
)

# ==========================================
# 3. Evaluate (Accuracy, Precision, Recall, F1)
# ==========================================
y_pred = (model.predict(X_test, batch_size=2048) > 0.5).astype(int).ravel()

print("\n=== Test Set Evaluation ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.2%}")
print(f"Precision: {precision_score(y_test, y_pred):.2%}")
print(f"Recall   : {recall_score(y_test, y_pred):.2%}")
print(f"F1 Score : {f1_score(y_test, y_pred):.2%}\n")
print(classification_report(y_test, y_pred, target_names=['Non-Fall (0)', 'Fall (1)'], digits=4))

# ==========================================
# 4. Save Keras Model & Convert to INT8 TFLite
# ==========================================
keras_path = f"{out_dir}/fall_detection_cnn.keras"
model.save(keras_path)

def representative_data_gen():
    for i in range(200):
        yield [X_train[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()
tflite_path = f"{out_dir}/fall_detection_model.tflite"
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

keras_kb  = os.path.getsize(keras_path) / 1024
tflite_kb = len(tflite_model) / 1024
print(f"Model Size -> Keras: {keras_kb:.2f} KB | INT8 TFLite: {tflite_kb:.2f} KB ({(1 - tflite_kb/keras_kb)*100:.1f}% reduction)")

# ==========================================
# 5. Export C Header in Pure Python
# ==========================================
header_path = f"{out_dir}/fall_model_data.h"

with open(tflite_path, "rb") as f:
    model_bytes = f.read()

hex_lines = [", ".join(f"0x{b:02x}" for b in model_bytes[i:i+12]) for i in range(0, len(model_bytes), 12)]

with open(header_path, "w") as f:
    f.write("alignas(8) const unsigned char fall_model_data[] = {\n  ")
    f.write(",\n  ".join(hex_lines))
    f.write(f"\n}};\nconst unsigned int fall_model_data_len = {len(model_bytes)};\n")

print(f"Saved C header ({len(model_bytes):,} bytes) to: {header_path}")

# ==========================================
# 6. Quick TFLite Verification Test (Fixed)
# ==========================================
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
in_det  = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()[0]
in_scale, in_zp   = in_det['quantization']
out_scale, out_zp = out_det['quantization']

def test_tflite(sample):
    q_in = np.clip(np.round(sample.reshape(1, 512, 1) / in_scale + in_zp), -128, 127).astype(np.int8)
    interpreter.set_tensor(in_det['index'], q_in)
    interpreter.invoke()
    q_out = interpreter.get_tensor(out_det['index']).item()
    return (float(q_out) - out_zp) * out_scale

fall_prob = test_tflite(X_test[np.where(y_test == 1)[0][0]])
adl_prob  = test_tflite(X_test[np.where(y_test == 0)[0][0]])
print(f"TFLite Check -> Fall sample: {fall_prob:.2%} | Non-Fall sample: {adl_prob:.2%}")