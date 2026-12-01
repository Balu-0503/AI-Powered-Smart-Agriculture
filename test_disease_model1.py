
import os
import json
import tensorflow as tf

MODEL_PATH = os.path.join(
    "models", "disease_detection", "active", "best_model_phase2.keras"
)

MAPPING_PATH = os.path.join(
    "models", "disease_detection", "active", "class_mapping.json"
)

print("Loading disease detection model...")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("\nModel loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

with open(MAPPING_PATH, "r", encoding="utf-8") as f:
    class_mapping = json.load(f)

print("\nClass mapping loaded successfully!")
print("Number of classes:", len(class_mapping))

print("\nLOCAL MODEL TEST: PASSED")
