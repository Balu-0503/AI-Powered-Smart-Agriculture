import json
import os
import tensorflow as tf

MODEL_DIR = "models/plant_disease_model.keras"

config_path = os.path.join(MODEL_DIR, "config.json")
metadata_path = os.path.join(MODEL_DIR, "metadata.json")
weights_path = os.path.join(MODEL_DIR, "model.weights.h5")

for path in [config_path, metadata_path, weights_path]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)

with open(metadata_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("TensorFlow version:", tf.__version__)
print("Configuration loaded successfully.")
print("Metadata loaded successfully.")
print("Metadata contents:", metadata)

print("\nNext, we need to determine the correct model reconstruction method.")
print("We have not loaded the model or verified its predictions yet.")
