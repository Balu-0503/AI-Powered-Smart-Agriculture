
import json
from pathlib import Path
import tensorflow as tf

MODEL_DIR = Path("models/plant_disease_model.keras")
CONFIG_PATH = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "model.weights.h5"

print("TensorFlow version:", tf.__version__)

if not CONFIG_PATH.exists():
    raise FileNotFoundError(f"Missing model config: {CONFIG_PATH}")

if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(f"Missing model weights: {WEIGHTS_PATH}")

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    model_config = json.load(file)

print("Config loaded successfully.")
print("Model type:", model_config.get("class_name"))

try:
    model = tf.keras.models.model_from_json(json.dumps(model_config))
    print("Model architecture reconstructed successfully.")

    model.load_weights(str(WEIGHTS_PATH))
    print("Model weights loaded successfully.")

    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Number of output classes:", model.output_shape[-1])

except Exception as error:
    print("Model loading failed.")
    print("Error type:", type(error).__name__)
    print("Error details:", error)
