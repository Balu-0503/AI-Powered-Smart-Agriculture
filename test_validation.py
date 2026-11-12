
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "plant_disease_model.keras"
CONFIG_PATH = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "model.weights.h5"

VALID_DIR = (
    Path(r"D:\PlantVillage")
    / "New Plant Diseases Dataset(Augmented)"
    / "New Plant Diseases Dataset(Augmented)"
    / "valid"
)

# ==========================================
# 2. LOAD CLASS LABELS
# ==========================================

# Use the mapping currently being tested.
# This mapping is inferred from the earlier diagnostic.
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# ==========================================
# 3. VALIDATE PATHS
# ==========================================

if not VALID_DIR.is_dir():
    raise FileNotFoundError(
        f"Validation dataset not found: {VALID_DIR}"
    )

if len(CLASS_NAMES) != 38:
    raise ValueError("Expected exactly 38 class labels.")

# ==========================================
# 4. LOAD MODEL
# ==========================================

print("Loading model...")

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    model_config = json.load(file)

model = tf.keras.models.model_from_json(json.dumps(model_config))
model.load_weights(str(WEIGHTS_PATH))

if model.output_shape[-1] != len(CLASS_NAMES):
    raise ValueError("Model output count and label count differ.")

print("Model loaded successfully.")

# ==========================================
# 5. LOAD VALIDATION IMAGES
# ==========================================

image_paths = []
true_labels = []

for folder in sorted(VALID_DIR.iterdir()):
    if not folder.is_dir():
        continue

    if folder.name not in CLASS_NAMES:
        print("Skipping unknown class:", folder.name)
        continue

    label_index = CLASS_NAMES.index(folder.name)

    for image_path in folder.iterdir():
        if image_path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }:
            image_paths.append(image_path)
            true_labels.append(label_index)

if not image_paths:
    raise RuntimeError("No validation images were found.")

print("Validation images:", len(image_paths))
print("Classes:", len(set(true_labels)))

# ==========================================
# 6. RUN PREDICTIONS
# ==========================================

correct = 0
total = len(image_paths)
class_results = {
    name: {"correct": 0, "total": 0}
    for name in CLASS_NAMES
}

batch_size = 32

for start in range(0, total, batch_size):
    batch_paths = image_paths[start:start + batch_size]
    batch_labels = true_labels[start:start + batch_size]

    images = []

    for image_path in batch_paths:
        with Image.open(image_path) as img:
            image = img.convert("RGB")
            images.append(np.asarray(image, dtype=np.float32))

    batch_array = np.stack(images, axis=0)

    # The model internally resizes and rescales its inputs.
    probabilities = model.predict(batch_array, verbose=0)
    predicted_indices = np.argmax(probabilities, axis=1)

    for true_index, predicted_index in zip(
        batch_labels, predicted_indices
    ):
        class_name = CLASS_NAMES[true_index]
        class_results[class_name]["total"] += 1

        if int(predicted_index) == true_index:
            correct += 1
            class_results[class_name]["correct"] += 1

    print(f"Processed {min(start + batch_size, total)}/{total}")

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

accuracy = (correct / total) * 100

print("\n========== VALIDATION RESULTS ==========")
print(f"Total images: {total}")
print(f"Correct predictions: {correct}")
print(f"Incorrect predictions: {total - correct}")
print(f"Overall validation accuracy: {accuracy:.2f}%")

print("\nPer-class accuracy:")

for name, result in class_results.items():
    if result["total"] == 0:
        continue

    class_accuracy = (
        result["correct"] / result["total"]
    ) * 100

    print(
        f"{name}: {class_accuracy:.2f}% "
        f"({result['correct']}/{result['total']})"
    )

print("========================================")
