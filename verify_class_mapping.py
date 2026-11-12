
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import tensorflow as tf
from PIL import Image


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "plant_disease_model.keras"
CONFIG_PATH = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "model.weights.h5"

DATASET_DIR = (
    Path(r"D:\PlantVillage")
    / "New Plant Diseases Dataset(Augmented)"
    / "New Plant Diseases Dataset(Augmented)"
    / "train"
)

# Number of images to test in each class.
# Start small; increase later if necessary.
IMAGES_PER_CLASS = 10

# Fix the random selection so repeated runs are comparable.
RANDOM_SEED = 42


# =========================================================
# 2. CHECK PATHS
# =========================================================

if not DATASET_DIR.is_dir():
    raise FileNotFoundError(
        f"PlantVillage training folder not found:\n{DATASET_DIR}"
    )

if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Model configuration not found:\n{CONFIG_PATH}"
    )

if not WEIGHTS_PATH.is_file():
    raise FileNotFoundError(
        f"Model weights not found:\n{WEIGHTS_PATH}"
    )


# =========================================================
# 3. LOAD DATASET CLASS NAMES
# =========================================================

class_folders = sorted(
    folder
    for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

CLASS_NAMES = [folder.name for folder in class_folders]

print("Number of dataset classes:", len(CLASS_NAMES))


# =========================================================
# 4. LOAD THE MODEL
# =========================================================

print("\nLoading model...")

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    model_config = json.load(file)

model = tf.keras.models.model_from_json(json.dumps(model_config))
model.load_weights(str(WEIGHTS_PATH))

output_count = int(model.output_shape[-1])

print("Model loaded successfully!")
print("Model output count:", output_count)

if output_count != len(CLASS_NAMES):
    raise ValueError(
        f"Model has {output_count} outputs, "
        f"but dataset has {len(CLASS_NAMES)} classes."
    )


# =========================================================
# 5. COLLECT LABELED TEST IMAGES
# =========================================================

rng = np.random.default_rng(RANDOM_SEED)

test_images = []

for true_index, folder in enumerate(class_folders):
    image_paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    )

    if not image_paths:
        print("WARNING: No images found in:", folder.name)
        continue

    number_to_select = min(IMAGES_PER_CLASS, len(image_paths))

    selected_indices = rng.choice(
        len(image_paths),
        size=number_to_select,
        replace=False,
    )

    for selected_index in selected_indices:
        test_images.append(
            (image_paths[int(selected_index)], true_index)
        )

print("Total test images:", len(test_images))


# =========================================================
# 6. PREPARE IMAGES
# =========================================================

images = []
true_indices = []
valid_paths = []

for image_path, true_index in test_images:
    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image_array = np.asarray(image, dtype=np.float32)

        images.append(image_array)
        true_indices.append(true_index)
        valid_paths.append(image_path)

    except Exception as error:
        print("Skipping unreadable image:", image_path)
        print("Reason:", error)

if not images:
    raise RuntimeError("No readable images were found.")

# Images can have different original dimensions, so resize them
# consistently for batching. The model also contains its own
# resize layer; this external resize is used only to create a
# same-sized batch for this diagnostic.
images = np.stack(
    [
        np.asarray(
            Image.fromarray(image.astype(np.uint8)).resize((256, 256)),
            dtype=np.float32,
        )
        for image in images
    ],
    axis=0,
)

true_indices = np.asarray(true_indices, dtype=np.int32)


# =========================================================
# 7. PREDICT
# =========================================================

print("\nRunning diagnostic predictions...")
probabilities = model.predict(images, batch_size=16, verbose=1)

predicted_indices = np.argmax(probabilities, axis=1)


# =========================================================
# 8. COMPARE FOLDER LABELS WITH OUTPUT INDICES
# =========================================================

counts = defaultdict(lambda: defaultdict(int))

for true_index, predicted_index in zip(
    true_indices,
    predicted_indices,
):
    counts[int(true_index)][int(predicted_index)] += 1

correct = int(np.sum(true_indices == predicted_indices))
total = len(true_indices)

print("\n" + "=" * 90)
print("DIAGNOSTIC RESULTS")
print("=" * 90)

print(f"Exact-index matches: {correct}/{total}")
print(f"Exact-index match rate: {correct / total * 100:.2f}%")

print("\nResults by actual dataset folder:")
print("-" * 90)

for true_index, class_name in enumerate(CLASS_NAMES):
    row = counts[true_index]

    if not row:
        continue

    dominant_index, dominant_count = max(
        row.items(),
        key=lambda item: item[1],
    )

    dominant_name = (
        CLASS_NAMES[dominant_index]
        if dominant_index < len(CLASS_NAMES)
        else "UNKNOWN"
    )

    class_total = sum(row.values())

    print(
        f"Actual: {class_name}\n"
        f"  Most common output index: {dominant_index}\n"
        f"  Current alphabetical label at that index: {dominant_name}\n"
        f"  Images with that output: {dominant_count}/{class_total}\n"
    )


# =========================================================
# 9. SAVE RAW DIAGNOSTIC DATA
# =========================================================

output_file = BASE_DIR / "class_mapping_diagnostic.csv"

with open(output_file, "w", encoding="utf-8", newline="") as file:
    import csv

    writer = csv.writer(file)

    writer.writerow(
        [
            "image_path",
            "actual_folder",
            "actual_folder_index",
            "predicted_output_index",
            "alphabetical_label_at_output_index",
            "top_output_score_percent",
        ]
    )

    for i, image_path in enumerate(valid_paths):
        predicted_index = int(predicted_indices[i])

        writer.writerow(
            [
                str(image_path),
                CLASS_NAMES[int(true_indices[i])],
                int(true_indices[i]),
                predicted_index,
                CLASS_NAMES[predicted_index],
                round(float(probabilities[i][predicted_index]) * 100, 2),
            ]
        )

print("\nDetailed diagnostic saved to:")
print(output_file)

print(
    "\nIMPORTANT: This is a diagnostic, not a verified class mapping. "
    "Poor results can reflect an incorrect class order, preprocessing "
    "differences, or a model that does not generalize to these images."
)
