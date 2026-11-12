
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# =========================================================
# 1. PROJECT PATHS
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


# =========================================================
# 2. DEFINE MODEL OUTPUT LABELS
# =========================================================
# These labels are based on the dominant output indices
# observed in class_mapping_diagnostic.csv.
#
# IMPORTANT:
# This mapping is a diagnostic inference, not yet a
# verified original training-time class mapping.

CLASS_NAMES = [
    "Apple___Apple_scab",                                  # 0
    "Apple___Black_rot",                                   # 1
    "Apple___Cedar_apple_rust",                            # 2
    "Apple___healthy",                                     # 3
    "Blueberry___healthy",                                 # 4
    "Cherry_(including_sour)___Powdery_mildew",            # 5
    "Cherry_(including_sour)___healthy",                   # 6
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",  # 7
    "Corn_(maize)___Common_rust_",                         # 8
    "Corn_(maize)___Northern_Leaf_Blight",                 # 9
    "Corn_(maize)___healthy",                              # 10
    "Grape___Black_rot",                                  # 11
    "Grape___Esca_(Black_Measles)",                       # 12
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",         # 13
    "Grape___healthy",                                    # 14
    "Orange___Haunglongbing_(Citrus_greening)",           # 15
    "Peach___Bacterial_spot",                             # 16
    "Peach___healthy",                                    # 17
    "Pepper,_bell___Bacterial_spot",                      # 18
    "Pepper,_bell___healthy",                             # 19
    "Potato___Early_blight",                              # 20
    "Potato___Late_blight",                               # 21
    "Potato___healthy",                                   # 22
    "Raspberry___healthy",                                # 23
    "Soybean___healthy",                                  # 24
    "Squash___Powdery_mildew",                            # 25
    "Strawberry___Leaf_scorch",                           # 26
    "Strawberry___healthy",                               # 27
    "Tomato___Bacterial_spot",                            # 28
    "Tomato___Early_blight",                              # 29
    "Tomato___Late_blight",                               # 30
    "Tomato___Leaf_Mold",                                 # 31
    "Tomato___Septoria_leaf_spot",                        # 32
    "Tomato___Spider_mites Two-spotted_spider_mite",      # 33
    "Tomato___Target_Spot",                               # 34
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",             # 35
    "Tomato___Tomato_mosaic_virus",                       # 36
    "Tomato___healthy",                                   # 37
]


# =========================================================
# 3. VALIDATE DATASET AND LABELS
# =========================================================

if not DATASET_DIR.is_dir():
    raise FileNotFoundError(
        f"Training dataset folder not found:\n{DATASET_DIR}"
    )

dataset_classes = {
    folder.name
    for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
}

if len(CLASS_NAMES) != len(set(CLASS_NAMES)):
    raise ValueError("Duplicate labels found in CLASS_NAMES.")

if set(CLASS_NAMES) != dataset_classes:
    missing = dataset_classes - set(CLASS_NAMES)
    extra = set(CLASS_NAMES) - dataset_classes

    raise ValueError(
        f"Class labels do not match dataset folders.\n"
        f"Missing labels: {sorted(missing)}\n"
        f"Extra labels: {sorted(extra)}"
    )


# =========================================================
# 4. LOAD MODEL CONFIGURATION AND WEIGHTS
# =========================================================

print("Loading plant disease model...")

if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Model configuration not found: {CONFIG_PATH}"
    )

if not WEIGHTS_PATH.is_file():
    raise FileNotFoundError(
        f"Model weights not found: {WEIGHTS_PATH}"
    )

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    model_config = json.load(file)

model = tf.keras.models.model_from_json(json.dumps(model_config))
model.load_weights(str(WEIGHTS_PATH))

print("Model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Number of model outputs:", model.output_shape[-1])
print("Number of class labels:", len(CLASS_NAMES))

if model.output_shape[-1] != len(CLASS_NAMES):
    raise ValueError(
        "Model output count does not match the number of labels."
    )


# =========================================================
# 5. DISEASE PREDICTION FUNCTION
# =========================================================

def predict_disease(image_path):
    """Predict a plant disease from a leaf image."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    try:
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            image_array = np.asarray(image, dtype=np.float32)

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            f"Unable to read the image: {image_path}"
        ) from error

    # The model internally resizes and rescales the image.
    # Pass RGB pixel values in the 0-255 range.
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    top_indices = np.argsort(predictions)[-3:][::-1]

    print("\n========== PREDICTION RESULT ==========")
    print("Image:", image_path.name)
    print("Predicted class:", predicted_class)
    print(f"Model confidence score: {confidence:.2f}%")

    print("\nTop 3 model outputs:")

    for rank, index in enumerate(top_indices, start=1):
        print(
            f"{rank}. {CLASS_NAMES[int(index)]}: "
            f"{float(predictions[index]) * 100:.2f}%"
        )

    print("=======================================\n")

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "top_predictions": [
            {
                "class": CLASS_NAMES[int(index)],
                "confidence": round(
                    float(predictions[index]) * 100, 2
                ),
            }
            for index in top_indices
        ],
    }


# =========================================================
# 6. RUN THE SCRIPT
# =========================================================

if __name__ == "__main__":
    print("\nPlant Disease Detection")
    print("-----------------------")
    print("Enter the full path of a plant leaf image.")

    image_path = input("Image path: ").strip().strip('"')

    try:
        predict_disease(image_path)

    except (FileNotFoundError, ValueError) as error:
        print("\nPrediction failed.")
        print("Reason:", error)

    except Exception as error:
        print("\nAn unexpected error occurred.")
        print(f"{type(error).__name__}: {error}")
