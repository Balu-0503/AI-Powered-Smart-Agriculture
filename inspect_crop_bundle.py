
import joblib
import numpy as np

MODEL_PATH = "models/crop_recommendation_experiment_v2.joblib"

print("Loading crop recommendation model...")
bundle = joblib.load(MODEL_PATH)

print("\n========== BUNDLE CONTENTS ==========")

for key, value in bundle.items():
    print(f"\nKey: {key}")
    print("Type:", type(value).__name__)

    if isinstance(value, (str, int, float, list, tuple)):
        print("Value:", value)

    elif isinstance(value, np.ndarray):
        print("Shape:", value.shape)

print("\n========== MODEL DETAILS ==========")

model = bundle["model"]

print("Model class:", type(model).__name__)
print("Model module:", type(model).__module__)

if hasattr(model, "get_params"):
    print("\nModel parameters:")
    print(model.get_params())

print("\n========== LABEL DETAILS ==========")

lb = bundle["label_binarizer"]

print("Number of crop labels:", len(lb.classes_))
print("Crop labels:")
print(lb.classes_)

print("\n========== FEATURE DETAILS ==========")

print("Feature columns:", bundle.get("feature_columns"))

print("\n========== EVALUATION METADATA ==========")

print("Training years:", bundle.get("training_years"))
print("Testing years:", bundle.get("testing_years"))

print("\nInspection completed.")
