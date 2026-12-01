
import os
import joblib
import sklearn

MODEL_PATH = os.path.join(
    "models",
    "crop_recommendation_experiment_v2.joblib"
)

print("Loading crop recommendation model...")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
label_binarizer = bundle["label_binarizer"]

print("\nMODEL DETAILS")
print("Model:", bundle["model_type"])
print("Training years:", bundle["training_years"])
print("Testing years:", bundle["testing_years"])
print("Crop labels:", len(label_binarizer.classes_))
print("Scikit-learn:", sklearn.__version__)

print("\nModel loaded successfully!")
print("Prediction supported:", hasattr(model, "predict"))
print("Probability supported:", hasattr(model, "predict_proba"))
