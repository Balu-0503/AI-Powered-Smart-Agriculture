
import joblib
import pandas as pd
import numpy as np

bundle = joblib.load(
    "models/crop_recommendation_experiment_v2.joblib"
)

model = bundle["model"]
mlb = bundle["label_binarizer"]

# Inspect classifier
classifier = model.named_steps["classifier"]

print("Classifier:", type(classifier).__name__)
print("Number of estimators:", len(classifier.estimators_))
print("Number of labels:", len(mlb.classes_))

# Create a sample input using a real climate record
climate = pd.read_csv("district_climate_seasonal.csv")

row = climate[
    climate["season_complete"].astype(str).str.lower().isin(
        ["true", "1"]
    )
].iloc[[0]]

features = bundle["feature_columns"]
X = row[features]

# Prediction
prediction = model.predict(X)
probability = model.predict_proba(X)

print("\nPrediction shape:", prediction.shape)
print("Probability type:", type(probability).__name__)

if isinstance(probability, np.ndarray):
    print("Probability shape:", probability.shape)
else:
    print("Probability list length:", len(probability))
    print("First probability shape:", probability[0].shape)

print("\nPredicted crops:")
print(mlb.inverse_transform(prediction))
