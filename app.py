
import os
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import requests

import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai

                                                              
                  
                                                              

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "crop_recommendation_experiment_v2.joblib"
CLIMATE_PATH = BASE_DIR / "district_climate_seasonal.csv"

DISEASE_MODEL_PATH = (
    BASE_DIR / "models" / "backup" / "plant_disease_model_old.keras"
)
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024         

                                                              
                             
                                                              

load_dotenv(BASE_DIR / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

                                                              
                      
                                                              

app = Flask(__name__)

CORS(
    app,
    supports_credentials=True,
    resources={
        r"/api/*": {
            "origins": [
                "http://127.0.0.1:5500",
                "http://localhost:5500",
                "http://127.0.0.1:5000",
                "http://localhost:5000"
            ]
        }
    }
)

                                                              
                                   
                                                              

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Crop model not found: {MODEL_PATH}\n"
        "Ensure crop_recommendation_experiment_v2.joblib "
        "is present in the project root."
    )

if not CLIMATE_PATH.exists():
    raise FileNotFoundError(
        f"Climate dataset not found: {CLIMATE_PATH}\n"
        "Ensure district_climate_seasonal.csv "
        "is present in the project root."
    )

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
mlb = bundle["label_binarizer"]
feature_columns = bundle.get("feature_columns")

climate = pd.read_csv(CLIMATE_PATH)
climate.columns = climate.columns.str.strip()

required_location_columns = {
    "State_Name",
    "District_Name",
    "Season",
}

missing = required_location_columns - set(climate.columns)

if missing:
    raise ValueError(
        f"Climate CSV is missing required columns: {sorted(missing)}"
    )

DEFAULT_FEATURES = [
    "State_Name",
    "District_Name",
    "Season",
    "rainfall_mm",
    "temp_mean_c",
    "temp_min_c",
    "temp_max_c",
]

if feature_columns is None or len(feature_columns) == 0:
    feature_columns = DEFAULT_FEATURES

                                                              
                                           
                                                              

                                                                     
                                                                         
                                                                                
DISEASE_CLASS_NAMES = [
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

if not DISEASE_MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Old disease model not found: {DISEASE_MODEL_PATH}\\n"
        "Place plant_disease_model.keras inside the models/ folder."
    )

                                                                     
                                          
disease_model = tf.keras.models.load_model(
    str(DISEASE_MODEL_PATH),
    compile=False,
)

if disease_model.output_shape[-1] != len(DISEASE_CLASS_NAMES):
    raise ValueError(
        f"Old disease model has {disease_model.output_shape[-1]} outputs, "
        f"but {len(DISEASE_CLASS_NAMES)} class labels are configured."
    )

app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE_BYTES
app.logger.info(
    "Old plant disease model loaded with %d outputs.",
    len(DISEASE_CLASS_NAMES),
)

print("Plant disease model loaded:", DISEASE_MODEL_PATH)
print("Disease model input shape:", disease_model.input_shape)
print("Disease model output shape:", disease_model.output_shape)
print("Number of class labels:", len(DISEASE_CLASS_NAMES))

                                                              
                                     
                                                              

def generate_treatment_advice(crop, disease):
    """Generate cautious, general plant-disease guidance with Gemini."""
    if gemini_client is None:
        return {
            "available": False,
            "message": "Treatment guidance is unavailable because GEMINI_API_KEY is not configured.",
            "source": "Gemini API",
        }

    prompt = f"""
You are an agricultural information assistant helping farmers in India.

Crop: {crop}
Predicted disease: {disease}

Provide simple, cautious guidance under these headings:
1. Disease overview
2. Common symptoms
3. General non-chemical management
4. Prevention methods
5. When to consult an agricultural expert

Safety and accuracy rules:
- Treat the disease as a model prediction, not a confirmed diagnosis.
- Do not invent pesticide names, chemical dosages, application rates,
  pre-harvest intervals, or re-entry intervals.
- Do not claim a recommendation is verified by ICAR, an agricultural
  university, or another authority unless you have actually checked a
  reliable source.
- If a specific treatment cannot be established reliably, say so.
- Recommend confirmation with a local agricultural officer or agricultural
  university before pesticide use.
- Use clear, practical English suitable for farmers in India.
- Do not claim to have searched the internet or consulted sources unless
  that actually happened.
- Keep the response concise and do not guarantee a cure.
"""

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        advice = (response.text or "").strip()
        if not advice:
            raise ValueError("Gemini returned an empty response.")

        return {
            "available": True,
            "message": advice,
            "source": "AI-generated guidance using Gemini",
            "verified": False,
            "warning": (
                "This guidance is not independently verified. Confirm the "
                "diagnosis and treatment with a qualified agricultural expert."
            ),
        }
    except Exception:
        app.logger.exception("Gemini treatment generation failed")
        return {
            "available": False,
            "message": (
                "Treatment guidance could not be generated right now. "
                "Please try again later or consult an agricultural expert."
            ),
            "source": "Gemini API",
        }


def readable_crop_and_disease(predicted_class):
    """Convert a model label such as Tomato___Early_blight to readable text."""
    if "___" not in predicted_class:
        return "Unknown crop", predicted_class.replace("_", " ").strip()

    crop_label, disease_label = predicted_class.split("___", 1)
    crop = crop_label.replace("_", " ").replace(",", "").strip()
    disease = disease_label.replace("_", " ").strip()
    return crop, disease


                                                              
                            
                                                              

def clean_string(value):
    """Convert a value to a stripped string."""
    return str(value).strip()


def get_climate_year(row):
    """Return the year associated with a climate record, if available."""
    for column in (
        "Crop_Year",
        "Year",
        "climate_year",
        "Climate_Year",
    ):
        if column in row.index and pd.notna(row[column]):
            try:
                return int(row[column])
            except (TypeError, ValueError):
                return str(row[column])

    return None


def latest_matching_climate(state, district, season):
    """
    Find the latest available climate record for a state,
    district, and season.
    """
    matches = climate[
        climate["State_Name"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq(state.casefold())
        &
        climate["District_Name"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq(district.casefold())
        &
        climate["Season"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq(season.casefold())
    ].copy()

    if matches.empty:
        return None

    year_column = next(
        (
            column
            for column in (
                "Crop_Year",
                "Year",
                "climate_year",
                "Climate_Year",
            )
            if column in matches.columns
        ),
        None,
    )

    if year_column:
        matches["_year_sort"] = pd.to_numeric(
            matches[year_column],
            errors="coerce",
        )

        matches = matches.sort_values(
            "_year_sort",
            na_position="first",
        )

    return matches.iloc[-1]


def score_crops(input_row):
    """
    Rank crops using the saved crop model.

    Scores are ranking scores, not guaranteed probabilities
    of crop success or yield.
    """
    X = pd.DataFrame(
        [
            {
                column: input_row.get(column, 0)
                for column in feature_columns
            }
        ],
        columns=feature_columns,
    )

                                                             
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        preprocessor = model.named_steps.get("preprocessor")
        classifier = model.named_steps["classifier"]

        X_transformed = (
            preprocessor.transform(X)
            if preprocessor is not None
            else X
        )
    else:
        classifier = model
        X_transformed = X

    estimators = getattr(classifier, "estimators_", None)

    if estimators is None:
        raise RuntimeError(
            "The saved crop model does not expose OneVsRestClassifier "
            "estimators. Verify the model file."
        )

    scores = []

    for estimator in estimators:
        if hasattr(estimator, "predict_proba"):
            probabilities = estimator.predict_proba(X_transformed)[0]

            classes = list(
                getattr(estimator, "classes_", [0, 1])
            )

            positive_index = (
                classes.index(1)
                if 1 in classes
                else len(probabilities) - 1
            )

            score = float(probabilities[positive_index])

        elif hasattr(estimator, "decision_function"):
            decision = float(
                estimator.decision_function(X_transformed)[0]
            )

                                                          
            decision = max(min(decision, 50), -50)
            score = 1.0 / (1.0 + math.exp(-decision))

        else:
            score = float(estimator.predict(X_transformed)[0])

        scores.append(score)

    labels = list(mlb.classes_)

    if len(scores) != len(labels):
        raise RuntimeError(
            f"Model returned {len(scores)} crop scores, "
            f"but the label binarizer contains {len(labels)} labels."
        )

    ranked = sorted(
        zip(labels, scores),
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    return [
        {
            "crop": str(crop),
            "score_percent": round(score * 100, 2),
            "model_score": round(score * 100, 2),
        }
        for crop, score in ranked
    ]

                                                              
                     
                                                              

@app.get("/api/health")
def health():
    return jsonify({
        "status": "success",
        "message": "Crop Recommendation and Treatment API is running",
        "model_type": bundle.get(
            "model_type",
            "saved crop-ranking model",
        ),
        "gemini_configured": gemini_client is not None,
        "gemini_model": GEMINI_MODEL,
    })


                                                              
                                       
                                                              

@app.get("/api/locations")
def locations():
    states = sorted(
        climate["State_Name"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    location_records = (
        climate[["State_Name", "District_Name"]]
        .dropna()
        .astype(str)
        .apply(lambda column: column.str.strip())
        .drop_duplicates()
        .sort_values(["State_Name", "District_Name"])
    )

    return jsonify({
        "status": "success",
        "states": states,
        "locations": [
            {
                "State_Name": row.State_Name,
                "District_Name": row.District_Name,
            }
            for row in location_records.itertuples(index=False)
        ],
    })


                                                              
                          
                                                              

@app.get("/api/seasons")
def seasons():
    state = clean_string(request.args.get("state", ""))
    district = clean_string(request.args.get("district", ""))

    if not state or not district:
        return jsonify({
            "status": "error",
            "message": "Provide state and district query parameters.",
        }), 400

    matches = climate[
        climate["State_Name"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq(state.casefold())
        &
        climate["District_Name"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .eq(district.casefold())
    ]

    available_seasons = sorted(
        matches["Season"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return jsonify({
        "status": "success",
        "seasons": available_seasons,
    })


                                                              
                        
                                                              

@app.post("/api/recommend")
def recommend():
    data = request.get_json(silent=True) or {}

    state = clean_string(data.get("state", ""))
    district = clean_string(data.get("district", ""))
    season = clean_string(data.get("season", ""))

    if not state or not district or not season:
        return jsonify({
            "status": "error",
            "message": "Please provide state, district, and season.",
        }), 400

    row = latest_matching_climate(
        state,
        district,
        season,
    )

    if row is None:
        return jsonify({
            "status": "error",
            "message": (
                "No climate record found for this state, "
                "district, and season."
            ),
        }), 404

    input_row = {
        "State_Name": clean_string(row["State_Name"]),
        "District_Name": clean_string(row["District_Name"]),
        "Season": clean_string(row["Season"]),
        "rainfall_mm": pd.to_numeric(
            row.get("rainfall_mm"),
            errors="coerce",
        ),
        "temp_mean_c": pd.to_numeric(
            row.get("temp_mean_c"),
            errors="coerce",
        ),
        "temp_min_c": pd.to_numeric(
            row.get("temp_min_c"),
            errors="coerce",
        ),
        "temp_max_c": pd.to_numeric(
            row.get("temp_max_c"),
            errors="coerce",
        ),
    }

    numeric_features = [
        "rainfall_mm",
        "temp_mean_c",
        "temp_min_c",
        "temp_max_c",
    ]

    missing_features = [
        column
        for column in numeric_features
        if column in feature_columns
        and pd.isna(input_row[column])
    ]

    if missing_features:
        return jsonify({
            "status": "error",
            "message": (
                "The selected climate record has missing values for: "
                + ", ".join(missing_features)
            ),
        }), 422

    try:
        results = score_crops(input_row)

    except Exception:
        app.logger.exception("Crop recommendation failed")

        return jsonify({
            "status": "error",
            "message": "Crop prediction failed. Check the server logs.",
        }), 500

    year = get_climate_year(row)

    return jsonify({
        "status": "success",
        "state": state,
        "district": district,
        "season": season,
        "climate_data_year": year,
        "recommendations": results,
        "note": (
            "Scores are model ranking scores, not probabilities "
            "of crop success or guaranteed yield."
        ),
    })


                                                              
                                              
                                                              

@app.get("/api/treatment")
def get_treatment():
    disease = request.args.get("disease", "").strip()
    crop = request.args.get("crop", "").strip()

    if not disease:
        return jsonify({
            "status": "error",
            "message": "Please provide a disease name.",
        }), 400

    if not crop:
        return jsonify({
            "status": "error",
            "message": "Please provide a crop name.",
        }), 400

    result = generate_treatment_advice(crop, disease)
    if not result["available"]:
        return jsonify({
            "status": "error",
            "crop": crop,
            "disease": disease,
            "treatment": result,
        }), 503

    return jsonify({
        "status": "success",
        "crop": crop,
        "disease": disease,
        "treatment": result,
    })


                                                              
                             
                                                              

@app.post("/api/detect-disease")
def detect_disease():
    """
    Upload a leaf image as multipart/form-data using field name 'image'.
    Returns the predicted label, model score, top three labels, and
    Gemini-generated general treatment guidance for disease predictions.
    """
    if "image" not in request.files:
        return jsonify({
            "status": "error",
            "message": "Upload a leaf image using the form field named 'image'.",
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file or not uploaded_file.filename:
        return jsonify({
            "status": "error",
            "message": "No image file was selected.",
        }), 400

    image_array = None
    try:
        uploaded_file.stream.seek(0, os.SEEK_END)
        file_size = uploaded_file.stream.tell()
        uploaded_file.stream.seek(0)

        if file_size > MAX_IMAGE_SIZE_BYTES:
            return jsonify({
                "status": "error",
                "message": "Image is too large. Maximum upload size is 10 MB.",
            }), 413

        with Image.open(uploaded_file.stream) as source_image:
            image = source_image.convert("RGB")
                                                                               
                                                                              
            image_array = np.asarray(image, dtype=np.float32).copy()

        if image_array is None or image_array.size == 0:
            raise ValueError("The uploaded image could not be converted to an array.")

    except (UnidentifiedImageError, OSError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": "The uploaded file is not a readable image.",
        }), 400

    try:
        batch = np.expand_dims(image_array, axis=0)
        probabilities = disease_model.predict(batch, verbose=0)[0]

        predicted_index = int(np.argmax(probabilities))
        predicted_class = DISEASE_CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index]) * 100

        top_indices = np.argsort(probabilities)[-3:][::-1]
        top_predictions = [
            {
                "class": DISEASE_CLASS_NAMES[int(index)],
                "confidence": round(float(probabilities[index]) * 100, 2),
            }
            for index in top_indices
        ]

                                                                          
        is_healthy = predicted_class.endswith("___healthy")
        if is_healthy:
            treatment_result = {
                "available": True,
                "message": (
                    "The model classified this leaf as healthy. Continue "
                    "routine monitoring and good crop-prevention practices."
                ),
                "source": "Disease detection model",
                "verified": False,
            }
        else:
            crop, disease = readable_crop_and_disease(predicted_class)
            treatment_result = generate_treatment_advice(crop, disease)

        return jsonify({
            "status": "success",
            "predicted_class": predicted_class,
            "confidence_percent": round(confidence, 2),
            "top_predictions": top_predictions,
            "treatment": treatment_result,
            "mapping_note": (
                "Disease output labels are based on diagnostic inference and "
                "must be confirmed against the original training-time class "
                "mapping before production use."
            ),
        })

    except Exception as error:
        app.logger.exception("Plant disease prediction failed")
        return jsonify({
            "status": "error",
            "message": f"Disease prediction failed: {str(error)}",
        }), 500



                                                              
                                       
                                                              

NASA_DAILY_PATH = BASE_DIR / "data" / "nasa_power_daily.csv"
NASA_STATUS_PATH = BASE_DIR / "data" / "nasa_power_update_status.json"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMETERS = "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M"


def load_nasa_daily_data():
    """Load locally cached NASA POWER daily records, if available."""
    if not NASA_DAILY_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(NASA_DAILY_PATH)


@app.get("/api/climate/status")
def nasa_climate_status():
    """Return local NASA POWER cache status and last successful update."""
    status = {
        "status": "success",
        "available": NASA_DAILY_PATH.exists(),
        "file": str(NASA_DAILY_PATH.name),
        "last_successful_update_utc": None,
        "record_count": 0,
        "date_range": None,
    }

    if NASA_STATUS_PATH.exists():
        try:
            status.update(json.loads(NASA_STATUS_PATH.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            app.logger.exception("Could not read NASA climate status file")

    if NASA_DAILY_PATH.exists():
        try:
            cached = pd.read_csv(NASA_DAILY_PATH)
            status["record_count"] = int(len(cached))
            if not cached.empty and "date" in cached.columns:
                status["date_range"] = {
                    "from": str(cached["date"].min()),
                    "to": str(cached["date"].max()),
                }
        except Exception:
            app.logger.exception("Could not inspect NASA climate cache")

    return jsonify(status)


@app.get("/api/climate/latest")
def nasa_climate_latest():
    """Return the most recent cached NASA POWER records, optionally by location."""
    cached = load_nasa_daily_data()
    if cached.empty:
        return jsonify({
            "status": "error",
            "message": "No NASA climate data is cached yet. Run a climate update first."
        }), 404

    location = request.args.get("location", "").strip()
    if location and "location" in cached.columns:
        cached = cached[
            cached["location"].astype(str).str.casefold() == location.casefold()
        ]

    if cached.empty:
        return jsonify({
            "status": "error",
            "message": "No cached NASA climate records found for that location."
        }), 404

    if "date" in cached.columns:
        cached = cached.sort_values("date")

    try:
        limit = min(max(int(request.args.get("limit", 30)), 1), 500)
    except ValueError:
        return jsonify({"status": "error", "message": "limit must be an integer."}), 400

    records = cached.tail(limit).replace({np.nan: None}).to_dict(orient="records")
    return jsonify({
        "status": "success",
        "count": len(records),
        "location": location or "all",
        "records": records,
        "note": "NASA POWER gridded/reanalysis-based estimates; not direct station measurements."
    })


@app.post("/api/climate/update")
def update_nasa_climate():
    """
    Fetch and append NASA POWER daily data.
    Local-development endpoint. Protect this endpoint with authentication
    before deploying the API publicly.
    """
    data = request.get_json(silent=True) or {}

    try:
        latitude = float(data["latitude"])
        longitude = float(data["longitude"])
        start_date = str(data["start"])
        end_date = str(data["end"])
        location = str(data.get("location", "Unnamed location")).strip()
        datetime.strptime(start_date, "%Y%m%d")
        datetime.strptime(end_date, "%Y%m%d")
    except (KeyError, TypeError, ValueError):
        return jsonify({
            "status": "error",
            "message": (
                "Provide latitude, longitude, start and end. "
                "Dates must use YYYYMMDD format."
            )
        }), 400

    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return jsonify({"status": "error", "message": "Invalid latitude or longitude."}), 400
    if start_date > end_date:
        return jsonify({"status": "error", "message": "Start date must not be after end date."}), 400

    params = {
        "parameters": NASA_PARAMETERS,
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": start_date,
        "end": end_date,
        "format": "JSON",
        "time-standard": "LST",
    }

    try:
        response = requests.get(NASA_POWER_URL, params=params, timeout=90)
        response.raise_for_status()
        payload = response.json()
        parameter_data = payload.get("properties", {}).get("parameter", {})
        if not parameter_data:
            raise ValueError("NASA POWER returned no parameter data.")

        first_values = next(iter(parameter_data.values()))
        rows = []
        for date_key in first_values:
            row = {
                "date": datetime.strptime(date_key, "%Y%m%d").date().isoformat(),
                "location": location,
                "latitude": latitude,
                "longitude": longitude,
                "source": "NASA POWER",
            }
            for parameter, values in parameter_data.items():
                value = values.get(date_key)
                row[parameter] = None if value in (-999, -999.0, None) else value
            rows.append(row)

        new_data = pd.DataFrame(rows)
        if new_data.empty:
            raise ValueError("NASA POWER returned an empty date range.")

        NASA_DAILY_PATH.parent.mkdir(parents=True, exist_ok=True)
        if NASA_DAILY_PATH.exists():
            old_data = pd.read_csv(NASA_DAILY_PATH)
            combined = pd.concat([old_data, new_data], ignore_index=True)
        else:
            combined = new_data

        combined = combined.drop_duplicates(
            subset=["date", "latitude", "longitude", "source"],
            keep="last"
        ).sort_values(["location", "date"])
        combined.to_csv(NASA_DAILY_PATH, index=False)

        status_data = {
            "last_successful_update_utc": datetime.now(timezone.utc).isoformat(),
            "last_requested_location": location,
            "last_requested_start": start_date,
            "last_requested_end": end_date,
            "last_records_received": int(len(new_data)),
            "total_cached_records": int(len(combined)),
            "source": "NASA POWER",
        }
        NASA_STATUS_PATH.write_text(
            json.dumps(status_data, indent=2),
            encoding="utf-8"
        )

        return jsonify({
            "status": "success",
            "message": "NASA POWER climate data fetched and saved.",
            **status_data,
            "saved_file": str(NASA_DAILY_PATH.name),
            "note": "These are gridded/reanalysis-based estimates, not direct station measurements."
        })

    except requests.RequestException:
        app.logger.exception("NASA POWER request failed")
        return jsonify({
            "status": "error",
            "message": "Could not retrieve data from NASA POWER. Try again later."
        }), 502
    except (ValueError, KeyError):
        app.logger.exception("Unexpected NASA POWER response")
        return jsonify({
            "status": "error",
            "message": "NASA POWER returned an unexpected or empty response."
        }), 502


                                                              
                        
                                                              

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", 5000)),
        debug=True,
    )

