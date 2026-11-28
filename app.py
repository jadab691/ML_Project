from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Random_Forest.pkl"

CATEGORICAL_FIELDS = (
    "semester",
    "cgpa",
    "ai_frequency",
    "ai_hours",
    "primary_purpose",
    "use_before_trying",
    "copypaste_frequency",
    "double_check_frequency",
)

ALLOWED_VALUES = {
    "semester": {
        "1st",
        "2nd",
        "3rd",
        "4th",
        "5th",
        "6th",
        "7th",
        "Other (School or Collage or Higher Degree)",
    },
    "cgpa": {
        "< 3.00",
        "3.00 - 3.5",
        ">3.5",
        "I am not an university level student . I dont have CGPA.",
    },
    "ai_frequency": {
        "Multiple times a day",
        "Daily",
        "Sometimes",
        "Rarely",
        "Never",
    },
    "ai_hours": {"<1 hour", "1-3 hours", "3-5 hours", ">5 hours", "5+ hours"},
    "primary_purpose": {
        "Other",
        "Summarizing",
        "Understanding concepts",
    },
    "use_before_trying": {"Always", "Often", "Sometimes", "Rarely", "Never"},
    "copypaste_frequency": {"Always", "Often", "Sometimes", "Rarely", "Never"},
    "double_check_frequency": {"Always", "Often", "Sometimes", "Rarely", "Never"},
}

NUMERIC_RANGES = {
    "confidence_without_ai": (1, 5),
    "ai_age_score": (1, 10),
    "ai_price_score": (1, 10),
    "noai_price_score": (1, 10),
    "noai_age_score": (1, 10),
}

app = Flask(__name__)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
if not hasattr(model, "feature_names_in_"):
    raise RuntimeError(
        "The model does not expose feature_names_in_; exact training-column "
        "alignment is not possible."
    )

MODEL_COLUMNS = list(model.feature_names_in_)
if len(MODEL_COLUMNS) != model.n_features_in_:
    raise RuntimeError("The model's feature names do not match its input shape.")


def _validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    required = set(CATEGORICAL_FIELDS) | set(NUMERIC_RANGES)
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    validated = {}
    for field, allowed in ALLOWED_VALUES.items():
        value = payload[field]
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"Invalid value for {field}.")
        validated[field] = value

    for field, (minimum, maximum) in NUMERIC_RANGES.items():
        value = payload[field]
        if isinstance(value, bool):
            raise ValueError(f"{field} must be a number from {minimum} to {maximum}.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field} must be a number from {minimum} to {maximum}."
            ) from exc
        if not number.is_integer() or not minimum <= number <= maximum:
            raise ValueError(f"{field} must be a whole number from {minimum} to {maximum}.")
        validated[field] = int(number)

    # The model's training data names this category "5+ hours".
    validated["ai_hours"] = {
        ">5 hours": "5+ hours",
    }.get(validated["ai_hours"], validated["ai_hours"])
    return validated


def _make_model_input(values):
    row = pd.DataFrame([values])
    encoded = pd.get_dummies(row, columns=list(CATEGORICAL_FIELDS), dtype=int)
    return encoded.reindex(columns=MODEL_COLUMNS, fill_value=0)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    try:
        values = _validate_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    features = _make_model_input(values)
    prediction = int(model.predict(features)[0])
    class_probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    dependent_probability = float(class_probabilities[classes.index(1)])
    confidence = (
        dependent_probability if prediction == 1 else 1.0 - dependent_probability
    )

    return jsonify(
        {
            "prediction": prediction,
            "label": "AI Dependent" if prediction == 1 else "AI Independent",
            "probability_dependent": dependent_probability,
            "confidence": confidence,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
