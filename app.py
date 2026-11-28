from pathlib import Path

import math
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_REGISTRY = {
    "random_forest": ("optimized_final_random_forest_model.pkl", "Random Forest"),
    "gradient_boosting": ("optimized_final_gradient_boosting_model.pkl", "Gradient Boosting"),
    "svm": ("optimized_final_svm_model.pkl", "SVM"),
}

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
    "primary_purpose": {
        "Other",
        "Summarizing",
        "Understanding concepts",
        "Coding & Debugging",
    },
    "answer_verification": {"Always", "Often", "Sometimes", "Rarely", "Never"},
}
NUMERIC_RANGES = {
    "noai_performance_score": (1, 10),
}

app = Flask(__name__)

models = {}
for model_key, (filename, display_name) in MODEL_REGISTRY.items():
    model_path = BASE_DIR / filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    loaded_model = joblib.load(model_path)
    if not hasattr(loaded_model, "feature_names_in_"):
        raise RuntimeError(f"{display_name} does not expose feature_names_in_.")
    models[model_key] = {
        "model": loaded_model,
        "name": display_name,
        "columns": list(loaded_model.feature_names_in_),
    }

REFERENCE_COLUMNS = models["random_forest"]["columns"]
for model_key, model_info in models.items():
    if model_info["columns"] != REFERENCE_COLUMNS:
        raise RuntimeError(f"{model_info['name']} was trained with different features.")


def _validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    required = set(ALLOWED_VALUES) | set(NUMERIC_RANGES)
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
            raise ValueError(f"{field} must be a whole number from {minimum} to {maximum}.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field} must be a whole number from {minimum} to {maximum}."
            ) from exc
        if not number.is_integer() or not minimum <= number <= maximum:
            raise ValueError(f"{field} must be a whole number from {minimum} to {maximum}.")
        validated[field] = int(number)

    return validated


def _make_model_input(values):
    semester_map = {
        "1st": 1, "2nd": 2, "3rd": 3, "4th": 4,
        "5th": 5, "6th": 6, "7th": 7,
        "Other (School or Collage or Higher Degree)": 0,
    }
    cgpa_map = {
        "< 3.00": 1,
        "3.00 - 3.5": 2,
        ">3.5": 3,
        "I am not an university level student . I dont have CGPA.": 0,
    }
    verification_map = {
        "Never": 0,
        "Rarely": 1,
        "Sometimes": 2,
        "Often": 3,
        "Always": 4,
    }
    row = {
        "sem": semester_map[values["semester"]],
        "cgpa": cgpa_map[values["cgpa"]],
        "answer_verification": verification_map[values["answer_verification"]],
        "noai_performance_score_imputed": values["noai_performance_score"],
    }
    purpose = values["primary_purpose"]
    for column in REFERENCE_COLUMNS:
        if column.startswith("ai_purpose_"):
            row[column] = int(column == f"ai_purpose_{purpose}")
    return pd.DataFrame([row]).reindex(columns=REFERENCE_COLUMNS, fill_value=0)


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
    model_results = {}
    dependent_probabilities = []

    for model_key, model_info in models.items():
        model = model_info["model"]
        prediction = int(model.predict(features)[0])

        if hasattr(model, "predict_proba"):
            class_probabilities = model.predict_proba(features)[0]
            dependent_probability = float(
                class_probabilities[list(model.classes_).index(1)]
            )
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(features)[0])
            dependent_probability = 1.0 / (1.0 + math.exp(-score))
        else:
            return jsonify({
                "error": f"{model_info['name']} cannot provide prediction confidence."
            }), 500

        dependent_probabilities.append(dependent_probability)
        model_results[model_key] = {
            "name": model_info["name"],
            "prediction": prediction,
            "probability_dependent": dependent_probability,
        }

    dependent_probability = sum(dependent_probabilities) / len(dependent_probabilities)
    prediction = 1 if dependent_probability >= 0.5 else 0
    confidence = dependent_probability if prediction == 1 else 1.0 - dependent_probability

    return jsonify(
        {
            "prediction": prediction,
            "label": "AI Dependent" if prediction == 1 else "AI Independent",
            "probability_dependent": dependent_probability,
            "confidence": confidence,
            "model_results": model_results,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
