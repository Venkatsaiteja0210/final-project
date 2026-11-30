from flask import Flask, request, jsonify
from flask_cors import CORS

import os
import joblib
import pandas as pd

from study_planner import generate_study_plan
 
app = Flask(__name__)

# Allow requests from your GitHub Pages site.
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": "https://venkatsaiteja0210.github.io"
        }
    }
)

# Files in the same folder as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.joblib")

# Features must match the model's training features.
FEATURES = [
    "G1",
    "G2",
    "studytime",
    "absences",
    "failures",
    "age",
]

# Load the trained model
model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("EduPredict AI model loaded successfully!")
else:
    print(f"Warning: trained model not found at {MODEL_PATH}")

# Home API
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "project": "EduPredict AI",
        "message": "Student Exam Score Estimator API",
        "status": "Running",
    })

# Health check API
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
    })

# Prediction API
@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "ML model is unavailable. Check that best_model.joblib exists."
        }), 503

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid request. Send JSON data."
            }), 400

        # Check required fields
        for feature in FEATURES:
            if feature not in data:
                return jsonify({
                    "error": f"Missing input: {feature}"
                }), 400

        # Convert input values
        student_data = {}

        for feature in FEATURES:
            value = data[feature]

            if isinstance(value, bool):
                raise ValueError("Boolean values are not accepted.")

            student_data[feature] = float(value)

        # Validate feature ranges
        limits = {
            "G1": (0, 20),
            "G2": (0, 20),
            "studytime": (1, 4),
            "absences": (0, 93),
            "failures": (0, 3),
            "age": (15, 22),
        }

        for feature, (minimum, maximum) in limits.items():
            value = student_data[feature]

            if (
                not pd.notna(value)
                or not value.is_integer()
                or not minimum <= value <= maximum
            ):
                return jsonify({
                    "error": (
                        f"{feature} must be a whole number "
                        f"between {minimum} and {maximum}."
                    )
                }), 400

        # Validate target score
        target_score = float(data.get("target_score", 15))

        if (
            not pd.notna(target_score)
            or not target_score.is_integer()
            or not 0 <= target_score <= 20
        ):
            return jsonify({
                "error": "Target score must be a whole number between 0 and 20."
            }), 400

        # Prepare model input and predict
        input_data = pd.DataFrame([student_data], columns=FEATURES)
        prediction = float(model.predict(input_data)[0])
        prediction = max(0, min(20, prediction))

        # Generate study plan
        study_plan = generate_study_plan(
            predicted_score=prediction,
            target_score=target_score,
            studytime=int(student_data["studytime"]),
        )

        if prediction >= target_score:
            message = (
                "Your predicted score meets your target. "
                "Continue your learning routine!"
            )
        else:
            message = (
                "Your predicted score is below your target. "
                "Follow the study recommendations to work towards your goal."
            )

        return jsonify({
            "success": True,
            "predicted_score": round(prediction, 2),
            "target_score": target_score,
            "message": message,
            "study_plan": study_plan,
        }), 200

    except (ValueError, TypeError, OverflowError):
        return jsonify({
            "error": "Please provide valid numerical inputs."
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "An unexpected prediction error occurred."
        }), 500

if __name__ == "__main__":
    # Render supplies PORT when it starts the web service.
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )
