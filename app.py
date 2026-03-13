from flask import Flask, request, jsonify
import joblib
import os
import pandas as pd

from preprocess import FEATURE_COLUMNS

app = Flask(__name__)

MODEL_PATH = "swipe_auth_model.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

def extract_features(json_data):
    missing = [col for col in FEATURE_COLUMNS if col not in json_data]
    if missing:
        return None, missing, None

    row = {}
    for col in FEATURE_COLUMNS:
        row[col] = json_data[col]

    df = pd.DataFrame([row])

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_columns = [col for col in FEATURE_COLUMNS if df[col].isna().any()]
    if bad_columns:
        return None, None, bad_columns

    return df, None, None

@app.route("/")
def home():
    return "Swipe auth API is running."

@app.route("/authenticate/<user_id>", methods=["POST"])
def authenticate(user_id):
    model = load_model()
    if model is None:
        return jsonify({
            "match": False,
            "message": "Model file not found. Train the model first."
        }), 500

    data = request.get_json(silent=True)
    if not data:
        return jsonify({
            "match": False,
            "message": "No JSON body received."
        }), 400

    X_input, missing, bad_columns = extract_features(data)

    if missing:
        return jsonify({
            "match": False,
            "message": f"Missing fields: {', '.join(missing)}"
        }), 400

    if bad_columns:
        return jsonify({
            "match": False,
            "message": f"Invalid numeric values in: {', '.join(bad_columns)}"
        }), 400

    try:
        predicted_user = str(model.predict(X_input)[0])
        is_match = predicted_user == str(user_id)

        return jsonify({
            "match": is_match,
            "message": "Matched" if is_match else f"Not matched. Predicted user: {predicted_user}"
        }), 200

    except Exception as e:
        return jsonify({
            "match": False,
            "message": f"Prediction error: {str(e)}"
        }), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)