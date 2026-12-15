"""Vercel Python Function: GET /api for health, POST /api for churn prediction."""

import json
import os
from functools import lru_cache
from http.server import BaseHTTPRequestHandler

import joblib

from api.features import build_features

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best_churn_model.joblib")


@lru_cache(maxsize=1)
def load_model():
    """Load the existing trained pipeline once per serverless instance."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model file is missing from models/best_churn_model.joblib")
    return joblib.load(MODEL_PATH)


def send_json(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            load_model()
            send_json(self, 200, {
                "status": "ok",
                "model_loaded": True,
                "message": "Customer churn prediction API is ready."
            })
        except Exception as exc:
            # Keep the deployment diagnostic useful without exposing a traceback.
            send_json(self, 503, {
                "status": "error",
                "model_loaded": False,
                "message": "The trained model could not be loaded. Check the pinned dependency versions.",
                "detail": str(exc)[:300]
            })

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 20000:
                return send_json(self, 400, {"error": "Send a valid JSON customer record."})

            try:
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return send_json(self, 400, {"error": "Request body must be valid JSON."})

            if not isinstance(payload, dict):
                return send_json(self, 400, {"error": "Request body must be a JSON object."})

            try:
                features = build_features(payload)
            except ValueError as exc:
                return send_json(self, 400, {"error": str(exc)})

            model = load_model()
            probabilities = model.predict_proba(features)[0]
            classes = list(model.classes_)
            positive_index = classes.index(1) if 1 in classes else classes.index("1")
            churn_probability = float(probabilities[positive_index])
            prediction = int(churn_probability >= 0.5)

            send_json(self, 200, {
                "prediction": prediction,
                "label": "Likely to churn" if prediction == 1 else "Not likely to churn",
                "churn_probability": round(churn_probability, 4),
                "churn_probability_percent": round(churn_probability * 100, 2),
                "threshold": 0.5,
                "model": "Logistic Regression pipeline"
            })
        except Exception as exc:
            send_json(self, 503, {
                "error": "Prediction service is unavailable. Check model compatibility and server logs.",
                "detail": str(exc)[:300]
            })

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, fmt, *args):
        # Keep normal request logs concise in the Vercel function output.
        print("API:", fmt % args)
