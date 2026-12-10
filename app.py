"""
Flask web application for the AI-Based Traffic Sign Recognition System.

Provides:
- `/`                : Image upload & live CNN traffic sign prediction interface.
- `/dashboard`       : Analytics dashboard (totals, recent predictions, model info, class reference).
- `/history`         : Prediction history log with confidence visualization and clear option.
- `/api/predict`     : JSON endpoint for image upload, validation, and CNN inference.
- `/api/history/clear`: Clears stored prediction history and uploaded images.
- `/api/classes`     : Lists all 43 supported GTSRB traffic sign classes.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
import os
import threading
from typing import Any, Dict, List
import uuid

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from predict import (
    DEFAULT_MODEL_PATH,
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_CLASSES,
    InvalidImageError,
    ModelNotTrainedError,
    TrafficSignPredictor,
    get_all_classes,
    read_image_bgr,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "models")
METRICS_FILE = os.path.join(MODELS_DIR, "model_metrics.json")
HISTORY_FILE = os.path.join(BASE_DIR, "prediction_history.json")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB limit

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "traffic-sign-cnn-dev-key")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

predictor = TrafficSignPredictor(model_path=DEFAULT_MODEL_PATH)
_history_lock = threading.Lock()


def allowed_file(filename: str) -> bool:
    """Validate that the uploaded filename has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_history() -> List[Dict[str, Any]]:
    """Load prediction history entries from JSON storage (newest first)."""
    with _history_lock:
        if not os.path.isfile(HISTORY_FILE):
            return []
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []


def save_history(entries: List[Dict[str, Any]]) -> None:
    """Persist prediction history entries atomically to JSON storage."""
    with _history_lock:
        with open(HISTORY_FILE, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2)


def append_history_entry(entry: Dict[str, Any]) -> None:
    """Prepend a new prediction record so recent predictions appear first."""
    with _history_lock:
        entries: List[Dict[str, Any]] = []
        if os.path.isfile(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                    if isinstance(loaded, list):
                        entries = loaded
            except (json.JSONDecodeError, OSError):
                entries = []

        entries.insert(0, entry)
        # Keep the latest 100 entries to prevent unbounded growth
        entries = entries[:100]
        with open(HISTORY_FILE, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2)


def clear_prediction_history() -> int:
    """Delete all stored prediction records and uploaded user images."""
    removed_files = 0
    with _history_lock:
        if os.path.isfile(HISTORY_FILE):
            os.remove(HISTORY_FILE)

        if os.path.isdir(UPLOAD_FOLDER):
            for fname in os.listdir(UPLOAD_FOLDER):
                if fname == ".gitkeep":
                    continue
                fpath = os.path.join(UPLOAD_FOLDER, fname)
                if os.path.isfile(fpath):
                    try:
                        os.remove(fpath)
                        removed_files += 1
                    except OSError:
                        pass
    return removed_files


def get_model_info() -> Dict[str, Any]:
    """
    Assemble authentic model metadata without inventing metrics if untrained.
    """
    model_exists = predictor.is_model_available()
    info: Dict[str, Any] = {
        "trained": model_exists,
        "model_name": "TrafficSignCNN (TensorFlow / Keras)",
        "model_path": "models/traffic_sign_model.keras",
        "input_size": f"{IMG_WIDTH} x {IMG_HEIGHT} RGB",
        "preprocessing": "BGR -> RGB, Resize (32x32), Normalize [0, 1]",
        "num_classes": NUM_CLASSES,
        "metrics_available": False,
        "train_accuracy": None,
        "val_accuracy": None,
        "test_accuracy": None,
        "test_loss": None,
        "epochs_completed": None,
        "trained_at_utc": None,
        "dataset_samples": None,
        "has_training_plot": os.path.isfile(os.path.join(MODELS_DIR, "training_history.png")),
        "has_confusion_matrix": os.path.isfile(os.path.join(MODELS_DIR, "confusion_matrix.png")),
    }

    if model_exists and os.path.isfile(METRICS_FILE):
        try:
            with open(METRICS_FILE, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            info["metrics_available"] = True
            info["model_name"] = saved.get("model_name", info["model_name"])
            info["train_accuracy"] = saved.get("train_accuracy")
            info["val_accuracy"] = saved.get("val_accuracy")
            info["test_accuracy"] = saved.get("test_accuracy")
            info["test_loss"] = saved.get("test_loss")
            info["epochs_completed"] = saved.get("epochs_completed")
            info["trained_at_utc"] = saved.get("trained_at_utc")
            info["dataset_samples"] = saved.get("dataset_samples")
        except (json.JSONDecodeError, OSError):
            pass

    return info


@app.route("/", methods=["GET"])
def index():
    """Render the main traffic sign recognition page."""
    return render_template(
        "index.html",
        active_page="home",
        model_available=predictor.is_model_available(),
        num_classes=NUM_CLASSES,
        sign_classes=get_all_classes(),
    )


@app.route("/dashboard", methods=["GET"])
def dashboard():
    """Render the system overview & analytics dashboard."""
    history = load_history()
    all_classes = get_all_classes()
    category_counts = dict(Counter(item["category"] for item in all_classes))
    prediction_category_counts = dict(Counter(item.get("category", "Unknown") for item in history))

    avg_confidence = (
        round(sum(float(item.get("confidence", 0.0)) for item in history) / len(history), 2)
        if history
        else None
    )

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        total_predictions=len(history),
        supported_classes=NUM_CLASSES,
        recent_predictions=history[:5],
        avg_confidence=avg_confidence,
        model_info=get_model_info(),
        category_counts=category_counts,
        prediction_category_counts=prediction_category_counts,
        sign_classes=all_classes,
    )


@app.route("/history", methods=["GET"])
def history_page():
    """Render the prediction history table page."""
    history = load_history()
    return render_template(
        "history.html",
        active_page="history",
        history=history,
        total_predictions=len(history),
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Validate an uploaded traffic sign image, run CNN inference, and log history.
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file provided in the request."}), 400

    file = request.files["image"]
    if not file or not file.filename or file.filename.strip() == "":
        return jsonify({"success": False, "error": "Please select an image file to upload."}), 400

    if not allowed_file(file.filename):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Invalid file format. Only JPG, JPEG, and PNG images are supported.",
                }
            ),
            400,
        )

    safe_name = secure_filename(file.filename)
    unique_filename = f"{uuid.uuid4().hex[:12]}_{safe_name}"
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
    file.save(saved_path)

    try:
        # Verify the uploaded bytes decode as a real image before running inference
        read_image_bgr(saved_path)
        result = predictor.predict(saved_path, top_k=3)
    except InvalidImageError as exc:
        if os.path.isfile(saved_path):
            os.remove(saved_path)
        return jsonify({"success": False, "error": str(exc)}), 400
    except ModelNotTrainedError as exc:
        if os.path.isfile(saved_path):
            os.remove(saved_path)
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:
        if os.path.isfile(saved_path):
            os.remove(saved_path)
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"An unexpected error occurred during prediction: {exc}",
                }
            ),
            500,
        )

    image_url = url_for("static", filename=f"uploads/{unique_filename}")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    history_entry = {
        "id": uuid.uuid4().hex[:10],
        "filename": safe_name,
        "image_url": image_url,
        "class_id": result["class_id"],
        "name": result["name"],
        "category": result["category"],
        "description": result["description"],
        "confidence": result["confidence"],
        "timestamp": timestamp,
    }
    append_history_entry(history_entry)

    return jsonify(
        {
            "success": True,
            "prediction": history_entry,
            "top_predictions": result["top_predictions"],
        }
    )


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    """Clear prediction history via JSON API."""
    removed_files = clear_prediction_history()
    return jsonify(
        {
            "success": True,
            "message": f"Prediction history cleared ({removed_files} uploaded image(s) removed).",
        }
    )


@app.route("/history/clear", methods=["POST"])
def form_clear_history():
    """Clear prediction history via standard HTML form submission."""
    clear_prediction_history()
    return redirect(url_for("history_page"))


@app.route("/api/classes", methods=["GET"])
def api_classes():
    """Return all supported GTSRB traffic sign classes."""
    return jsonify({"success": True, "count": NUM_CLASSES, "classes": get_all_classes()})


@app.route("/api/health", methods=["GET"])
def api_health():
    """Health check endpoint reporting model readiness and history count."""
    return jsonify(
        {
            "status": "ok",
            "model_available": predictor.is_model_available(),
            "supported_classes": NUM_CLASSES,
            "total_predictions": len(load_history()),
        }
    )


@app.route("/model-artifact/<filename>", methods=["GET"])
def model_artifact(filename: str):
    """Serve saved evaluation plots from the models/ directory safely."""
    allowed_artifacts = {"training_history.png", "confusion_matrix.png", "class_distribution.png"}
    if filename not in allowed_artifacts:
        return jsonify({"success": False, "error": "Artifact not found."}), 404
    artifact_path = os.path.join(MODELS_DIR, filename)
    if not os.path.isfile(artifact_path):
        return jsonify({"success": False, "error": "Artifact not generated yet."}), 404
    return send_from_directory(MODELS_DIR, filename)


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    """Handle uploads exceeding MAX_CONTENT_LENGTH (5 MB)."""
    return (
        jsonify(
            {
                "success": False,
                "error": "Uploaded image is too large. Maximum allowed file size is 5 MB.",
            }
        ),
        413,
    )


@app.errorhandler(404)
def handle_not_found(_err):
    """Return JSON for unknown API routes or redirect/render cleanly for web pages."""
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "API endpoint not found."}), 404
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
