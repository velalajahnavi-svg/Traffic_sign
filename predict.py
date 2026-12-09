"""
Inference and preprocessing module for the AI-Based Traffic Sign Recognition System.

This module provides:
1. Official GTSRB 43-class metadata (name, category, and driver explanation).
2. A shared image preprocessing pipeline used identically during both model
   training (`train_model.py`) and live web inference (`app.py`).
3. The `TrafficSignPredictor` class that loads the saved Keras CNN model
   and returns real class predictions and confidence percentages.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Standard input dimensions expected by the trained CNN model.
# Keeping these constants in one place prevents training/inference skew.
IMG_WIDTH: int = 32
IMG_HEIGHT: int = 32
IMG_SIZE: Tuple[int, int] = (IMG_WIDTH, IMG_HEIGHT)
NUM_CLASSES: int = 43

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_sign_model.keras")


class ModelNotTrainedError(FileNotFoundError):
    """Raised when inference is requested before a trained CNN model exists."""


class InvalidImageError(ValueError):
    """Raised when an image file cannot be decoded or is invalid."""


# Complete metadata for all 43 classes in the German Traffic Sign Recognition Benchmark (GTSRB).
TRAFFIC_SIGN_CLASSES: Dict[int, Dict[str, Any]] = {
    0: {
        "id": 0,
        "name": "Speed limit (20km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 20 km/h. Commonly placed in school zones, narrow streets, or shared pedestrian areas.",
    },
    1: {
        "id": 1,
        "name": "Speed limit (30km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 30 km/h. Typical in residential neighborhoods and low-speed urban zones.",
    },
    2: {
        "id": 2,
        "name": "Speed limit (50km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 50 km/h. Standard speed limit inside built-up urban areas.",
    },
    3: {
        "id": 3,
        "name": "Speed limit (60km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 60 km/h. Used on major urban arterial roads or approaching town boundaries.",
    },
    4: {
        "id": 4,
        "name": "Speed limit (70km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 70 km/h. Common before intersections or curves on rural highways.",
    },
    5: {
        "id": 5,
        "name": "Speed limit (80km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 80 km/h. Applied on dual carriageways, bridges, or stretches with moderate traffic.",
    },
    6: {
        "id": 6,
        "name": "End of speed limit (80km/h)",
        "category": "End of Restriction",
        "description": "Marks the end of the 80 km/h speed restriction; normal highway speed limits apply afterward.",
    },
    7: {
        "id": 7,
        "name": "Speed limit (100km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 100 km/h. Typical on open rural roads and expressway sections.",
    },
    8: {
        "id": 8,
        "name": "Speed limit (120km/h)",
        "category": "Speed Limit",
        "description": "Maximum legal speed is 120 km/h. Used on high-speed motorways and controlled-access highways.",
    },
    9: {
        "id": 9,
        "name": "No passing",
        "category": "Prohibitory",
        "description": "Overtaking other motor vehicles is prohibited until the restriction ends or is canceled.",
    },
    10: {
        "id": 10,
        "name": "No passing for vehicles over 3.5 metric tons",
        "category": "Prohibitory",
        "description": "Heavy goods vehicles exceeding 3.5 metric tons are not allowed to overtake other vehicles.",
    },
    11: {
        "id": 11,
        "name": "Right-of-way at the next intersection",
        "category": "Priority",
        "description": "You have priority over cross traffic at the upcoming intersection. Proceed with caution.",
    },
    12: {
        "id": 12,
        "name": "Priority road",
        "category": "Priority",
        "description": "You are traveling on a priority road and have right-of-way at intersections until an 'End of priority road' sign appears.",
    },
    13: {
        "id": 13,
        "name": "Yield",
        "category": "Priority",
        "description": "Slow down and give way to traffic on the intersecting or priority road before entering.",
    },
    14: {
        "id": 14,
        "name": "Stop",
        "category": "Priority",
        "description": "Come to a complete stop at the stop line or intersection, check all directions, and yield before proceeding.",
    },
    15: {
        "id": 15,
        "name": "No vehicles",
        "category": "Prohibitory",
        "description": "Entry is prohibited for all types of vehicles in both directions (pedestrian-only or closed zone).",
    },
    16: {
        "id": 16,
        "name": "Vehicles over 3.5 metric tons prohibited",
        "category": "Prohibitory",
        "description": "Trucks and heavy vehicles with a gross weight over 3.5 metric tons are not permitted beyond this sign.",
    },
    17: {
        "id": 17,
        "name": "No entry",
        "category": "Prohibitory",
        "description": "Do not enter this road or lane from your direction; commonly marks one-way streets or exit ramps.",
    },
    18: {
        "id": 18,
        "name": "General caution",
        "category": "Warning",
        "description": "Warns drivers of an unspecified hazard ahead. Reduce speed and stay alert for changing road conditions.",
    },
    19: {
        "id": 19,
        "name": "Dangerous curve to the left",
        "category": "Warning",
        "description": "Sharp or hazardous bend to the left ahead. Slow down before entering the curve.",
    },
    20: {
        "id": 20,
        "name": "Dangerous curve to the right",
        "category": "Warning",
        "description": "Sharp or hazardous bend to the right ahead. Reduce speed and stay in your lane.",
    },
    21: {
        "id": 21,
        "name": "Double curve",
        "category": "Warning",
        "description": "Series of two or more consecutive curves ahead, starting to the left. Maintain a safe, controlled speed.",
    },
    22: {
        "id": 22,
        "name": "Bumpy road",
        "category": "Warning",
        "description": "Uneven road surface, dips, or speed humps ahead. Slow down to maintain vehicle control.",
    },
    23: {
        "id": 23,
        "name": "Slippery road",
        "category": "Warning",
        "description": "Road surface may become slippery when wet, icy, or covered with loose material. Avoid sudden braking.",
    },
    24: {
        "id": 24,
        "name": "Road narrows on the right",
        "category": "Warning",
        "description": "The carriageway narrows from the right side ahead. Prepare to merge and watch adjacent traffic.",
    },
    25: {
        "id": 25,
        "name": "Road work",
        "category": "Warning",
        "description": "Construction or maintenance zone ahead. Watch for workers, lane shifts, and temporary speed limits.",
    },
    26: {
        "id": 26,
        "name": "Traffic signals",
        "category": "Warning",
        "description": "Traffic light-controlled intersection ahead. Be prepared to stop if the signal changes.",
    },
    27: {
        "id": 27,
        "name": "Pedestrians",
        "category": "Warning",
        "description": "Pedestrian crossing or heavy foot traffic zone ahead. Yield to pedestrians crossing the road.",
    },
    28: {
        "id": 28,
        "name": "Children crossing",
        "category": "Warning",
        "description": "Indicates proximity to a school, playground, or area frequented by children. Drive slowly and vigilantly.",
    },
    29: {
        "id": 29,
        "name": "Bicycles crossing",
        "category": "Warning",
        "description": "Cyclists frequently cross or merge onto the roadway ahead. Check blind spots and yield as required.",
    },
    30: {
        "id": 30,
        "name": "Beware of ice/snow",
        "category": "Warning",
        "description": "Risk of ice or packed snow on the road surface ahead. Increase following distance and brake gently.",
    },
    31: {
        "id": 31,
        "name": "Wild animals crossing",
        "category": "Warning",
        "description": "Wild animals such as deer may cross the road unexpectedly, especially at dawn, dusk, or in wooded areas.",
    },
    32: {
        "id": 32,
        "name": "End of all speed and passing limits",
        "category": "End of Restriction",
        "description": "Cancels all previously posted temporary speed limits and overtaking prohibitions.",
    },
    33: {
        "id": 33,
        "name": "Turn right ahead",
        "category": "Mandatory",
        "description": "Drivers must turn right at the upcoming junction or follow the road curving right.",
    },
    34: {
        "id": 34,
        "name": "Turn left ahead",
        "category": "Mandatory",
        "description": "Drivers must turn left at the upcoming junction or follow the road curving left.",
    },
    35: {
        "id": 35,
        "name": "Ahead only",
        "category": "Mandatory",
        "description": "Traffic must proceed straight ahead only; turning left or right is prohibited.",
    },
    36: {
        "id": 36,
        "name": "Go straight or right",
        "category": "Mandatory",
        "description": "Drivers may proceed straight ahead or turn right, but turning left is prohibited.",
    },
    37: {
        "id": 37,
        "name": "Go straight or left",
        "category": "Mandatory",
        "description": "Drivers may proceed straight ahead or turn left, but turning right is prohibited.",
    },
    38: {
        "id": 38,
        "name": "Keep right",
        "category": "Mandatory",
        "description": "Pass to the right side of the obstacle, traffic island, or median ahead.",
    },
    39: {
        "id": 39,
        "name": "Keep left",
        "category": "Mandatory",
        "description": "Pass to the left side of the obstacle, traffic island, or median ahead.",
    },
    40: {
        "id": 40,
        "name": "Roundabout mandatory",
        "category": "Mandatory",
        "description": "Indicates a roundabout intersection ahead; drivers must travel in the indicated circular direction.",
    },
    41: {
        "id": 41,
        "name": "End of no passing",
        "category": "End of Restriction",
        "description": "Marks the end of the general overtaking ban; passing is permitted again if safe and legal.",
    },
    42: {
        "id": 42,
        "name": "End of no passing by vehicles over 3.5 metric tons",
        "category": "End of Restriction",
        "description": "Marks the end of the overtaking ban for heavy vehicles exceeding 3.5 metric tons.",
    },
}


def get_sign_info(class_id: int) -> Dict[str, Any]:
    """Return structured metadata for a given GTSRB class ID."""
    return TRAFFIC_SIGN_CLASSES.get(
        int(class_id),
        {
            "id": int(class_id),
            "name": f"Unknown Sign (Class {class_id})",
            "category": "Unknown",
            "description": "No metadata is available for this traffic sign class.",
        },
    )


def get_all_classes() -> List[Dict[str, Any]]:
    """Return all supported traffic sign classes ordered by class ID."""
    return [TRAFFIC_SIGN_CLASSES[idx] for idx in sorted(TRAFFIC_SIGN_CLASSES)]


def read_image_bgr(image_path: str) -> np.ndarray:
    """
    Safely read an image from disk as a BGR NumPy array.

    Uses `np.fromfile` + `cv2.imdecode` as a fallback so Windows paths containing
    spaces or Unicode characters also load reliably.
    """
    if not os.path.exists(image_path):
        raise InvalidImageError(f"Image file not found: {image_path}")

    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        try:
            raw_bytes = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        except OSError as exc:
            raise InvalidImageError(f"Unable to read image file '{image_path}': {exc}") from exc

    if image is None or image.size == 0:
        raise InvalidImageError("The uploaded file could not be decoded as a valid image.")

    # Normalize channel count to 3-channel BGR before color conversion
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise InvalidImageError("Unsupported image channel format. Please upload an RGB/BGR image.")

    return image


def preprocess_image_array(image_bgr: np.ndarray) -> np.ndarray:
    """
    Preprocess a single BGR image array for the CNN model.

    Steps (identical in training and prediction):
    1. Convert color space from OpenCV's BGR to RGB.
    2. Resize to (32, 32) using area interpolation for clean downsampling.
    3. Normalize pixel intensities from [0, 255] to [0.0, 1.0] as float32.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise InvalidImageError("Empty image provided for preprocessing.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    image_normalized = image_resized.astype(np.float32) / 255.0
    return image_normalized


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess an image file into a 4D batch tensor of shape (1, 32, 32, 3).
    """
    image_bgr = read_image_bgr(image_path)
    processed = preprocess_image_array(image_bgr)
    return np.expand_dims(processed, axis=0)


class TrafficSignPredictor:
    """
    Wrapper around the trained Keras CNN model for traffic sign classification.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._model = None

    def is_model_available(self) -> bool:
        """Return True if the saved Keras model file exists on disk."""
        return os.path.isfile(self.model_path)

    def _load_model(self):
        """Lazy-load the TensorFlow/Keras model when first needed."""
        if self._model is not None:
            return self._model

        if not self.is_model_available():
            raise ModelNotTrainedError(
                f"Trained model not found at '{self.model_path}'. "
                "Please place the GTSRB dataset in the 'dataset/' folder and run "
                "'python train_model.py' before making predictions."
            )

        # Lazy import keeps metadata utilities lightweight and speeds up startup checks.
        import tensorflow as tf

        self._model = tf.keras.models.load_model(self.model_path)
        return self._model

    def reload_model(self) -> None:
        """Clear cached model so the latest model on disk is loaded on next call."""
        self._model = None
        self._load_model()

    def predict(self, image_path: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Run CNN inference on an image file and return top-k predictions with metadata.
        """
        model = self._load_model()
        input_batch = preprocess_image(image_path)

        # Run forward pass without verbose progress bar output
        probabilities = model.predict(input_batch, verbose=0)[0]

        if probabilities.shape[0] != NUM_CLASSES:
            raise ValueError(
                f"Model output dimension mismatch: expected {NUM_CLASSES} classes, "
                f"got {probabilities.shape[0]}."
            )

        sorted_indices = np.argsort(probabilities)[::-1][:top_k]
        top_predictions: List[Dict[str, Any]] = []

        for idx in sorted_indices:
            class_id = int(idx)
            confidence_pct = round(float(probabilities[class_id]) * 100.0, 2)
            sign_meta = get_sign_info(class_id)
            top_predictions.append(
                {
                    "class_id": class_id,
                    "name": sign_meta["name"],
                    "category": sign_meta["category"],
                    "description": sign_meta["description"],
                    "confidence": confidence_pct,
                }
            )

        best_prediction = top_predictions[0]
        return {
            "class_id": best_prediction["class_id"],
            "name": best_prediction["name"],
            "category": best_prediction["category"],
            "description": best_prediction["description"],
            "confidence": best_prediction["confidence"],
            "top_predictions": top_predictions,
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_traffic_sign_image>")
        sys.exit(1)

    predictor = TrafficSignPredictor()
    try:
        result = predictor.predict(sys.argv[1])
        print(f"Predicted Sign : {result['name']} (Class {result['class_id']})")
        print(f"Category       : {result['category']}")
        print(f"Confidence     : {result['confidence']:.2f}%")
        print(f"Explanation    : {result['description']}")
    except (ModelNotTrainedError, InvalidImageError) as err:
        print(f"Error: {err}")
        sys.exit(1)
