"""
Training and evaluation pipeline for the AI-Based Traffic Sign Recognition System.

This script:
1. Locates and validates the GTSRB dataset inside the `dataset/` directory.
2. Explores class distributions and plots a dataset summary chart.
3. Preprocesses all images using the exact same function used by `predict.py`.
4. Splits data into stratified Training, Validation, and Test sets.
5. Trains a Convolutional Neural Network (CNN) with data augmentation.
6. Evaluates the trained model with accuracy, confusion matrix, and
   classification report, and saves all artifacts to `models/`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

# Ensure Matplotlib writes its font cache to a writable directory on Windows.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "traffic_sign_mpl"))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plots save cleanly without a GUI display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from predict import (
    DEFAULT_MODEL_PATH,
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_CLASSES,
    TRAFFIC_SIGN_CLASSES,
    InvalidImageError,
    preprocess_image_array,
    read_image_bgr,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}


def print_dataset_instructions(dataset_dir: str) -> None:
    """Print clear, beginner-friendly instructions when GTSRB is not found locally."""
    print("\n" + "=" * 72)
    print("GTSRB DATASET NOT FOUND")
    print("=" * 72)
    print(f"Expected dataset files inside: {dataset_dir}\n")
    print("How to download and set up the German Traffic Sign Recognition Benchmark (GTSRB):")
    print("1. Download the GTSRB dataset from Kaggle:")
    print("   https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
    print("   (or official benchmark: https://benchmark.ini.rub.de/gtsrb_dataset.html)")
    print("2. Extract the archive into the 'dataset/' folder so one of these layouts exists:")
    print("   - Layout A (Kaggle): dataset/Train/0/*.png ... dataset/Train/42/*.png")
    print("     (Optional held-out test set: dataset/Test.csv + dataset/Test/*.png)")
    print("   - Layout B (Direct): dataset/0/*.png ... dataset/42/*.png")
    print("   - Layout C (Official): dataset/GTSRB/Final_Training/Images/00000/*.ppm")
    print("3. Re-run training:")
    print("   python train_model.py")
    print("=" * 72 + "\n")


def find_training_root(dataset_dir: str) -> Optional[str]:
    """
    Detect the directory containing class folders (0..42 or 00000..00042).
    """
    candidates = [
        os.path.join(dataset_dir, "Train"),
        os.path.join(dataset_dir, "train"),
        os.path.join(dataset_dir, "GTSRB", "Final_Training", "Images"),
        dataset_dir,
    ]
    for candidate in candidates:
        if not os.path.isdir(candidate):
            continue
        subdirs = [
            name for name in os.listdir(candidate)
            if os.path.isdir(os.path.join(candidate, name)) and name.isdigit()
        ]
        if len(subdirs) >= 2:
            return candidate
    return None


def load_images_from_class_folders(root_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and preprocess all images organized in integer-named class folders.
    Caches preprocessed arrays in `dataset/.gtsrb_cache.npz` when valid to speed up
    repeated training runs while automatically invalidating if file counts change.
    """
    class_folders = sorted(
        [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)) and d.isdigit()],
        key=lambda x: int(x),
    )

    total_candidate_files = sum(
        sum(
            1
            for filename in os.listdir(os.path.join(root_dir, folder_name))
            if os.path.splitext(filename)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        for folder_name in class_folders
        if 0 <= int(folder_name) < NUM_CLASSES
    )

    cache_path = os.path.join(DEFAULT_DATASET_DIR, ".gtsrb_cache.npz")
    if os.path.isfile(cache_path):
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if (
                    str(cached["root_dir"].item()) == os.path.abspath(root_dir)
                    and int(cached["total_files"].item()) == total_candidate_files
                ):
                    X_cached = cached["X"]
                    y_cached = cached["y"]
                    print(f"Loaded {len(X_cached)} preprocessed images from cache '{cache_path}'.")
                    return X_cached, y_cached
        except Exception:
            pass

    images: List[np.ndarray] = []
    labels: List[int] = []
    skipped = 0

    print(
        f"Loading images from '{root_dir}' "
        f"({len(class_folders)} class folders, {total_candidate_files} candidate files)..."
    )

    for idx, folder_name in enumerate(class_folders, start=1):
        class_id = int(folder_name)
        if not (0 <= class_id < NUM_CLASSES):
            print(f"Warning: Skipping unexpected folder '{folder_name}' (outside 0-{NUM_CLASSES - 1}).")
            continue

        folder_path = os.path.join(root_dir, folder_name)
        for filename in sorted(os.listdir(folder_path)):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                continue

            img_path = os.path.join(folder_path, filename)
            try:
                bgr = read_image_bgr(img_path)
                processed = preprocess_image_array(bgr)
                images.append(processed)
                labels.append(class_id)
            except InvalidImageError:
                skipped += 1

        if idx % 5 == 0 or idx == len(class_folders):
            print(f"  Processed {idx}/{len(class_folders)} class folders ({len(images)} images)...")

    if skipped > 0:
        print(f"Skipped {skipped} unreadable/corrupted image files.")

    if not images:
        return np.empty((0, IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)

    X_arr = np.asarray(images, dtype=np.float32)
    y_arr = np.asarray(labels, dtype=np.int32)

    try:
        np.savez(
            cache_path,
            root_dir=np.array(os.path.abspath(root_dir)),
            total_files=np.array(total_candidate_files),
            X=X_arr,
            y=y_arr,
        )
    except OSError:
        pass

    return X_arr, y_arr


def load_official_kaggle_test_set(dataset_dir: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load Kaggle's `Test.csv` + `Test/` folder if both exist inside `dataset/`.
    Returns None if not present.
    """
    test_csv_path = os.path.join(dataset_dir, "Test.csv")
    if not os.path.isfile(test_csv_path):
        return None

    df = pd.read_csv(test_csv_path)
    if "ClassId" not in df.columns or "Path" not in df.columns:
        return None

    images: List[np.ndarray] = []
    labels: List[int] = []
    for _, row in df.iterrows():
        rel_path = str(row["Path"]).replace("/", os.sep).replace("\\", os.sep)
        img_path = os.path.join(dataset_dir, rel_path)
        if not os.path.isfile(img_path):
            continue
        try:
            bgr = read_image_bgr(img_path)
            images.append(preprocess_image_array(bgr))
            labels.append(int(row["ClassId"]))
        except InvalidImageError:
            continue

    if not images:
        return None

    print(f"Loaded {len(images)} test images from '{test_csv_path}'.")
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def explore_and_plot_distribution(y_labels: np.ndarray, output_path: str) -> Dict[str, int]:
    """
    Summarize class counts and save a bar chart of the dataset class distribution.
    """
    unique_classes, counts = np.unique(y_labels, return_counts=True)
    distribution = {int(cls): int(cnt) for cls, cnt in zip(unique_classes, counts)}

    print("\n--- Dataset Exploration Summary ---")
    print(f"Total samples          : {len(y_labels)}")
    print(f"Classes represented    : {len(unique_classes)} / {NUM_CLASSES}")
    print(f"Min samples per class  : {int(counts.min())}")
    print(f"Max samples per class  : {int(counts.max())}")
    print(f"Mean samples per class : {counts.mean():.1f}")

    plt.figure(figsize=(14, 5))
    plt.bar(unique_classes, counts, color="#2563eb", edgecolor="#0a192f", linewidth=0.5)
    plt.title("GTSRB Dataset Class Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Traffic Sign Class ID (0 - 42)")
    plt.ylabel("Number of Images")
    plt.xticks(range(0, NUM_CLASSES, 2))
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved class distribution plot to: {output_path}")

    return distribution


def build_cnn_model(
    input_shape: Tuple[int, int, int] = (IMG_HEIGHT, IMG_WIDTH, 3),
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build a 3-block Convolutional Neural Network (CNN) for traffic sign classification.

    Architecture highlights:
    - Conv2D + BatchNormalization + ReLU extracts hierarchical visual edges, shapes, and colors.
    - MaxPooling2D reduces spatial dimensions and builds translation invariance.
    - Dropout regularizes feature maps and dense layers to reduce overfitting.
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),

            # Convolutional Block 1: low-level edge and color detection
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),

            # Convolutional Block 2: geometric shapes (circles, triangles, octagons)
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),

            # Convolutional Block 3: high-level symbol & digit patterns
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.30),

            # Fully connected classifier head
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.50),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="TrafficSignCNN",
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plots(history: callbacks.History, output_path: str) -> None:
    """Plot training vs. validation accuracy and loss curves."""
    hist = history.history
    epochs_range = range(1, len(hist["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Accuracy subplot
    axes[0].plot(epochs_range, hist["accuracy"], label="Training Accuracy", color="#2563eb", linewidth=2)
    axes[0].plot(epochs_range, hist["val_accuracy"], label="Validation Accuracy", color="#0f172a", linewidth=2, linestyle="--")
    axes[0].set_title("Training & Validation Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # Loss subplot
    axes[1].plot(epochs_range, hist["loss"], label="Training Loss", color="#2563eb", linewidth=2)
    axes[1].plot(epochs_range, hist["val_loss"], label="Validation Loss", color="#dc2626", linewidth=2, linestyle="--")
    axes[1].set_title("Training & Validation Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved training curves to: {output_path}")


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str,
) -> None:
    """Compute and plot the confusion matrix across traffic sign classes."""
    labels_present = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels_present)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels_present)),
        yticks=np.arange(len(labels_present)),
        xticklabels=labels_present,
        yticklabels=labels_present,
        title="Confusion Matrix - GTSRB Test Evaluation",
        ylabel="True Class ID",
        xlabel="Predicted Class ID",
    )
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    print(f"Saved confusion matrix to: {output_path}")


def train_and_evaluate(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    model_output_path: str = DEFAULT_MODEL_PATH,
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
) -> None:
    """
    Execute the complete end-to-end training, evaluation, and artifact export pipeline.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    training_root = find_training_root(dataset_dir)
    if training_root is None:
        print_dataset_instructions(dataset_dir)
        sys.exit(1)

    X_all, y_all = load_images_from_class_folders(training_root)
    if len(X_all) == 0:
        print("No valid images were found inside the detected dataset directory.")
        print_dataset_instructions(dataset_dir)
        sys.exit(1)

    # Explore and plot class distribution before splitting
    explore_and_plot_distribution(
        y_all, os.path.join(MODELS_DIR, "class_distribution.png")
    )

    # Use official Kaggle Test.csv if available; otherwise hold out 20% stratified test split.
    official_test = load_official_kaggle_test_set(dataset_dir)
    if official_test is not None:
        X_test, y_test = official_test
        X_train, X_val, y_train, y_val = train_test_split(
            X_all,
            y_all,
            test_size=0.15,
            random_state=42,
            stratify=y_all,
        )
    else:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X_all,
            y_all,
            test_size=0.20,
            random_state=42,
            stratify=y_all,
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=0.15,
            random_state=42,
            stratify=y_train_val,
        )

    print("\n--- Dataset Split Summary ---")
    print(f"Training samples   : {len(X_train)}")
    print(f"Validation samples : {len(X_val)}")
    print(f"Testing samples    : {len(X_test)}")
    print(f"Input tensor shape : {X_train.shape[1:]}")

    # Data augmentation helps generalize across camera angles, lighting, and framing.
    # Note: Horizontal flipping is intentionally disabled because flipping directional
    # signs (e.g., Turn Left vs. Turn Right) would corrupt the true label.
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        shear_range=0.08,
    )
    datagen.fit(X_train)

    # Build and summarize the CNN
    tf.keras.utils.set_random_seed(42)
    cnn_model = build_cnn_model(learning_rate=learning_rate)
    cnn_model.summary()

    # Configure training callbacks
    training_callbacks = [
        callbacks.ModelCheckpoint(
            filepath=model_output_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print(f"\nStarting CNN training for up to {epochs} epochs (batch_size={batch_size})...")
    history = cnn_model.fit(
        datagen.flow(X_train, y_train, batch_size=batch_size),
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=training_callbacks,
        verbose=1,
    )

    # Load best checkpoint saved during training for unbiased test evaluation
    best_model = tf.keras.models.load_model(model_output_path)
    test_loss, test_accuracy = best_model.evaluate(X_test, y_test, verbose=0)

    train_acc_final = float(history.history["accuracy"][-1])
    val_acc_best = float(max(history.history["val_accuracy"]))

    print("\n--- Model Evaluation Results ---")
    print(f"Final Training Accuracy : {train_acc_final * 100:.2f}%")
    print(f"Best Validation Accuracy: {val_acc_best * 100:.2f}%")
    print(f"Test Accuracy           : {test_accuracy * 100:.2f}%")
    print(f"Test Loss               : {test_loss:.4f}")

    # Generate predictions on the test set for confusion matrix & classification report
    y_pred_probs = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    present_labels = sorted(np.unique(np.concatenate([y_test, y_pred])).tolist())
    target_names = [TRAFFIC_SIGN_CLASSES[i]["name"] for i in present_labels]

    report_text = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    report_path = os.path.join(MODELS_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write(report_text)
    print(f"\nSaved classification report to: {report_path}")
    print("\nClassification Report Preview (first 20 lines):")
    print("\n".join(report_text.splitlines()[:20]))

    save_training_plots(history, os.path.join(MODELS_DIR, "training_history.png"))
    save_confusion_matrix_plot(y_test, y_pred, os.path.join(MODELS_DIR, "confusion_matrix.png"))

    # Persist real training metrics for the Flask dashboard
    metrics_payload = {
        "model_name": "TrafficSignCNN (3-Block TensorFlow/Keras CNN)",
        "model_file": os.path.basename(model_output_path),
        "input_shape": [IMG_HEIGHT, IMG_WIDTH, 3],
        "num_classes": NUM_CLASSES,
        "dataset_samples": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "epochs_completed": int(len(history.history["accuracy"])),
        "train_accuracy": round(train_acc_final * 100.0, 2),
        "val_accuracy": round(val_acc_best * 100.0, 2),
        "test_accuracy": round(float(test_accuracy) * 100.0, 2),
        "test_loss": round(float(test_loss), 4),
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2)

    print(f"Saved model metrics metadata to: {METRICS_PATH}")
    print(f"Saved trained Keras model to: {model_output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the GTSRB Traffic Sign CNN model."
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="Path to the GTSRB dataset directory (default: ./dataset)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Maximum number of training epochs (default: 25)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for training (default: 64)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Initial Adam learning rate (default: 0.001)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
