# AI-Based Traffic Sign Recognition System using Deep Learning

An end-to-end Deep Learning and Flask web application that classifies traffic signs from uploaded images using a Convolutional Neural Network (CNN) trained on the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset.

---

## 1. Project Overview

Autonomous vehicles and Advanced Driver Assistance Systems (ADAS) rely on accurate, real-time visual perception to interpret road rules. This project builds a complete, beginner-friendly yet production-structured system that accepts an uploaded traffic sign image (`JPG`, `JPEG`, or `PNG`), applies the exact same OpenCV preprocessing used during training, classifies it across **43 GTSRB traffic sign classes**, and presents:

- Predicted traffic sign name and Class ID
- Traffic sign category (`Speed Limit`, `Prohibitory`, `Priority`, `Warning`, `Mandatory`, `End of Restriction`)
- Prediction confidence percentage and Top-3 candidate predictions
- Plain-English explanation of what the traffic sign means for drivers
- Prediction history log and system analytics dashboard

---

## 2. Problem Statement

Traffic signs appear under varying lighting conditions, viewing angles, backgrounds, and resolutions. Traditional rule-based image matching struggles under these real-world variations. A Convolutional Neural Network (CNN) learns hierarchical visual features (colors, geometric borders, inner symbols, and digits) directly from labeled traffic sign images to deliver robust classification.

---

## 3. Objectives

- Build and train a multi-class CNN classifier using **TensorFlow / Keras** on the 43-class GTSRB dataset.
- Maintain strict **preprocessing parity** between training (`train_model.py`) and inference (`predict.py`) to avoid training-serving skew.
- Evaluate model performance using training/validation accuracy curves, test accuracy, a confusion matrix, and a per-class classification report.
- Serve the trained model through a clean **Flask** backend with validation, error handling, and JSON prediction history.
- Deliver a responsive **Bootstrap 5** frontend featuring drag-and-drop image upload, confidence visualization, prediction history, and a live analytics dashboard.

---

## 4. Technologies Used

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python (3.10 – 3.13 recommended for TensorFlow compatibility) |
| **Deep Learning** | TensorFlow / Keras (3-Block CNN with BatchNorm, MaxPooling, Dropout) |
| **Data & Vision** | NumPy, Pandas, OpenCV (`cv2`), Matplotlib, Scikit-learn |
| **Backend** | Flask, Werkzeug |
| **Frontend** | HTML5, CSS3, JavaScript (ES6+), Bootstrap 5, Bootstrap Icons |

---

## 5. Dataset Details & Download Instructions

### About GTSRB
- **Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)
- **Classes:** 43 distinct road sign classes (`0` through `42`)
- **Images:** Over 39,000 labeled training images + 12,600+ test images covering speed limits, prohibitory signs, mandatory signs, priority signs, and hazard warnings.

### How to Download & Place the Dataset

1. **Download the dataset** from Kaggle (recommended for easy folder layout):
   - URL: [GTSRB - German Traffic Sign Recognition Benchmark (Kaggle)](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
   - Official benchmark mirror: [INI RUB GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html)
2. **Extract the downloaded archive** into the `dataset/` folder so that one of the following structures exists:

   **Option A — Kaggle layout (Recommended):**
   ```text
   dataset/
   ├── Train/
   │   ├── 0/
   │   ├── 1/
   │   ...
   │   └── 42/
   ├── Test/
   └── Test.csv
   ```

   **Option B — Direct class folders:**
   ```text
   dataset/
   ├── 0/
   ├── 1/
   ...
   └── 42/
   ```

   **Option C — Official GTSRB `.ppm` layout:**
   ```text
   dataset/
   └── GTSRB/
       └── Final_Training/
           └── Images/
               ├── 00000/
               ...
               └── 00042/
   ```

> **Note:** If you run `python train_model.py` before placing the dataset in `dataset/`, the script will exit safely and print setup instructions instead of fabricating a model.

---

## 6. Installation Steps

> **Python Version Note:** TensorFlow requires **Python 3.10, 3.11, 3.12, or 3.13**. If your default `python` is Python 3.14 or 3.15, install Python 3.12 (e.g., via `pymanager` or python.org) and create your virtual environment with it.

1. **Open the project folder in VS Code** (or terminal):
   ```bash
   cd Traffic_sign
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     py -3.12 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3.12 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install required dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 7. Model Training Instructions

Once the GTSRB dataset is placed inside `dataset/`, run the training pipeline:

```bash
python train_model.py
```

Optional CLI arguments:
```bash
python train_model.py --epochs 30 --batch-size 64 --learning-rate 0.001
```

### What `train_model.py` Generates in `models/`
- `models/traffic_sign_model.keras` — Best CNN checkpoint saved by `ModelCheckpoint` (`val_accuracy`)
- `models/training_history.png` — Training vs. Validation Accuracy & Loss plots
- `models/confusion_matrix.png` — 43-class test confusion matrix heatmap
- `models/class_distribution.png` — Dataset sample count across all 43 classes
- `models/classification_report.txt` — Precision, recall, and F1-score per sign class
- `models/model_metrics.json` — Real accuracy, loss, epoch count, and timestamp displayed on the Dashboard

### CNN Preprocessing & Architecture Summary
- **Preprocessing (`predict.py` → `preprocess_image_array`):**
  1. Convert BGR (OpenCV) → RGB
  2. Resize to `32 × 32` pixels (`cv2.INTER_AREA`)
  3. Normalize pixel values to `[0.0, 1.0]` (`float32`)
- **Data Augmentation:** Small rotations (`±10°`), shifts (`10%`), zoom (`10%`), shear (`8%`). Horizontal flipping is **disabled** because flipping left/right directional signs would invert their meaning.
- **CNN Layers:** 3 Conv2D blocks (`32 → 64 → 128` filters) with `BatchNormalization`, `MaxPooling2D`, and `Dropout`, followed by `Dense(256)` and `Dense(43, activation='softmax')`.

---

## 8. How to Run the Application

1. Start the Flask web server:
   ```bash
   python app.py
   ```
2. Open your browser and navigate to:
   ```text
   http://127.0.0.1:5000
   ```
3. Use the navigation bar to switch between:
   - **Recognize Sign (`/`)**: Drag and drop or browse a `.jpg`, `.jpeg`, or `.png` traffic sign image to classify it.
   - **Dashboard (`/dashboard`)**: View total predictions, supported classes (`43`), model training metrics, evaluation charts, and recent predictions.
   - **History (`/history`)**: Search past predictions or clear history and uploaded images.

You can also test single-image inference directly from the command line:
```bash
python predict.py path/to/traffic_sign.png
```

---

## 9. Project Structure

```text
Traffic_sign/
│
├── app.py                      # Flask backend, REST endpoints, upload validation, history
├── train_model.py              # GTSRB loader, EDA, CNN training, evaluation & plots
├── predict.py                  # Shared preprocessing, 43-class metadata & Keras inference
├── requirements.txt            # Python package dependencies
├── README.md                   # Complete project documentation
├── .gitignore                  # Ignores venv, caches, uploads, and local dataset files
├── models/
│   └── traffic_sign_model.keras  # Saved trained CNN model (generated after training)
├── dataset/                    # Place GTSRB dataset folders here
├── static/
│   ├── css/
│   │   └── style.css           # Dark navy, white & blue responsive theme
│   ├── js/
│   │   └── main.js             # Drag-and-drop upload, fetch API, filtering & UI updates
│   └── uploads/                # Temporary uploaded images for prediction history
└── templates/
    ├── index.html              # Home / Image upload & prediction result view
    ├── dashboard.html          # KPI metrics, model info & recent predictions
    └── history.html            # Searchable prediction history table & clear action
```

---

## 10. Future Enhancements

- **Real-Time Webcam / Video Stream Detection:** Integrate OpenCV video capture + YOLO/SSD sign localization before CNN classification.
- **Grad-CAM Visual Explainability:** Overlay class activation heatmaps on uploaded signs to highlight which pixels influenced the CNN's decision.
- **Multi-Region Traffic Sign Support:** Fine-tune or expand classes to include US (MUTCD) and Indian road signs.
- **Docker & Cloud Deployment:** Package the Flask + TensorFlow inference server in a lightweight Docker container for cloud hosting.
