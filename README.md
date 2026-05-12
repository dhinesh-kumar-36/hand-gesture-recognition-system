# 🖐 Hand Gesture Recognition System using Deep Learning

> A real-time hand gesture detection system powered by a CNN trained on the
> LeapGestRecog dataset, with live webcam inference via OpenCV.

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [How It Works](#-how-it-works)
3. [Folder Structure](#-folder-structure)
4. [Hardware Requirements](#-hardware-requirements)
5. [Installation](#-installation)
6. [Dataset Setup](#-dataset-setup)
7. [Train the Model](#-train-the-model)
8. [Run Real-Time Prediction](#-run-real-time-prediction)
9. [Understanding the Code](#-understanding-the-code)
10. [Results & Evaluation](#-results--evaluation)
11. [Troubleshooting](#-troubleshooting)
12. [Interview Q&A](#-interview-qa)

---

## 🎯 Project Overview

This project builds a **real-time hand gesture recognition system** that:

- Trains a **Convolutional Neural Network (CNN)** on 20 000+ hand gesture images
- Processes live webcam frames using **OpenCV**
- Classifies **10 different gestures** (palm, fist, thumbs-up, OK, …)
- Displays the predicted gesture name and confidence score on screen
- Generates **accuracy/loss graphs** and a **confusion matrix**

| Gesture | Label |
|---------|-------|
| ✋ Palm | `01_palm` |
| ☝ L-Shape | `02_l` |
| ✊ Fist | `03_fist` |
| ✊ Fist (moved) | `04_fist_moved` |
| 👍 Thumbs Up | `05_thumb` |
| ☝ Index Finger | `06_index` |
| 👌 OK | `07_ok` |
| ✋ Palm (moved) | `08_palm_moved` |
| 🤏 C-Shape | `09_c` |
| 👇 Down | `10_down` |

---

## ⚙️ How It Works

```
Webcam Frame
     │
     ▼
┌─────────────────┐
│  OpenCV Capture │  ← Grabs a video frame every ~33ms
└────────┬────────┘
         │
         ▼
┌─────────────────────┐
│  Image Preprocessing│  ← Grayscale → Blur → Resize (64×64) → Normalise
└────────┬────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  CNN (Convolutional Neural Network) │
│  ┌──────────┐ ┌──────────┐         │
│  │ Conv2D×2 │→│ MaxPool  │→ …×3    │  ← Feature extraction
│  └──────────┘ └──────────┘         │
│  ┌───────────────────────────────┐  │
│  │  Flatten → Dense(256) → Out  │  │  ← Classification
│  └───────────────────────────────┘  │
└────────┬────────────────────────────┘
         │
         ▼
  Predicted Gesture + Confidence %
         │
         ▼
┌─────────────────┐
│ OpenCV Display  │  ← Shows label on webcam window
└─────────────────┘
```

---

## 📁 Folder Structure

```
hand_gesture_recognition/
│
├── train.py               ← Train the CNN model
├── predict.py             ← Real-time webcam detection
├── requirements.txt       ← Python dependencies
├── README.md              ← This file
│
├── dataset/
│   └── leapGestRecog/     ← Unzip Kaggle dataset here
│       ├── 00/
│       │   ├── 01_palm/   ← PNG images
│       │   ├── 02_l/
│       │   └── …
│       ├── 01/
│       └── …
│
├── model/                 ← Created automatically after training
│   ├── gesture_model.keras
│   └── gesture_labels.npy
│
└── plots/                 ← Created automatically after training
    ├── accuracy_loss.png
    └── confusion_matrix.png
```

---

## 💻 Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python    | 3.10    | 3.11        |
| RAM       | 8 GB    | 16 GB       |
| GPU       | —       | NVIDIA (CUDA) |
| Webcam    | ✅ Required | USB HD camera |
| Storage   | 2 GB free | 4 GB free |

---

## 🚀 Installation

### 1. Clone / download the project

```bash
# If using git
git clone https://github.com/your-username/hand-gesture-recognition.git
cd hand-gesture-recognition

# Or just unzip the downloaded folder and cd into it
```

### 2. Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users (NVIDIA):** Install CUDA-enabled TensorFlow for faster training:
> ```bash
> pip install tensorflow[and-cuda]
> ```

---

## 📦 Dataset Setup

1. Go to → **https://www.kaggle.com/gti-upm/leapgestrecog**
2. Click **Download** (you need a free Kaggle account).
3. Unzip the downloaded file.
4. Place the `leapGestRecog` folder inside the `dataset/` folder:

```
hand_gesture_recognition/
└── dataset/
    └── leapGestRecog/
        ├── 00/
        ├── 01/
        └── …
```

Verify by running:
```bash
ls dataset/leapGestRecog/
# Expected: 00  01  02  03  04  05  06  07  08  09
```

---

## 🏋️ Train the Model

```bash
python train.py
```

What happens:
1. Dataset is loaded and preprocessed (~20 000 images)
2. Data is split: 80% train / 10% validation / 10% test
3. CNN is built and trained (up to 30 epochs with early stopping)
4. Model is saved to `model/gesture_model.keras`
5. Labels are saved to `model/gesture_labels.npy`
6. Plots are saved to `plots/`

Expected training time:
- **CPU only**: ~45–90 minutes
- **GPU (NVIDIA)**: ~5–15 minutes

---

## 🎥 Run Real-Time Prediction

```bash
python predict.py
```

A webcam window opens:
- Place your hand inside the **green box**.
- The predicted gesture and confidence % appear at the bottom.
- A small grayscale preview of what the CNN "sees" is shown top-left.

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `S` | Pause / Resume detection |

---

## 🧠 Understanding the Code

### What is a CNN?

A **Convolutional Neural Network** is a deep learning architecture designed
for image data. It learns to detect visual patterns automatically:

```
Input Image (64×64)
  → Conv Layer detects edges & curves
  → MaxPooling shrinks feature map
  → More Conv Layers detect complex shapes (fingers, knuckles)
  → Flatten → Dense → Output probability for each gesture
```

### Why OpenCV?

OpenCV (`cv2`) provides:
- `VideoCapture(0)` — reads frames from webcam
- `resize`, `cvtColor`, `GaussianBlur` — fast image processing
- `rectangle`, `putText` — drawing on frames
- `imshow` — displaying the video window

### Why Image Preprocessing?

Without preprocessing, the model would struggle because:
- Webcam images vary in brightness and contrast
- Different sizes would break the CNN's fixed input layer
- Noise from low-light environments could confuse features

Preprocessing steps:
1. **Grayscale** — removes colour (gestures are shape-based, not colour-based)
2. **Gaussian Blur** — smooths camera noise
3. **Resize to 64×64** — uniform input for the CNN
4. **Normalise `/255`** — pixel values from [0, 255] → [0.0, 1.0] for stable training

### Data Augmentation

To make the model robust, we artificially vary training images:
- Random rotation ±15°
- Horizontal flip (left ↔ right hand)
- Slight zoom and shifts

---

## 📊 Results & Evaluation

After training you will see:

```
Test Accuracy : ~99%   (varies by epoch count and hardware)
```

Two plots are saved in the `plots/` folder:

### accuracy_loss.png
Shows how training and validation accuracy/loss changed each epoch.
- If the lines diverge → overfitting → add more Dropout.

### confusion_matrix.png
Shows which gestures were confused with each other.
- Dark diagonal = perfect predictions.
- Off-diagonal values = misclassifications.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `Dataset folder not found` | Make sure `dataset/leapGestRecog/` exists with sub-folders |
| `Model not found` | Run `python train.py` first |
| `Cannot open webcam` | Check webcam connection; try `VideoCapture(1)` |
| Slow training | Use GPU, or reduce `IMG_SIZE` to 32 |
| Low accuracy | Increase `EPOCHS`, reduce `Dropout`, check dataset path |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `OOM / Out of Memory` | Reduce `BATCH_SIZE` to 16 |

---

## 💼 Interview Q&A

**Q: What is a CNN and why did you use it?**
> A Convolutional Neural Network automatically extracts spatial features from images using learnable filters. For hand gestures (which are shape-based), CNNs outperform traditional ML because they detect edges, curves, and complex shapes hierarchically.

**Q: Why OpenCV for real-time detection?**
> OpenCV provides highly optimised C++ functions wrapped in Python for video capture and image processing, enabling real-time (30+ FPS) performance.

**Q: What is data augmentation and why is it important?**
> Data augmentation applies random transforms (rotation, flip, zoom) to training images, artificially increasing dataset diversity. This reduces overfitting and makes the model robust to real-world variation.

**Q: What does Dropout do?**
> During training, Dropout randomly disables a percentage of neurons, forcing the network to learn redundant representations. This prevents co-adaptation and reduces overfitting.

**Q: How does BatchNormalization help?**
> It normalises activations within each mini-batch, stabilising training, allowing higher learning rates, and acting as a mild regulariser.

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built as a portfolio project demonstrating Deep Learning, Computer Vision, and real-time inference.*
