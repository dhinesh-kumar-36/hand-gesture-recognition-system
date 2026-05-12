"""
============================================================
  Hand Gesture Recognition System — train.py
  Author  : Your Name
  Dataset : LeapGestRecog (Kaggle)
  Model   : Convolutional Neural Network (CNN) with Keras
============================================================

HOW CNN WORKS (Beginner Explanation):
--------------------------------------
A CNN (Convolutional Neural Network) is a type of deep learning model
that is especially good at recognising patterns in images.

It works in three main stages:
  1. CONVOLUTION  – Scans the image with small filters to detect edges,
                    curves, textures, and shapes.
  2. POOLING      – Shrinks the image while keeping the most important
                    features (reduces computation).
  3. FULLY CONNECTED – Flattens everything and makes the final prediction
                    (e.g. "This is a thumbs-up gesture").

WHY IMAGE PREPROCESSING?
-------------------------
Raw webcam frames contain noise, varying brightness, and different sizes.
Preprocessing (resize → grayscale → normalise) makes all images look
uniform so the model can learn efficiently.

WHY OPENCV?
-----------
OpenCV is a powerful computer-vision library that lets us:
  • Capture frames from the webcam in real time
  • Resize, convert colour, and apply filters to images
  • Draw text / bounding boxes on the video feed
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

# ── Keras / TensorFlow ──────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

# ── scikit-learn ─────────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ── OpenCV / Pillow ──────────────────────────────────────────────────────────
import cv2
from PIL import Image

# ────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  (change these to match your setup)
# ────────────────────────────────────────────────────────────────────────────
DATASET_PATH  = "dataset/leapGestRecog"   # path to unzipped Kaggle dataset
MODEL_DIR     = "model"
MODEL_PATH    = os.path.join(MODEL_DIR, "gesture_model.keras")
LABELS_PATH   = os.path.join(MODEL_DIR, "gesture_labels.npy")
PLOTS_DIR     = "plots"

IMG_SIZE      = 64          # resize every image to 64×64 pixels
BATCH_SIZE    = 32
EPOCHS        = 30
LEARNING_RATE = 0.001

# Gesture class names that exist in the LeapGestRecog dataset
# (folder names inside each subject folder)
GESTURE_CLASSES = [
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down",
]

# ────────────────────────────────────────────────────────────────────────────
#  HELPER : pretty section header
# ────────────────────────────────────────────────────────────────────────────
def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ────────────────────────────────────────────────────────────────────────────
#  STEP 1 — LOAD DATASET
# ────────────────────────────────────────────────────────────────────────────
def load_dataset(dataset_path: str):
    """
    Walk through the LeapGestRecog folder structure:
      leapGestRecog/
        00/                  ← subject folder (10 subjects: 00–09)
          01_palm/
            frame_00_01_0001.png
            ...
          02_l/
          ...
        01/
        ...

    Returns:
        images (np.ndarray): shape (N, IMG_SIZE, IMG_SIZE, 1)  ← grayscale
        labels (np.ndarray): integer class indices
        class_names (list):  list of gesture name strings
    """
    section("STEP 1 — Loading Dataset")

    if not os.path.exists(dataset_path):
        print(f"\n[ERROR] Dataset folder not found: '{dataset_path}'")
        print("\nPlease follow these steps:")
        print("  1. Go to https://www.kaggle.com/gti-upm/leapgestrecog")
        print("  2. Click 'Download' to get leapGestRecog.zip")
        print("  3. Unzip it so that the structure looks like:")
        print("       dataset/leapGestRecog/00/01_palm/*.png")
        sys.exit(1)

    images, labels = [], []
    class_names    = []

    # Discover gesture classes from the first subject folder
    subject_dirs = sorted([
        d for d in Path(dataset_path).iterdir() if d.is_dir()
    ])

    if not subject_dirs:
        print(f"[ERROR] No subject sub-folders found inside '{dataset_path}'.")
        sys.exit(1)

    # Build class list from first subject's sub-folders
    gesture_dirs = sorted([
        d.name for d in subject_dirs[0].iterdir() if d.is_dir()
    ])
    class_names  = gesture_dirs
    label_map    = {name: idx for idx, name in enumerate(class_names)}

    print(f"Found {len(class_names)} gesture classes: {class_names}")
    print(f"Found {len(subject_dirs)} subjects.")

    # ── Load images ──────────────────────────────────────────────────────────
    total_files = sum(
        len(list((subj / gesture).glob("*.png")))
        for subj in subject_dirs
        for gesture in class_names
        if (subj / gesture).exists()
    )
    print(f"Total image files to load: {total_files}")

    with tqdm(total=total_files, desc="Loading images", unit="img") as pbar:
        for subj_dir in subject_dirs:
            for gesture_name in class_names:
                gesture_dir = subj_dir / gesture_name
                if not gesture_dir.exists():
                    continue
                for img_path in gesture_dir.glob("*.png"):
                    # ── Preprocess each image ─────────────────────────────
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = img.astype("float32") / 255.0   # normalise to [0,1]
                    images.append(img)
                    labels.append(label_map[gesture_name])
                    pbar.update(1)

    images = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    labels = np.array(labels)

    print(f"\nDataset loaded  →  images: {images.shape}, labels: {labels.shape}")
    return images, labels, class_names


# ────────────────────────────────────────────────────────────────────────────
#  STEP 2 — BUILD CNN MODEL
# ────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> tf.keras.Model:
    """
    CNN Architecture:
      Block 1 : Conv2D(32)  → BN → ReLU → MaxPool → Dropout
      Block 2 : Conv2D(64)  → BN → ReLU → MaxPool → Dropout
      Block 3 : Conv2D(128) → BN → ReLU → MaxPool → Dropout
      Head    : Flatten → Dense(256) → Dropout → Dense(num_classes, softmax)
    """
    section("STEP 2 — Building CNN Model")

    model = Sequential([
        # ── Block 1 ────────────────────────────────────────────────────────
        Conv2D(32, (3, 3), activation="relu", padding="same",
               input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ── Block 2 ────────────────────────────────────────────────────────
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ── Block 3 ────────────────────────────────────────────────────────
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.40),

        # ── Classifier head ────────────────────────────────────────────────
        Flatten(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.50),
        Dense(num_classes, activation="softmax"),
    ], name="GestureRecognitionCNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    return model


# ────────────────────────────────────────────────────────────────────────────
#  STEP 3 — TRAIN MODEL
# ────────────────────────────────────────────────────────────────────────────
def train_model(model, X_train, y_train, X_val, y_val, num_classes):
    section("STEP 3 — Training the Model")

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat   = to_categorical(y_val,   num_classes)

    # ── Data Augmentation ─────────────────────────────────────────────────
    # Artificially increase dataset variety to prevent over-fitting
    datagen = ImageDataGenerator(
        rotation_range=15,        # rotate images up to ±15°
        width_shift_range=0.1,    # shift horizontally ±10%
        height_shift_range=0.1,   # shift vertically   ±10%
        zoom_range=0.1,           # zoom in/out        ±10%
        horizontal_flip=True,     # mirror left ↔ right
    )
    datagen.fit(X_train)

    # ── Callbacks ─────────────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)

    callbacks = [
        # Stop training if val_loss doesn't improve for 5 epochs
        EarlyStopping(monitor="val_loss", patience=5,
                      restore_best_weights=True, verbose=1),
        # Halve LR if val_loss plateaus for 3 epochs
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=3, min_lr=1e-6, verbose=1),
        # Save best model checkpoint
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
    ]

    # ── Fit ───────────────────────────────────────────────────────────────
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val_cat),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    return history


# ────────────────────────────────────────────────────────────────────────────
#  STEP 4 — EVALUATE & PLOT
# ────────────────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, class_names, history):
    section("STEP 4 — Evaluating the Model")

    os.makedirs(PLOTS_DIR, exist_ok=True)
    num_classes  = len(class_names)
    y_test_cat   = to_categorical(y_test, num_classes)

    # ── Overall accuracy ──────────────────────────────────────────────────
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\nTest Loss     : {loss:.4f}")
    print(f"Test Accuracy : {acc*100:.2f}%")

    # ── Predictions for confusion matrix ──────────────────────────────────
    y_pred_probs = model.predict(X_test)
    y_pred       = np.argmax(y_pred_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # ── Plot 1 : Accuracy & Loss curves ───────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=16, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Accuracy", color="#2196F3")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",   color="#FF9800")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", color="#4CAF50")
    axes[1].plot(history.history["val_loss"], label="Val Loss",   color="#F44336")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    acc_plot_path = os.path.join(PLOTS_DIR, "accuracy_loss.png")
    plt.savefig(acc_plot_path, dpi=150)
    plt.show()
    print(f"Saved accuracy/loss plot → {acc_plot_path}")

    # ── Plot 2 : Confusion Matrix ──────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    cm_plot_path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=150)
    plt.show()
    print(f"Saved confusion matrix    → {cm_plot_path}")

    return acc


# ────────────────────────────────────────────────────────────────────────────
#  MAIN
# ────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("   HAND GESTURE RECOGNITION — TRAINING PIPELINE")
    print("="*60)
    print(f"TensorFlow version : {tf.__version__}")
    print(f"Image size         : {IMG_SIZE}×{IMG_SIZE}")
    print(f"Batch size         : {BATCH_SIZE}")
    print(f"Max epochs         : {EPOCHS}")

    # GPU check
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"GPU detected       : {gpus[0].name}  ✓")
        tf.config.experimental.set_memory_growth(gpus[0], True)
    else:
        print("GPU detected       : None  (CPU training — will be slower)")

    # ── 1. Load data ─────────────────────────────────────────────────────
    images, labels, class_names = load_dataset(DATASET_PATH)
    num_classes = len(class_names)

    # ── 2. Split into train / validation / test ───────────────────────────
    section("Splitting Dataset")
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.20, stratify=labels, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print(f"Train : {X_train.shape[0]} samples")
    print(f"Val   : {X_val.shape[0]}   samples")
    print(f"Test  : {X_test.shape[0]}  samples")

    # ── 3. Build model ────────────────────────────────────────────────────
    model = build_model(num_classes)

    # ── 4. Train ──────────────────────────────────────────────────────────
    history = train_model(model, X_train, y_train, X_val, y_val, num_classes)

    # ── 5. Evaluate ───────────────────────────────────────────────────────
    evaluate_model(model, X_test, y_test, class_names, history)

    # ── 6. Save class labels ──────────────────────────────────────────────
    np.save(LABELS_PATH, np.array(class_names))
    print(f"\nGesture labels saved → {LABELS_PATH}")
    print(f"Model saved          → {MODEL_PATH}")

    section("TRAINING COMPLETE ✓")
    print("Run  'python predict.py'  to start real-time gesture detection.")


if __name__ == "__main__":
    main()
