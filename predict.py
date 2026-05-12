"""
============================================================
  Hand Gesture Recognition System — predict.py
  Author  : Your Name
  Purpose : Real-time gesture detection via webcam
============================================================

HOW REAL-TIME PREDICTION WORKS:
---------------------------------
  1. OpenCV captures a live video frame from the webcam.
  2. We crop and preprocess a Region of Interest (ROI) —
     the green box drawn on screen — exactly the same way
     we processed training images.
  3. The preprocessed frame is fed into the trained CNN.
  4. The CNN outputs a probability score for each gesture class.
  5. We display the class with the highest probability on screen.

Controls:
  Press  Q  →  quit
  Press  S  →  toggle gesture detection ON / OFF
  Press  R  →  reset confidence threshold view
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
import time

# ────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  (must match what you used in train.py)
# ────────────────────────────────────────────────────────────────────────────
MODEL_PATH      = os.path.join("model", "gesture_model.keras")
LABELS_PATH     = os.path.join("model", "gesture_labels.npy")
IMG_SIZE        = 64          # same as in train.py
CONFIDENCE_THR  = 0.70        # show prediction only if confidence ≥ 70 %

# ROI (Region of Interest) box — where the user places their hand
ROI_TOP, ROI_BOTTOM = 100, 400
ROI_LEFT, ROI_RIGHT = 350, 650

# Display colours (BGR format for OpenCV)
COL_GREEN  = (0, 255, 0)
COL_RED    = (0, 0, 255)
COL_WHITE  = (255, 255, 255)
COL_YELLOW = (0, 255, 255)
COL_CYAN   = (255, 255, 0)
COL_DARK   = (30, 30, 30)


# ────────────────────────────────────────────────────────────────────────────
#  FRIENDLY GESTURE DISPLAY NAMES  (remove dataset prefix numbers)
# ────────────────────────────────────────────────────────────────────────────
FRIENDLY_NAMES = {
    "01_palm":       "✋ Palm",
    "02_l":          "☝ L-Shape",
    "03_fist":       "✊ Fist",
    "04_fist_moved": "✊ Fist (moved)",
    "05_thumb":      "👍 Thumbs Up",
    "06_index":      "☝ Index Finger",
    "07_ok":         "👌 OK",
    "08_palm_moved": "✋ Palm (moved)",
    "09_c":          "🤏 C-Shape",
    "10_down":       "👇 Down",
}


# ────────────────────────────────────────────────────────────────────────────
#  LOAD MODEL & LABELS
# ────────────────────────────────────────────────────────────────────────────
def load_assets():
    """Load the saved Keras model and gesture label list."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Model not found: '{MODEL_PATH}'")
        print("Please run  'python train.py'  first to train the model.")
        sys.exit(1)

    if not os.path.exists(LABELS_PATH):
        print(f"\n[ERROR] Labels not found: '{LABELS_PATH}'")
        print("Please run  'python train.py'  first.")
        sys.exit(1)

    print("Loading model …", end=" ", flush=True)
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✓")

    class_names = list(np.load(LABELS_PATH, allow_pickle=True))
    print(f"Gesture classes : {class_names}")
    return model, class_names


# ────────────────────────────────────────────────────────────────────────────
#  PREPROCESS A SINGLE FRAME (same pipeline as training)
# ────────────────────────────────────────────────────────────────────────────
def preprocess(frame_roi):
    """
    Convert a BGR OpenCV frame region to a model-ready tensor.
    Steps:
      1. Convert BGR → Grayscale
      2. Apply Gaussian blur  (reduces camera noise)
      3. Resize to IMG_SIZE × IMG_SIZE
      4. Normalise pixels to [0, 1]
      5. Reshape to (1, IMG_SIZE, IMG_SIZE, 1)
    """
    gray    = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    resized = cv2.resize(blurred, (IMG_SIZE, IMG_SIZE))
    normed  = resized.astype("float32") / 255.0
    tensor  = normed.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    return tensor, resized  # return resized for preview window


# ────────────────────────────────────────────────────────────────────────────
#  DRAW OVERLAY ON FRAME
# ────────────────────────────────────────────────────────────────────────────
def draw_overlay(frame, gesture_name, confidence, active, fps):
    """Draw ROI box, gesture label, confidence bar, and FPS on the frame."""
    h, w = frame.shape[:2]

    # ── ROI rectangle ────────────────────────────────────────────────────
    box_color = COL_GREEN if active else COL_RED
    cv2.rectangle(frame,
                  (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM),
                  box_color, 3)

    label = "DETECTING" if active else "PAUSED (press S)"
    cv2.putText(frame, label,
                (ROI_LEFT, ROI_TOP - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

    # ── Gesture name ─────────────────────────────────────────────────────
    if active and gesture_name:
        cv2.rectangle(frame, (0, h - 100), (w, h), COL_DARK, -1)

        cv2.putText(frame, f"Gesture : {gesture_name}",
                    (20, h - 60),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, COL_YELLOW, 2)

        # Confidence bar
        bar_w = int((w - 40) * confidence)
        cv2.rectangle(frame, (20, h - 35), (w - 20, h - 15), (80, 80, 80), -1)
        cv2.rectangle(frame, (20, h - 35), (20 + bar_w, h - 15), COL_GREEN, -1)
        cv2.putText(frame, f"{confidence*100:.1f}%",
                    (w - 80, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL_WHITE, 1)

    elif active:
        cv2.rectangle(frame, (0, h - 60), (w, h), COL_DARK, -1)
        cv2.putText(frame, "Place hand in green box …",
                    (20, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, COL_WHITE, 2)

    # ── FPS counter ───────────────────────────────────────────────────────
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL_CYAN, 2)

    # ── Controls hint ─────────────────────────────────────────────────────
    cv2.putText(frame, "Q: Quit  |  S: Start/Stop",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_WHITE, 1)


# ────────────────────────────────────────────────────────────────────────────
#  MAIN PREDICTION LOOP
# ────────────────────────────────────────────────────────────────────────────
def run_prediction(model, class_names):
    """Open webcam and run real-time gesture recognition."""
    print("\nOpening webcam …", end=" ", flush=True)
    cap = cv2.VideoCapture(0)          # 0 = default webcam

    if not cap.isOpened():
        print("\n[ERROR] Cannot open webcam.")
        print("Troubleshooting:")
        print("  • Make sure a webcam is connected.")
        print("  • Try changing VideoCapture(0) to VideoCapture(1).")
        sys.exit(1)

    # Set webcam resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  720)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✓")
    print("\n[INFO] Real-time gesture detection started.")
    print("       Place your hand inside the GREEN box.")
    print("       Press  Q  to quit,  S  to pause/resume.\n")

    active         = True
    prev_time      = time.time()
    gesture_name   = ""
    confidence     = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame not read from webcam. Retrying …")
            continue

        # Mirror the frame for natural 'selfie' feel
        frame = cv2.flip(frame, 1)

        # ── FPS calculation ───────────────────────────────────────────────
        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        # ── Extract ROI & predict ─────────────────────────────────────────
        if active:
            roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]

            if roi.size > 0:
                tensor, preview = preprocess(roi)
                probs           = model.predict(tensor, verbose=0)[0]
                best_idx        = int(np.argmax(probs))
                confidence      = float(probs[best_idx])

                if confidence >= CONFIDENCE_THR:
                    raw_name     = class_names[best_idx]
                    gesture_name = FRIENDLY_NAMES.get(raw_name, raw_name)
                else:
                    gesture_name = ""   # below threshold → don't show

                # ── Mini preview window (grayscale ROI) ───────────────────
                preview_bgr = cv2.cvtColor(
                    cv2.resize(preview, (150, 150)), cv2.COLOR_GRAY2BGR
                )
                frame[ROI_TOP:ROI_TOP+150, 0:150] = preview_bgr
                cv2.putText(frame, "Preview",
                            (5, ROI_TOP + 165),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_WHITE, 1)

        # ── Draw all overlays ─────────────────────────────────────────────
        draw_overlay(frame, gesture_name, confidence, active, fps)

        cv2.imshow("Hand Gesture Recognition  [Q=Quit | S=Pause]", frame)

        # ── Key handling ──────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\n[INFO] Quit key pressed. Closing …")
            break
        elif key == ord("s"):
            active       = not active
            gesture_name = ""
            status       = "RESUMED" if active else "PAUSED"
            print(f"[INFO] Detection {status}.")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam released. Goodbye! 👋")


# ────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("   HAND GESTURE RECOGNITION — REAL-TIME PREDICTION")
    print("="*60)
    model, class_names = load_assets()
    run_prediction(model, class_names)


if __name__ == "__main__":
    main()
