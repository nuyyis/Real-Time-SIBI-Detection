import cv2
import pickle
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode
)

# =========================================================
# 1. LOAD MODEL + PREPROCESSOR
# =========================================================

model = load_model("gesture_mlp.h5")

with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# =========================================================
# 2. DAFTAR KELAS (MAPPING ANGKA KE TEKS)
# =========================================================
# Daftar ini disusun berdasarkan urutan alfabet/label yang kamu miliki
class_names = [
    "A", "B", "Bodoh", "C", "Cinta", "D", "Delapan", "Dua", "E", "Empat",
    "Enam", "F", "G", "H", "I", "Jahat", "K", "Kamu", "Kasih", "L",
    "Lima", "M", "Maaf", "Makan", "Masuk", "Minum", "N", "Nama", "O", "P",
    "Q", "R", "Rumah", "S", "Satu", "Saya", "Sembilan", "T", "Terima", "Tidur",
    "Tiga", "Tolong", "Tujuh", "U", "V", "W", "X", "Y", "Z"
]

# =========================================================
# 3. MEDIAPIPE HAND LANDMARKER
# =========================================================

base_options = mp_python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = HandLandmarkerOptions(
    base_options=base_options,
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3
)

detector = HandLandmarker.create_from_options(options)

# =========================================================
# 4. CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

print("Program Berjalan... Tekan 'q' untuk keluar.")

# =========================================================
# 5. LOOP REALTIME
# =========================================================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    gesture_text = "No Hand"

    if len(result.hand_landmarks) > 0:
        hand = result.hand_landmarks[0]
        
        # Ekstraksi Koordinat (x, y, z)
        landmarks = []
        for lm in hand:
            landmarks.extend([lm.x, lm.y, lm.z])

        # Ubah ke array dan lakukan scaling (Pre-processing)
        landmarks = np.array(landmarks).reshape(1, -1)
        landmarks = scaler.transform(landmarks)

        # Prediksi menggunakan Model
        pred = model.predict(landmarks, verbose=0)
        idx = np.argmax(pred)
        conf = np.max(pred)

        # AMBIL NAMA KELAS DARI LIST class_names
        # Jika index valid, tampilkan teksnya. Jika tidak, tampilkan ID aslinya.
        if idx < len(class_names):
            label = class_names[idx]
        else:
            label = f"ID:{idx}" # Fallback jika index di luar list

        gesture_text = f"{label} ({conf:.2f})"

        # Gambar Landmark di tangan agar terlihat proses trackingnya
        for lm in hand:
            x_px = int(lm.x * w)
            y_px = int(lm.y * h)
            cv2.circle(frame, (x_px, y_px), 4, (0, 255, 0), -1)

    # Tampilkan Hasil Prediksi di Layar
    # Background kotak untuk teks agar lebih jelas dibaca
    cv2.rectangle(frame, (10, 10), (350, 65), (0, 0, 0), -1)
    cv2.putText(
        frame,
        gesture_text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Recognition", frame)

    # Keluar jika menekan tombol 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan resources
cap.release()
cv2.destroyAllWindows()