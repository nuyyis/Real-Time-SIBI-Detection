import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# 1. Load Model MobileNetV2
# Pastikan file model .h5 kamu ada di folder yang sama
try:
    model = tf.keras.models.load_model('MobileNetV2_best.keras')
    print("Model berhasil dimuat!")
except Exception as e:
    print(f"Gagal memuat model: {e}")
    exit()

# 2. Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# 3. Daftar Label (SESUAIKAN dengan urutan saat kamu training)
labels = ['Gesture_A', 'Gesture_B', 'Gesture_C'] 

# 4. Inisialisasi Kamera
cap = cv2.VideoCapture(0)

print("Menjalankan Kamera... Tekan 'q' untuk berhenti.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame agar seperti cermin
    frame = cv2.flip(frame, 1)
    img_h, img_w, _ = frame.shape
    
    # Konversi ke RGB untuk MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Cari Koordinat Bounding Box
            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]
            
            x_min, x_max = int(min(x_coords) * img_w), int(max(x_coords) * img_w)
            y_min, y_max = int(min(y_coords) * img_h), int(max(y_coords) * img_h)

            # Tambahkan Padding agar crop tidak terlalu mepet
            offset = 30
            x1, y1 = max(0, x_min - offset), max(0, y_min - offset)
            x2, y2 = min(img_w, x_max + offset), min(img_h, y_max + offset)

            # Gambar Landmark di tangan
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Potong area tangan (CROP)
            hand_img = frame[y1:y2, x1:x2]

            if hand_img.size != 0:
                # Preprocessing sesuai input MobileNetV2 (224x224)
                img_input = cv2.resize(hand_img, (224, 224))
                img_input = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
                img_input = img_input / 255.0  # Normalisasi
                img_input = np.expand_dims(img_input, axis=0) # Tambah dimensi batch

                # Prediksi Model
                prediction = model.predict(img_input, verbose=0)
                class_id = np.argmax(prediction)
                confidence = np.max(prediction)

                # Tampilkan Hasil di Frame Utama
                label_text = f"{labels[class_id]} ({confidence*100:.1f}%)"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label_text, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Tampilkan Output
    cv2.imshow("Inference Skripsi - MobileNetV2 + MediaPipe", frame)

    # Berhenti jika menekan tombol 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()