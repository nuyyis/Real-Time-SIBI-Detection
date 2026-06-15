import cv2
import numpy as np
import tensorflow as tf
import string
import mediapipe as mp

# ======================
# CONFIG
# ======================
model_path = r"E:/lalakk/smt5/skripsi/handgesture/MobileNetV2_best.keras"
labels = list(string.ascii_uppercase)

# ======================
# LOAD MODEL
# ======================
model = tf.keras.models.load_model(model_path)
print("Model loaded!")

# ======================
# MEDIAPIPE
# ======================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            # ======================
            # BOUNDING BOX
            # ======================
            x_min = int(min([lm.x for lm in hand_landmarks.landmark]) * w)
            y_min = int(min([lm.y for lm in hand_landmarks.landmark]) * h)
            x_max = int(max([lm.x for lm in hand_landmarks.landmark]) * w)
            y_max = int(max([lm.y for lm in hand_landmarks.landmark]) * h)

            offset = 30
            x1 = max(0, x_min - offset)
            y1 = max(0, y_min - offset)
            x2 = min(w, x_max + offset)
            y2 = min(h, y_max + offset)

            crop = frame[y1:y2, x1:x2]

            if crop.size > 0:

                # ======================
                # PREPROCESS MOBILE NET
                # ======================
                img = cv2.resize(crop, (224, 224))
                img = img.astype(np.float32)

                # WAJIB: sama seperti training MobileNetV2
                img = tf.keras.applications.mobilenet_v2.preprocess_input(img)

                img = np.expand_dims(img, axis=0)

                # ======================
                # PREDICTION
                # ======================
                pred = model.predict(img, verbose=0)
                idx = np.argmax(pred)
                conf = np.max(pred)

                if conf > 0.7:
                    label = labels[idx]
                    text = f"{label} ({conf*100:.1f}%)"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, text, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0,255,0), 2)

    cv2.imshow("MediaPipe + MobileNet", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()