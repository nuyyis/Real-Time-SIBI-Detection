import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

# 1. Konfigurasi Halaman
st.set_page_config(page_title="BISINDO Real-time Recognition", layout="wide")
st.title("🤟 Deteksi Bahasa Isyarat BISINDO (Real-time)")
st.write("Arahkan kamera ke tangan Anda untuk mendeteksi alfabet BISINDO.")

# 2. Parameter Model (Sesuai dengan Notebook Anda)
# Pastikan nama file sesuai dengan hasil save_model di notebook Anda
MODEL_PATH = 'E:\lalakk\smt5\skripsi\handgesture\gesture_mlp.h5' 
IMG_SIZE = (224, 224) # Sesuaikan jika Anda menggunakan ukuran lain (misal 150x150)
CLASS_NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

@st.cache_resource
def load_my_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

model = load_my_model()

# 3. Fungsi Preprocessing
def preprocess_image(frame):
    # Ubah warna BGR (OpenCV) ke RGB
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize sesuai input model
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    # Normalisasi (jika saat training menggunakan 1./255)
    img_array = img_resized.astype('float32') / 255.0
    # Tambah dimensi batch (1, 224, 224, 3)
    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch

# 4. Antarmuka Kamera
col1, col2 = st.columns([2, 1])

with col1:
    # Menggunakan opencv untuk menangkap kamera lokal
    run = st.checkbox('Mulai Kamera', value=True)
    FRAME_WINDOW = st.image([]) # Placeholder untuk frame video

    # Inisialisasi Kamera (0 adalah default webcam)
    camera = cv2.VideoCapture(0)

with col2:
    st.subheader("Hasil Prediksi")
    prediction_text = st.empty()
    confidence_text = st.empty()
    st.info("Tips: Pastikan pencahayaan cukup dan tangan terlihat jelas.")

# 5. Loop Inference
while run:
    ret, frame = camera.read()
    if not ret:
        st.error("Gagal mengakses kamera.")
        break

    # Balik frame agar seperti cermin
    frame = cv2.flip(frame, 1)
    
    if model is not None:
        # Preprocessing & Prediksi
        input_data = preprocess_image(frame)
        predictions = model.predict(input_data, verbose=0)
        
        # Ambil indeks dengan probabilitas tertinggi
        index = np.argmax(predictions[0])
        confidence = predictions[0][index]
        label = CLASS_NAMES[index]

        # Update Tampilan Streamlit
        prediction_text.markdown(f"## Huruf: **{label}**")
        confidence_text.progress(float(confidence))
        confidence_text.write(f"Confidence: {confidence:.2%}")

        # Tambahkan teks pada frame video
        cv2.putText(frame, f"{label} ({confidence:.2%})", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Tampilkan frame di Streamlit
    FRAME_WINDOW.image(frame, channels="BGR")

else:
    camera.release()
    st.write("Kamera dimatikan.")