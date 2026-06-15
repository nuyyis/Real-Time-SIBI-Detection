import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile

# ======================
# CONFIG & MODEL LOADING
# ======================
st.set_page_config(page_title="YOLO Detection", layout="wide")

@st.cache_resource # Gunakan cache agar model tidak reload setiap kali script berjalan
def load_model():
    # Ganti path ini sesuai dengan lokasi model Anda
    return YOLO("E:/lalakk/smt5/skripsi/handgesture/detect/train/weights/best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan path benar. Error: {e}")
    st.stop()

st.title("YOLO Inference Streamlit 🚀")

# ======================
# SIDEBAR OPTIONS
# ======================
option = st.sidebar.selectbox(
    "Pilih Input",
    ("Image", "Video", "Webcam")
)

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25)

# ======================
# IMAGE INFERENCE
# ======================
if option == "Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)

        # Inference
        results = model.predict(img_array, conf=conf_threshold)

        # Plot hasil
        result_img = results[0].plot()
        
        # Streamlit menampilkan RGB, OpenCV/YOLO biasanya BGR. 
        # Jika warna aneh, kita pastikan konversinya benar.
        st.image(result_img, caption="Hasil Deteksi", use_container_width=True)

# ======================
# VIDEO INFERENCE
# ======================
elif option == "Video":
    uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        # Gunakan tempfile agar lebih aman
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()
        
        stop_btn = st.button("Stop Video")

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break

            # Konversi BGR ke RGB untuk YOLO (opsional tapi disarankan)
            results = model.predict(frame, conf=conf_threshold)
            annotated_frame = results[0].plot()

            # Tampilkan ke streamlit (Pastikan BGR ke RGB jika warna biru/merah tertukar)
            stframe.image(annotated_frame, channels="BGR", use_container_width=True)
            
        cap.release()

# ======================
# WEBCAM INFERENCE
# ======================
elif option == "Webcam":
    st.info("Catatan: Webcam lokal mungkin tidak bekerja jika di-deploy ke Cloud (Streamlit Share).")
    run = st.checkbox("Start Webcam")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Gagal mengakses webcam.")
                break

            results = model.predict(frame, conf=conf_threshold)
            annotated_frame = results[0].plot()

            stframe.image(annotated_frame, channels="BGR", use_container_width=True)
            
            # Berikan sedikit jeda atau cara untuk menghentikan loop
            if not run:
                break
        
        cap.release()
    else:
        st.write("Klik checkbox untuk memulai.")