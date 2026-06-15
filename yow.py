import cv2
from ultralytics import YOLO

# 1. Load model
model = YOLO('best.pt')

# 2. Inisialisasi Kamera
cap = cv2.VideoCapture(0)

print("Tekan 'q' untuk keluar...")

while cap.isOpened():
    success, frame = cap.read()

    if success:
        # Jalankan inferensi YOLO pada frame
        results = model(frame, stream=True)

        for r in results:
            annotated_frame = r.plot()
            cv2.imshow("YOLO Real-Time Detection", annotated_frame)

        # Berhenti jika tombol 'q' ditekan
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()