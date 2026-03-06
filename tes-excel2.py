from ultralytics import YOLO
import cv2
import time
import pandas as pd
from datetime import datetime
import os

# ==========================
# Konfigurasi
# ==========================
MODEL_PATH = "C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/best_openvino_model"
VIDEO_PATH = "C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/kecil.mp4"
EXCEL_FILE = "C:/Users/Bwso09/Documents/Counter Ayam/chicken_count.xlsx"

# ==========================
# Load Model
# ==========================
model = YOLO(MODEL_PATH)

# ==========================
# Load Video
# ==========================
cap = cv2.VideoCapture(VIDEO_PATH)
w = 1000
h = 1000
line_x = int(w * 0.4)

counted_ids = set()
total_count = 0
frame_count = 0
prev_time = 0

# ==========================
# Pastikan file Excel ada
# ==========================
if not os.path.exists(EXCEL_FILE):
    df_init = pd.DataFrame(columns=["Hari", "Tanggal", "Jam", "Pemotongan", "Jumlah_Ayam"])
    df_init.to_excel(EXCEL_FILE, index=False)

pemotongan_ke = 1  # Bisa diganti sesuai pemotongan

# ==========================
# Loop Video
# ==========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 2 != 0:
        continue

    frame = cv2.resize(frame, (w, h))

    # Hitung FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    results = model.track(
        frame,
        persist=True,
        imgsz=320,
        tracker="bytetrack.yaml"
    )

    annotated = results[0].plot()
    cv2.line(annotated, (line_x, 0), (line_x, h), (0, 255, 255), 2)

    # Hitung ayam
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        for box, track_id in zip(boxes, ids):
            cx = int((box[0] + box[2]) / 2)
            if cx > line_x:
                if track_id not in counted_ids:
                    counted_ids.add(track_id)
                    total_count += 1

    # Overlay teks
    cv2.putText(annotated, "CPI BWS CHICKEN COUNTER", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
    cv2.putText(annotated, f"Total: {total_count}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.putText(annotated, f"FPS: {int(fps)}", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("CPI BWS Chicken Counter", annotated)

    key = cv2.waitKey(1) & 0xFF

    # Tombol 'S' untuk simpan jumlah akhir ayam
    if key == ord("s") or key == ord("S"):
        now = datetime.now()
        df = pd.read_excel(EXCEL_FILE)
        new_data = {
            "Hari": now.strftime("%A"),
            "Tanggal": now.strftime("%Y-%m-%d"),
            "Jam": now.strftime("%H:%M:%S"),
            "Pemotongan": pemotongan_ke,
            "Jumlah_Ayam": total_count
        }
        df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
        df.to_excel(EXCEL_FILE, index=False)
        print(f"[INFO] Jumlah ayam ({total_count}) tersimpan di Excel.")
        pemotongan_ke += 1
        counted_ids.clear()
        total_count = 0  # Reset counter jika mau mulai pemotongan baru

    # Tombol 'Q' untuk keluar
    if key == ord("q") or key == ord("Q"):
        break

cap.release()
cv2.destroyAllWindows()