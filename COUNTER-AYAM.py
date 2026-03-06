from ultralytics import YOLO
import cv2
import time
from datetime import datetime
import requests
import threading

# ==========================
# KONFIGURASI
# ==========================
MODEL_PATH = "C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/best_openvino_model"
VIDEO_PATH = 0

URL = "https://script.google.com/macros/s/AKfycbwQwwTOS2NknJoG2jAB2JpXiy4AsjgCg6XBe9NkPHnkky0_XfvmPyoaFxaDEXKLqKE9-Q/exec"

AUTO_SAVE_DELAY = 3

# ==========================
# FUNGSI KIRIM DATA
# ==========================
def kirim_ke_sps(data):
    try:
        response = requests.post(URL, data=data, timeout=5)
        print("Status:", response.status_code)
        print("Response:", response.text)
    except Exception as e:
        print("Gagal kirim:", e)


# ==========================
# FUNGSI SIMPAN DATA
# ==========================
def simpan_data():
    global total_count, pemotongan_ke, counted_ids

    now = datetime.now()

    data = {
        "hari": now.strftime("%A"),
        "tanggal": now.strftime("%Y-%m-%d"),
        "jam": now.strftime("%H:%M:%S"),
        "pemotongan": f"Pemotongan ke-{pemotongan_ke}",
        "jumlahAyam": str(total_count)
    }

    print(f"[INFO] Mengirim Pemotongan ke-{pemotongan_ke} ({total_count} ayam)")

    threading.Thread(target=kirim_ke_sps, args=(data,), daemon=True).start()

    pemotongan_ke += 1
    counted_ids.clear()
    total_count = 0


# ==========================
# LOAD MODEL
# ==========================
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

w, h = 1000, 1000
line_x = int(w * 0.4)

counted_ids = set()
total_count = 0
frame_count = 0
prev_time = time.time()

pemotongan_ke = 1
last_detection_time = time.time()

test_mode = False

# ==========================
# LOOP VIDEO
# ==========================
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 2 != 0:
        continue

    frame = cv2.resize(frame, (w, h))

    # ==========================
    # FPS
    # ==========================
    current_time = time.time()
    delta = current_time - prev_time
    fps = 1 / delta if delta > 0 else 0
    prev_time = current_time

    # ==========================
    # YOLO DETECTION
    # ==========================
    results = model.track(
        frame,
        persist=True,
        imgsz=320,
        tracker="bytetrack.yaml"
    )

    annotated = results[0].plot()

    cv2.line(annotated, (line_x, 0), (line_x, h), (0, 255, 255), 2)

    ayam_terdeteksi = False

    # ==========================
    # HITUNG AYAM
    # ==========================
    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, ids):

            cx = int((box[0] + box[2]) / 2)

            # jika test mode → tidak menghitung ayam
            if not test_mode:

                ayam_terdeteksi = True
                last_detection_time = time.time()

                if cx > line_x:
                    if track_id not in counted_ids:
                        counted_ids.add(track_id)
                        total_count += 1

    # ==========================
    # AUTO SAVE 3 DETIK
    # ==========================
    if not ayam_terdeteksi:

        if time.time() - last_detection_time > AUTO_SAVE_DELAY:

            if total_count > 0:
                print("[AUTO SAVE] Tidak ada ayam 3 detik")
                simpan_data()

            last_detection_time = time.time()

    # ==========================
    # OVERLAY
    # ==========================
    cv2.putText(annotated, "CPI BWS CHICKEN COUNTER", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    cv2.putText(annotated, f"Total: {total_count}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.putText(annotated, f"Pemotongan ke: {pemotongan_ke}", (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)

    cv2.putText(annotated, f"FPS: {int(fps)}", (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    if test_mode:
        cv2.putText(annotated, "TEST MODE (COUNT STOP)", (20, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("CPI BWS Chicken Counter", annotated)

    key = cv2.waitKey(1) & 0xFF

    # ==========================
    # S → SAVE MANUAL
    # ==========================
    if key == ord("s") or key == ord("S"):
        simpan_data()
        last_detection_time = time.time()

    # ==========================
    # T → TEST MODE
    # ==========================
    if key == ord("t") or key == ord("T"):
        test_mode = not test_mode
        print("TEST MODE:", test_mode)

    # ==========================
    # Q → KELUAR
    # ==========================
    if key == ord("q") or key == ord("Q"):
        break


cap.release()
cv2.destroyAllWindows()