from ultralytics import YOLO
import cv2
import time

model = YOLO("C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/best_openvino_model")

cap = cv2.VideoCapture("C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/kecil.mp4")

w = 900
h = 900

line_x = int(w * 0.4)

counted_ids = set()
total_count = 0

frame_count = 0

prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % 2 != 0:
        continue

    frame = cv2.resize(frame, (1000, 1000))

    # hitung FPS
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

    # garis counter
    cv2.line(annotated, (line_x, 0), (line_x, h), (0,255,255), 2)

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, ids):

            cx = int((box[0] + box[2]) / 2)

            if cx > line_x:

                if track_id not in counted_ids:

                    counted_ids.add(track_id)

                    total_count += 1

    # =========================
    # TEXT OVERLAY
    # =========================

    # Judul sistem
    cv2.putText(annotated,
                "CPI BWS CHICKEN COUNTER",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,255),
                3)

    # Total counter
    cv2.putText(annotated,
                f"Total: {total_count}",
                (20,140),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0,255,0),
                3)

    # FPS
    cv2.putText(annotated,
                f"FPS: {int(fps)}",
                (20,190),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,0),
                2)

    cv2.imshow("CPI BWS Chicken Counter", annotated)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()