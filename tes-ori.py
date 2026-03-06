from ultralytics import YOLO
import cv2
import time

model = YOLO("C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/best.pt")

cap = cv2.VideoCapture("C:/Users/Bwso09/Documents/Counter Ayam/CPI BWS Project/kecil.mp4")

prev_time = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # resize supaya lebih cepat
    frame = cv2.resize(frame, (416, 416))

    # hitung FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # deteksi
    results = model(frame, imgsz=416, conf=0.5)

    annotated_frame = results[0].plot()

    # tampilkan FPS di frame
    cv2.putText(
        annotated_frame,
        f"FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()