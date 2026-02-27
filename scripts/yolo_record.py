import cv2
import time
from datetime import datetime
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cam = cv2.VideoCapture(0)

w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))

while cv2.waitKey(1) != ord('q'):
    t0 = time.time()
    ok, frame = cam.read()
    if ok:
        results = model(frame, verbose=False)
        annotated = results[0].plot()
        fps = 1 / (time.time() - t0)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, stamp, (10, h - 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("YOLO", annotated)
        writer.write(annotated)

writer.release()
cam.release()
