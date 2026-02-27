import cv2
import time
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cam = cv2.VideoCapture(0)

while cv2.waitKey(1) != ord('q'):
    t0 = time.time()
    ok, frame = cam.read()
    if ok:
        results = model(frame, verbose=False)
        annotated = results[0].plot()
        fps = 1 / (time.time() - t0)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("YOLO", annotated)

cam.release()
