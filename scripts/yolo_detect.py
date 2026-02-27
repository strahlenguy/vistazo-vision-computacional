import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cam = cv2.VideoCapture(0)

while cv2.waitKey(1) != ord('q'):
    ok, frame = cam.read()
    if ok:
        results = model(frame, verbose=False)
        cv2.imshow("YOLO", results[0].plot())

cam.release()
