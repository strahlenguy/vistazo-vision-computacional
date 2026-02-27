import cv2

cam = cv2.VideoCapture(0)
while cv2.waitKey(1) != ord('q'):
    ok, frame = cam.read()
    if ok: cv2.imshow("Cam", frame)
cam.release()
