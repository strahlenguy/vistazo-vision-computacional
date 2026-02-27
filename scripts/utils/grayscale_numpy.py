import cv2
import numpy as np

img = cv2.imread("ejimg.jpeg")
gray = np.dot(img[..., :3], [0.114, 0.587, 0.299]).astype(np.uint8)
cv2.imwrite("foto_gray2.jpg", gray)
