import cv2

img = cv2.imread("ejimg.jpeg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imwrite("foto_gray.jpg", gray)
