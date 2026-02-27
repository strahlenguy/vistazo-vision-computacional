import cv2
import numpy as np
from ultralytics import FastSAM

model = FastSAM("FastSAM-s.pt")  # descarga automática
cam = cv2.VideoCapture(0)

# Colores aleatorios para las máscaras
np.random.seed(42)
palette = np.random.randint(0, 255, (100, 3), dtype=np.uint8)

while cv2.waitKey(1) != ord('q'):
    ok, frame = cam.read()
    if not ok:
        continue

    results = model(frame, verbose=False, conf=0.5)

    # Crear overlay con máscaras coloreadas
    overlay = frame.copy()

    if results[0].masks is not None:
        for i, mask in enumerate(results[0].masks.data):
            mask_np = mask.cpu().numpy().astype(bool)
            # Redimensionar máscara al tamaño del frame
            mask_resized = cv2.resize(mask_np.astype(np.uint8),
                                       (frame.shape[1], frame.shape[0])).astype(bool)
            color = palette[i % 100].tolist()
            overlay[mask_resized] = (
                overlay[mask_resized] * 0.5 + np.array(color) * 0.5
            ).astype(np.uint8)

        n = len(results[0].masks.data)
        cv2.putText(overlay, f"Segmentos: {n}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("FastSAM", overlay)

cam.release()
