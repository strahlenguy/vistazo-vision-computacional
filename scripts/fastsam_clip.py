import cv2
import torch
import clip
import numpy as np
from ultralytics import FastSAM
from PIL import Image

# Modelos
sam = FastSAM("FastSAM-s.pt")
clip_model, preprocess = clip.load("ViT-B/32")

# Cosas que CLIP puede reconocer (agrega lo que quieras)
labels = [
    "a person", "a face", "a hand",
    "a laptop", "a phone", "a keyboard", "a monitor",
    "a chair", "a table", "a door", "a wall",
    "a cup", "a bottle", "a book", "a bag",
    "a plant", "a lamp", "a window",
    "a cat", "a dog",
    "food", "clothing",
]
short = [l.replace("a ", "").replace("an ", "") for l in labels]
text_tokens = clip.tokenize(labels).to("cpu")

np.random.seed(42)
palette = np.random.randint(80, 255, (100, 3), dtype=np.uint8)

def classify_crop(frame, mask_resized):
    # Extraer bounding box de la máscara
    ys, xs = np.where(mask_resized)
    if len(xs) == 0:
        return "?", 0.0
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "?", 0.0

    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    img_input = preprocess(pil).unsqueeze(0)
    with torch.no_grad():
        probs = clip_model(img_input, text_tokens)[0].softmax(dim=-1)[0]
    idx = probs.argmax().item()
    return short[idx], probs[idx].item()

cam = cv2.VideoCapture(0)

while cv2.waitKey(1) != ord('q'):
    ok, frame = cam.read()
    if not ok:
        continue

    results = sam(frame, verbose=False, conf=0.5)
    overlay = frame.copy()

    if results[0].masks is not None:
        for i, mask in enumerate(results[0].masks.data):
            mask_np = mask.cpu().numpy().astype(np.uint8)
            mask_resized = cv2.resize(mask_np,
                                       (frame.shape[1], frame.shape[0])).astype(bool)

            # Colorear segmento
            color = palette[i % 100].tolist()
            overlay[mask_resized] = (
                overlay[mask_resized] * 0.5 + np.array(color) * 0.5
            ).astype(np.uint8)

            # Clasificar con CLIP
            label, conf = classify_crop(frame, mask_resized)
            if conf < 0.15:  # ignorar segmentos con poca confianza
                continue

            # Poner etiqueta en el centro de la máscara
            ys, xs = np.where(mask_resized)
            cx, cy = int(xs.mean()), int(ys.mean())
            cv2.putText(overlay, f"{label} {conf:.0%}", (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.imshow("FastSAM + CLIP", overlay)

cam.release()
