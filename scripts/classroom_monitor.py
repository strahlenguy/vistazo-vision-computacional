import cv2
import torch
import clip
from ultralytics import YOLO
from PIL import Image

# Modelos
yolo = YOLO("yolo11n.pt")
clip_model, preprocess = clip.load("ViT-B/32")

# Estados de atención
states = [
    "a person paying attention in class",
    "a bored person in class",
    "a person sleeping in class",
    "a person using their phone in class",
    "a person talking to someone in class",
    "a confused person in class",
]

# Labels cortos y colores para el overlay
short = ["Atento", "Aburrido", "Dormido", "En el cel", "Platicando", "Confundido"]
colors = [
    (0, 255, 0),    # verde
    (0, 165, 255),  # naranja
    (0, 0, 255),    # rojo
    (255, 0, 255),  # magenta
    (255, 255, 0),  # cyan
    (0, 255, 255),  # amarillo
]

text_tokens = clip.tokenize(states).to("cpu")

def classify_person(frame, box):
    x1, y1, x2, y2 = map(int, box)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0, 0.0
    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    img_input = preprocess(pil).unsqueeze(0)
    with torch.no_grad():
        logits = clip_model(img_input, text_tokens)[0]
        probs = logits.softmax(dim=-1)[0]
    idx = probs.argmax().item()
    return idx, probs[idx].item()

# Contadores para resumen
from collections import Counter

cam = cv2.VideoCapture(0)

while cv2.waitKey(1) != ord('q'):
    ok, frame = cam.read()
    if not ok:
        continue

    results = yolo(frame, verbose=False)
    counts = Counter()

    for box, cls in zip(results[0].boxes.xyxy, results[0].boxes.cls):
        if int(cls) != 0:  # solo personas (clase 0 en COCO)
            continue

        idx, conf = classify_person(frame, box)
        counts[short[idx]] += 1
        x1, y1, x2, y2 = map(int, box)
        label = f"{short[idx]} {conf:.0%}"
        color = colors[idx]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Resumen en esquina superior
    y_off = 25
    cv2.putText(frame, "=== Resumen ===", (10, y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for state, count in counts.items():
        y_off += 25
        cv2.putText(frame, f"{state}: {count}", (10, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Classroom Monitor", frame)

cam.release()
