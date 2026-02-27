import cv2
import torch
import clip
from ultralytics import YOLO
from PIL import Image

# Cargar modelos
model_yolo = YOLO("yolo11n.pt")
model_clip, preprocess = clip.load("ViT-B/32")

# Textos para clasificar con CLIP (personaliza esta lista)
labels = ["a person", "a phone", "a cup", "a bottle", "a book", "food", "a chair", "a computer"]

text_tokens = clip.tokenize(labels).to("cpu")

def classify_crop(frame, box):
    x1, y1, x2, y2 = map(int, box)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "?"
    pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    img_input = preprocess(pil_img).unsqueeze(0)
    with torch.no_grad():
        logits = model_clip(img_input, text_tokens)[0]
        probs = logits.softmax(dim=-1)[0]
    best = probs.argmax().item()
    return f"{labels[best]} ({probs[best]:.0%})"

cam = cv2.VideoCapture(0)

while cv2.waitKey(1) != ord('q'):
    ok, frame = cam.read()
    if not ok:
        continue

    results = model_yolo(frame, verbose=False)

    for box in results[0].boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        label = classify_crop(frame, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("YOLO + CLIP", frame)

cam.release()
