import cv2
import numpy as np
import sys

def extract_noise(input_path, output_path):
    img = cv2.imread(input_path)
    if img is None:
        print(f"Error: no se pudo leer {input_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = gray - denoised

    # Amplificar el ruido y centrar en 128 (gris medio)
    gain = 10
    ghost = np.clip(noise * gain + 128, 0, 255).astype(np.uint8)

    noise_std = np.std(noise)
    cv2.putText(ghost, f"Noise STD: {noise_std:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255), 2)

    cv2.imwrite(output_path, ghost)
    print(f"  {input_path} -> {output_path}  (Noise STD: {noise_std:.4f})")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python noise_compare.py <imagen_real> <imagen_ai>")
        sys.exit(1)

    print("\nExtrayendo residuos de ruido...\n")
    extract_noise(sys.argv[1], "noise_real.png")
    extract_noise(sys.argv[2], "noise_ai.png")
    print("\nListo! Revisa noise_real.png y noise_ai.png")
