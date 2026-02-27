import cv2
import numpy as np
import sys

def extract_noise(input_path, output_path):
    img = cv2.imread(input_path)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = gray - denoised

    noise_vis = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    noise_color = cv2.applyColorMap(noise_vis, cv2.COLORMAP_INFERNO)

    noise_std = np.std(noise)

    cv2.imwrite(output_path, noise_color)
    
if __name__ == "__main__":
    # print("Uso: python noise_compare.py <imagen_real> <imagen_ai>")
    
    extract_noise(sys.argv[1], "noise_real.png")
    extract_noise(sys.argv[2], "noise_ai.png")
    