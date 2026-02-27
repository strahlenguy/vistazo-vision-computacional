# CV - Computer Vision Experiments

A collection of real-time computer vision scripts exploring object detection, segmentation, and zero-shot classification using OpenCV, YOLO, FastSAM, and CLIP.

## Setup

```bash
uv sync
```

Some scripts download model weights automatically on first run (`yolo11n.pt`, `FastSAM-s.pt`, `ViT-B/32`).

## Scripts

### Real-time demos (webcam)

| Script | Description |
|--------|-------------|
| `scripts/camera.py` | Basic webcam capture |
| `scripts/yolo_detect.py` | YOLO object detection |
| `scripts/yolo_fps.py` | YOLO detection with FPS counter |
| `scripts/yolo_record.py` | YOLO detection with FPS + video recording |
| `scripts/yolo_clip.py` | YOLO + CLIP zero-shot classification |
| `scripts/fastsam.py` | FastSAM real-time segmentation |
| `scripts/fastsam_clip.py` | FastSAM segmentation + CLIP labeling |
| `scripts/classroom_monitor.py` | Classroom attention monitor (YOLO + CLIP) |

### Image utilities

| Script | Description |
|--------|-------------|
| `scripts/utils/grayscale_cv.py` | Convert image to grayscale using OpenCV |
| `scripts/utils/grayscale_numpy.py` | Convert image to grayscale using raw NumPy |
| `scripts/utils/noise_compare.py` | Extract and compare noise residuals between two images |
| `scripts/utils/noise_heatmap.py` | Visualize noise residuals as a colormap heatmap |

## Usage

```bash
# Run any script
uv run python scripts/camera.py

# Noise comparison (real vs AI-generated image)
uv run python scripts/utils/noise_compare.py <image_1> <image_2>
```

Press **q** to quit any webcam demo.

## Tech Stack

- **OpenCV** - image/video processing
- **YOLO v11** (Ultralytics) - real-time object detection
- **FastSAM** - real-time segmentation
- **CLIP** (OpenAI) - zero-shot image classification
- **Python 3.12** / **uv**
