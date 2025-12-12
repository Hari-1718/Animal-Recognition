# Animal Detection Web Application

## Overview
A production-ready animal detection web application powered by YOLOv8 and Flask. The application provides real-time object detection through image upload and webcam capture interfaces.

## Current Features
- **Image Upload Detection**: Upload images for automatic animal/object detection with bounding boxes
- **Webcam Detection**: Real-time detection from browser webcam
- **YOLOv8 Integration**: Uses YOLOv8 nano model (CPU-optimized) for fast inference
- **Detection Results**: Shows confidence scores, inference time, and detected object classes
- **Responsive UI**: Modern, clean interface that works on desktop and mobile

## Tech Stack
- **Backend**: Python 3.11, Flask
- **ML Framework**: Ultralytics YOLOv8 (PyTorch CPU)
- **Image Processing**: OpenCV
- **Frontend**: Vanilla JavaScript, HTML5, CSS3

## Project Structure
```
/
├── app.py              # Flask server with detection endpoints
├── train.py            # Training script for custom models
├── preprocess.py       # Dataset preprocessing utilities
├── templates/
│   └── index.html      # Web interface
├── static/             # Static assets
├── data/               # Dataset configurations
├── runs/               # Training outputs (ignored)
└── dataset/            # Training data (ignored)
```

## How to Use

### Web Application
1. Open the web preview
2. **Upload Tab**: Click or drag an image to detect objects
3. **Webcam Tab**: Enable webcam and start detection for real-time analysis

### Training Custom Models
1. Prepare your dataset in YOLO format
2. Run `python train.py init` to create sample config
3. Edit `data/animals.yaml` with your dataset paths
4. Run `python train.py train --data data/animals.yaml --epochs 50`
5. Export: `python train.py export --model runs/detect/train/weights/best.pt`

### Preprocessing Data
```bash
# Classification dataset split
python preprocess.py --mode classification --src raw_images --dst dataset

# Detection dataset split
python preprocess.py --mode detection --src raw_images --src-labels raw_labels --dst dataset
```

## Model Information
- **Default Model**: yolov8n.pt (YOLOv8 Nano - 6.2MB)
- **Inference Device**: CPU
- **Image Size**: 640x640
- **Confidence Threshold**: 0.25

## API Endpoints
- `GET /` - Main web interface
- `POST /upload` - Upload image for detection
- `POST /webcam` - Process webcam frame
- `GET /health` - Health check

## Recent Changes
- Initial setup with YOLOv8 detection
- Image upload and webcam detection
- Modern responsive UI
- Training and preprocessing utilities

## Development Notes
- Server runs on port 5000
- PyTorch CPU version installed for Replit compatibility
- Model loads lazily on first inference request
