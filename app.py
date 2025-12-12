import os
import io
import base64
import time
from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
from ultralytics import YOLO

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

model = None

def get_model():
    global model
    if model is None:
        model = YOLO('yolov8n.pt')
    return model

def infer_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return None, None, []
    
    yolo = get_model()
    start_time = time.time()
    results = yolo.predict(source=img, imgsz=640, device='cpu', conf=0.25, verbose=False)
    inference_time = (time.time() - start_time) * 1000
    
    annotated = results[0].plot()
    
    detections = []
    if results[0].boxes is not None:
        for i, box in enumerate(results[0].boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = yolo.names[cls_id]
            xyxy = box.xyxy[0].tolist()
            detections.append({
                'class': cls_name,
                'confidence': round(conf * 100, 1),
                'bbox': [round(x, 1) for x in xyxy]
            })
    
    return annotated, inference_time, detections

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    image_bytes = file.read()
    annotated, inference_time, detections = infer_image(image_bytes)
    
    if annotated is None:
        return jsonify({'error': 'Could not process image'}), 400
    
    _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        'image': f'data:image/jpeg;base64,{img_base64}',
        'inference_time': round(inference_time, 1),
        'detections': detections
    })

@app.route('/webcam', methods=['POST'])
def webcam():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400
    
    image_data = data['image']
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    
    image_bytes = base64.b64decode(image_data)
    annotated, inference_time, detections = infer_image(image_bytes)
    
    if annotated is None:
        return jsonify({'error': 'Could not process frame'}), 400
    
    _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        'image': f'data:image/jpeg;base64,{img_base64}',
        'inference_time': round(inference_time, 1),
        'detections': detections
    })

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("Loading YOLOv8 model...")
    get_model()
    print("Model loaded! Starting server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
