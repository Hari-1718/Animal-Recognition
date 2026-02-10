import os
import io
import base64
import time
from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

models = {
    'custom': None,
    'general': None,
    'detection': None,
    'combined': None
}

def get_model(model_type='custom'):
    """
    Lazy loads the requested YOLO model.
    """
    global models
    
    if models[model_type] is None:
        if model_type == 'custom':
            # Load the trained classification model
            model_path = os.path.join('runs', 'classify', 'animal_cls', 'weights', 'best.pt')
            if os.path.exists(model_path):
                print(f"Loading custom model from {model_path}")
                models['custom'] = YOLO(model_path)
            else:
                print("Custom model not found, falling back to standard YOLOv8n (Detection)")
                models['custom'] = YOLO('yolov8n.pt')
        elif model_type == 'detection':
            # Load the trained detection model
            model_path = os.path.join('runs', 'detect', 'animal_det', 'weights', 'best.pt')
            if os.path.exists(model_path):
                print(f"Loading detection model from {model_path}")
                models['detection'] = YOLO(model_path)
            else:
                print("Detection model not found, falling back to standard YOLOv8n (COCO)")
                models['detection'] = YOLO('yolov8n.pt')
        elif model_type == 'combined':
            # Load BOTH models for hybrid pipeline
            if models.get('det') is None:
                print("Loading Hybrid: Detection Model (yolov8l.pt)")
                models['det'] = YOLO('yolov8l.pt')
            if models.get('cls') is None:
                print("Loading Hybrid: Classification Model (yolov8x-cls.pt)")
                models['cls'] = YOLO('yolov8x-cls.pt')
            models['combined'] = {'det': models['det'], 'cls': models['cls']}
        elif model_type == 'combined':
            # Load BOTH models for hybrid pipeline
            if models.get('det') is None:
                print("Loading Hybrid: Detection Model (yolov8l.pt)")
                models['det'] = YOLO('yolov8l.pt')
            if models.get('cls') is None:
                print("Loading Hybrid: Classification Model (yolov8x-cls.pt)")
                models['cls'] = YOLO('yolov8x-cls.pt')
            models['combined'] = {'det': models['det'], 'cls': models['cls']}
        else:
            # Load general model
            print("Loading general model (yolov8l.pt)")
            models['general'] = YOLO('yolov8l.pt')
            
    return models[model_type]

def infer_image(image_bytes, model_type='custom'):
    """
    Process the image and run YOLO inference.
    Returns annotated image and detection results.
    """
    # Decode image from bytes
    try:
        img_orig = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, None, []
    
    try:
        # Save debug image
        img_orig.save("debug_input.jpg")
    except Exception as e:
        print(f"Error saving debug image: {e}")

    start_time = time.time()
    detections = []
    annotated = None
    
    print(f"DEBUG: infer_image called with model_type='{model_type}'")
    
    if model_type == 'combined':
        print("DEBUG: Entering Hybrid Pipeline")
        # HYBRID PIPELINE
        models_dict = get_model('combined')
        det_model = models_dict['det']
        cls_model = models_dict['cls']
        
        # 1. Run Detection
        results_det = det_model.predict(source=img_orig, imgsz=640, device='cpu', conf=0.25, verbose=False)
        print(f"DEBUG: Detection found {len(results_det[0])} objects")
        
        # Prepare to draw boxes manually
        annotated_frame = results_det[0].plot(labels=False) # Plot boxes without labels first
        
        if hasattr(results_det[0], 'boxes') and results_det[0].boxes is not None:
            for i, box in enumerate(results_det[0].boxes):
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Crop the animal
                crop = img_orig.crop((x1, y1, x2, y2))
                
                # 2. Run Classification on Crop
                # Use 224 for classification standards
                results_cls = cls_model.predict(source=crop, imgsz=224, device='cpu', verbose=False)
                
                # Get top class
                probs = results_cls[0].probs
                top1_idx = probs.top1
                class_name = results_cls[0].names[top1_idx]
                conf = probs.top1conf.item()
                
                final_label = class_name.title()
                print(f"DEBUG: Object {i} Classified as: {final_label} ({conf:.2f})")
                
                # Append to results
                detections.append({
                    'class': final_label,
                    'confidence': round(conf * 100, 1),
                    'box': [x1, y1, x2, y2]
                })
                
                # Draw Label on Frame using OpenCV
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                label_text = f"{final_label} {conf:.2f}"
                t_size = cv2.getTextSize(label_text, 0, fontScale=1, thickness=2)[0]
                c2 = p1[0] + t_size[0], p1[1] - t_size[1] - 3
                cv2.rectangle(annotated_frame, p1, c2, [0, 0, 255], -1, cv2.LINE_AA)  # Filled
                cv2.putText(annotated_frame, label_text, (p1[0], p1[1] - 2), 0, 1, [255, 255, 255], thickness=2, lineType=cv2.LINE_AA)
                
        annotated = annotated_frame

    else:
        # Standard Single Model Logic
        yolo = get_model(model_type)
        # Use 640 for Detection models (standard)
        results = yolo.predict(source=img_orig, imgsz=640, device='cpu', conf=0.25, verbose=True)
        annotated = results[0].plot()
        
        # Handle both Classification and Detection outputs for fallback modes
        if hasattr(results[0], 'boxes') and results[0].boxes is not None:
             for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = yolo.names[cls_id]
                detections.append({
                    'class': cls_name,
                    'confidence': round(conf * 100, 1)
                })
        elif hasattr(results[0], 'probs') and results[0].probs is not None:
             probs = results[0].probs
             if hasattr(probs, 'top5'):
                 for i in range(len(probs.top5)):
                    cls_idx = probs.top5[i]
                    conf = probs.top5conf[i].item()
                    cls_name = results[0].names[cls_idx]
                    detections.append({'class': cls_name, 'confidence': round(conf * 100, 1)})


    inference_time = (time.time() - start_time) * 1000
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
    model_type = request.form.get('model_type', 'general')
    annotated, inference_time, detections = infer_image(image_bytes, model_type)
    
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
    model_type = data.get('model_type', 'general')
    annotated, inference_time, detections = infer_image(image_bytes, model_type)
    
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
    print("Loading YOLOv8 models...")
    get_model('custom')
    print("Model loaded! Starting server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
