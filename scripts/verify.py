from ultralytics import YOLO
import os
import glob

def verify():
    # Wait for file to exist (for manual run) or just check
    model_path = os.path.join('runs', 'classify', 'animal_cls', 'weights', 'best.pt')
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    print("Loading model...")
    model = YOLO(model_path)
    
    # Get a validation image
    val_dir = os.path.join('data', 'datasetA', 'val')
    # recursively find a jpg
    images = glob.glob(os.path.join(val_dir, '**', '*.jpg'), recursive=True)
    
    if not images:
        print("No validation images found")
        return
        
    img_path = images[0]
    print(f"Testing on {img_path}")
    
    results = model(img_path)
    
    # Check top1 accuracy/confidence
    top1_idx = results[0].probs.top1
    top1_conf = results[0].probs.top1conf.item()
    class_name = results[0].names[top1_idx]
    
    print(f"Prediction: {class_name} ({top1_conf*100:.1f}%)")
    
    if top1_conf > 0.5:
        print("VERIFICATION PASSED: High confidence prediction")
    else:
        print("VERIFICATION WARNING: Low confidence")

if __name__ == '__main__':
    verify()
