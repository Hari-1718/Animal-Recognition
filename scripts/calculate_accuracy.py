from ultralytics import YOLO

# Load the custom trained model
model = YOLO('runs/classify/animal_cls/weights/best.pt')

# Validate on the dataset
print("Calculating accuracy...")
metrics = model.val(data='data/datasetA')

print(f"\nModel Accuracy (Top-1): {metrics.top1:.2%}")
print(f"Model Accuracy (Top-5): {metrics.top5:.2%}")
