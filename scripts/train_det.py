from ultralytics import YOLO
import os

def train():
    # Load a model
    model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

    # Use absolute path for data.yaml to avoid path issues
    data_path = os.path.abspath('data/roboflow_dataset/data.yaml')

    # Train the model
    # epochs=10 to ensure convergence
    results = model.train(data=data_path, epochs=10, imgsz=640, name='animal_det')

if __name__ == '__main__':
    train()
