from ultralytics import YOLO

def train():
    # Load a model
    model = YOLO('yolov8n-cls.pt')  # load a pretrained model (recommended for training)

    # Train the model
    # Train the model (using absolute path or relative from root context)
    # Since we run this from root typically, keeping relative path is fine if CWD is correct.
    # But let's use standard path
    results = model.train(data='data/datasetA', epochs=10, imgsz=224, name='animal_cls')

if __name__ == '__main__':
    train()
