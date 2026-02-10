"""
Training Script for Animal Detection with YOLOv8

This script provides utilities for training custom YOLOv8 models
on animal detection datasets.

Usage:
    python train.py --data data/animals.yaml --epochs 50 --model yolov8n.pt
"""

import argparse
import os
from pathlib import Path


def train_yolo(data_yaml: str, 
               model: str = 'yolov8n.pt',
               epochs: int = 50,
               imgsz: int = 640,
               batch: int = 16,
               device: str = 'cpu',
               project: str = 'runs/detect',
               name: str = 'train'):
    """
    Train a YOLOv8 model on a custom dataset.
    
    Args:
        data_yaml: Path to dataset configuration YAML
        model: Base model to start from (yolov8n.pt, yolov8s.pt, etc.)
        epochs: Number of training epochs
        imgsz: Input image size
        batch: Batch size
        device: Device to train on ('cpu', 'cuda', '0', '0,1', etc.)
        project: Project directory for saving runs
        name: Name for this training run
    """
    from ultralytics import YOLO
    
    print(f"Loading base model: {model}")
    yolo = YOLO(model)
    
    print(f"Starting training on {device}...")
    print(f"  Dataset: {data_yaml}")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {imgsz}")
    print(f"  Batch size: {batch}")
    
    results = yolo.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        patience=10,
        save=True,
        save_period=10,
        plots=True,
        verbose=True
    )
    
    print("\nTraining complete!")
    print(f"Best model saved to: {project}/{name}/weights/best.pt")
    
    return results


def export_model(model_path: str, format: str = 'onnx', imgsz: int = 640):
    """
    Export a trained YOLOv8 model to different formats.
    
    Args:
        model_path: Path to trained .pt model
        format: Export format ('onnx', 'torchscript', 'openvino', etc.)
        imgsz: Input image size for export
    """
    from ultralytics import YOLO
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Exporting to {format} format...")
    export_path = model.export(format=format, imgsz=imgsz)
    
    print(f"Model exported to: {export_path}")
    return export_path


def validate_model(model_path: str, data_yaml: str, device: str = 'cpu'):
    """
    Validate a trained model on the test set.
    
    Args:
        model_path: Path to trained model
        data_yaml: Path to dataset configuration
        device: Device to run validation on
    """
    from ultralytics import YOLO
    
    model = YOLO(model_path)
    
    print(f"Validating model on test set...")
    results = model.val(data=data_yaml, device=device, split='test')
    
    print("\nValidation Results:")
    print(f"  mAP50: {results.box.map50:.4f}")
    print(f"  mAP50-95: {results.box.map:.4f}")
    
    return results


def create_sample_yaml():
    """Create a sample dataset configuration YAML file."""
    sample_yaml = """# Animal Detection Dataset Configuration
# Edit paths to match your dataset structure

train: dataset/images/train
val: dataset/images/val
test: dataset/images/test

# Number of classes
nc: 10

# Class names (customize for your dataset)
names:
  - cat
  - dog
  - cow
  - elephant
  - horse
  - sheep
  - bear
  - deer
  - rabbit
  - bird
"""
    
    os.makedirs('data', exist_ok=True)
    with open('data/animals.yaml', 'w') as f:
        f.write(sample_yaml)
    
    print("Created sample config: data/animals.yaml")
    print("Edit the file to match your dataset structure and class names.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train YOLOv8 for animal detection')
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--data', type=str, required=True,
                             help='Path to dataset YAML config')
    train_parser.add_argument('--model', type=str, default='yolov8n.pt',
                             help='Base model (yolov8n.pt, yolov8s.pt, etc.)')
    train_parser.add_argument('--epochs', type=int, default=50,
                             help='Number of training epochs')
    train_parser.add_argument('--imgsz', type=int, default=640,
                             help='Input image size')
    train_parser.add_argument('--batch', type=int, default=16,
                             help='Batch size')
    train_parser.add_argument('--device', type=str, default='cpu',
                             help='Device (cpu, cuda, 0, 0,1, etc.)')
    train_parser.add_argument('--name', type=str, default='train',
                             help='Name for this training run')
    
    export_parser = subparsers.add_parser('export', help='Export a trained model')
    export_parser.add_argument('--model', type=str, required=True,
                              help='Path to trained .pt model')
    export_parser.add_argument('--format', type=str, default='onnx',
                              help='Export format (onnx, torchscript, etc.)')
    export_parser.add_argument('--imgsz', type=int, default=640,
                              help='Input image size')
    
    val_parser = subparsers.add_parser('validate', help='Validate a model')
    val_parser.add_argument('--model', type=str, required=True,
                           help='Path to trained model')
    val_parser.add_argument('--data', type=str, required=True,
                           help='Path to dataset YAML config')
    val_parser.add_argument('--device', type=str, default='cpu',
                           help='Device')
    
    init_parser = subparsers.add_parser('init', help='Create sample config files')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_yolo(
            data_yaml=args.data,
            model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            name=args.name
        )
    elif args.command == 'export':
        export_model(
            model_path=args.model,
            format=args.format,
            imgsz=args.imgsz
        )
    elif args.command == 'validate':
        validate_model(
            model_path=args.model,
            data_yaml=args.data,
            device=args.device
        )
    elif args.command == 'init':
        create_sample_yaml()
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  1. python train.py init           # Create sample config")
        print("  2. Edit data/animals.yaml         # Set your dataset paths")
        print("  3. python train.py train --data data/animals.yaml --epochs 50")
        print("  4. python train.py export --model runs/detect/train/weights/best.pt")
