"""
Dataset Preprocessing Script for Animal Detection

This script handles dataset splitting and organization for training
animal detection models with YOLOv8.

Supports two formats:
1. Classification format: /train/<class_name>/*.jpg
2. YOLO detection format: /images/{train,val,test}/*.jpg + /labels/{train,val,test}/*.txt
"""

from pathlib import Path
import random
import shutil
from sklearn.model_selection import train_test_split
import argparse


def stratified_split_classification(src_dir: str, dst_dir: str, 
                                   test_size: float = 0.15, 
                                   val_size: float = 0.15, 
                                   seed: int = 42):
    """
    Split a classification dataset into train/val/test sets.
    
    Args:
        src_dir: Source directory with subdirectories for each class
        dst_dir: Destination directory for split dataset
        test_size: Fraction of data for test set (0-1)
        val_size: Fraction of data for validation set (0-1)
        seed: Random seed for reproducibility
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    
    if not src.exists():
        print(f"Source directory '{src}' not found!")
        return
    
    classes = [p.name for p in src.iterdir() if p.is_dir()]
    if not classes:
        print(f"No class subdirectories found in '{src}'")
        return
    
    print(f"Found {len(classes)} classes: {classes}")
    
    dst.mkdir(parents=True, exist_ok=True)
    
    total_files = 0
    split_counts = {'train': 0, 'val': 0, 'test': 0}
    
    for c in classes:
        files = list((src / c).glob('*.jpg')) + \
                list((src / c).glob('*.jpeg')) + \
                list((src / c).glob('*.png')) + \
                list((src / c).glob('*.webp'))
        
        if len(files) < 3:
            print(f"Warning: Class '{c}' has only {len(files)} images, skipping split")
            continue
        
        trainval, test = train_test_split(
            files, 
            test_size=test_size, 
            random_state=seed
        )
        
        train, val = train_test_split(
            trainval, 
            test_size=val_size / (1 - test_size), 
            random_state=seed
        )
        
        for split_name, arr in [('train', train), ('val', val), ('test', test)]:
            out_dir = dst / split_name / c
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in arr:
                shutil.copy(f, out_dir / f.name)
            split_counts[split_name] += len(arr)
        
        total_files += len(files)
        print(f"  {c}: {len(train)} train, {len(val)} val, {len(test)} test")
    
    print(f"\nTotal: {total_files} files split into:")
    print(f"  Train: {split_counts['train']} ({split_counts['train']/total_files*100:.1f}%)")
    print(f"  Val: {split_counts['val']} ({split_counts['val']/total_files*100:.1f}%)")
    print(f"  Test: {split_counts['test']} ({split_counts['test']/total_files*100:.1f}%)")


def split_yolo_detection(src_images: str, src_labels: str, dst_dir: str,
                         test_size: float = 0.15,
                         val_size: float = 0.15,
                         seed: int = 42):
    """
    Split a YOLO detection dataset into train/val/test sets.
    
    Args:
        src_images: Directory containing all images
        src_labels: Directory containing all YOLO format labels (.txt files)
        dst_dir: Destination directory for split dataset
        test_size: Fraction for test set
        val_size: Fraction for validation set
        seed: Random seed
    """
    src_img = Path(src_images)
    src_lbl = Path(src_labels)
    dst = Path(dst_dir)
    
    if not src_img.exists():
        print(f"Source images directory '{src_img}' not found!")
        return
    
    image_files = list(src_img.glob('*.jpg')) + \
                  list(src_img.glob('*.jpeg')) + \
                  list(src_img.glob('*.png'))
    
    if not image_files:
        print(f"No images found in '{src_img}'")
        return
    
    valid_pairs = []
    for img in image_files:
        label_file = src_lbl / (img.stem + '.txt')
        if label_file.exists():
            valid_pairs.append((img, label_file))
    
    print(f"Found {len(valid_pairs)} image-label pairs")
    
    trainval, test = train_test_split(valid_pairs, test_size=test_size, random_state=seed)
    train, val = train_test_split(trainval, test_size=val_size/(1-test_size), random_state=seed)
    
    for split_name, pairs in [('train', train), ('val', val), ('test', test)]:
        img_out = dst / 'images' / split_name
        lbl_out = dst / 'labels' / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        
        for img, lbl in pairs:
            shutil.copy(img, img_out / img.name)
            shutil.copy(lbl, lbl_out / lbl.name)
    
    print(f"\nDataset split complete:")
    print(f"  Train: {len(train)} pairs")
    print(f"  Val: {len(val)} pairs")
    print(f"  Test: {len(test)} pairs")
    print(f"\nOutput structure:")
    print(f"  {dst}/images/{{train,val,test}}/*.jpg")
    print(f"  {dst}/labels/{{train,val,test}}/*.txt")


def create_yolo_yaml(dst_dir: str, class_names: list, output_file: str = None):
    """
    Create a YOLO dataset configuration YAML file.
    
    Args:
        dst_dir: Dataset directory path
        class_names: List of class names
        output_file: Output YAML file path
    """
    dst = Path(dst_dir).absolute()
    
    if output_file is None:
        output_file = dst / 'dataset.yaml'
    
    yaml_content = f"""# YOLO Dataset Configuration
# Auto-generated by preprocess.py

train: {dst}/images/train
val: {dst}/images/val
test: {dst}/images/test

nc: {len(class_names)}
names: {class_names}
"""
    
    with open(output_file, 'w') as f:
        f.write(yaml_content)
    
    print(f"Created dataset config: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess dataset for animal detection')
    parser.add_argument('--mode', choices=['classification', 'detection'], 
                        default='classification',
                        help='Dataset format mode')
    parser.add_argument('--src', type=str, default='raw_images',
                        help='Source directory')
    parser.add_argument('--src-labels', type=str, default='raw_labels',
                        help='Source labels directory (for detection mode)')
    parser.add_argument('--dst', type=str, default='dataset',
                        help='Destination directory')
    parser.add_argument('--test-size', type=float, default=0.15,
                        help='Test set fraction')
    parser.add_argument('--val-size', type=float, default=0.15,
                        help='Validation set fraction')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    if args.mode == 'classification':
        print("Splitting classification dataset...")
        stratified_split_classification(
            args.src, args.dst,
            test_size=args.test_size,
            val_size=args.val_size,
            seed=args.seed
        )
    else:
        print("Splitting detection dataset...")
        split_yolo_detection(
            args.src, args.src_labels, args.dst,
            test_size=args.test_size,
            val_size=args.val_size,
            seed=args.seed
        )
