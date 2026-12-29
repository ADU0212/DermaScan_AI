"""
Dataset Augmentation Script
Expands each class to ~200 images using aggressive augmentation to improve model accuracy.
"""
import os, random, shutil
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import torchvision.transforms as transforms
import torch

DATA_DIR = Path("images/multi_disease_dataset")
TARGET_PER_CLASS = 200
random.seed(42)

aug_transforms = [
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.RandomVerticalFlip(p=1.0),
    transforms.RandomRotation(30),
    transforms.RandomRotation(60),
    transforms.RandomRotation(90),
    transforms.RandomRotation(180),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.RandomPerspective(distortion_scale=0.2, p=1.0),
    transforms.RandomGrayscale(p=1.0),
    transforms.CenterCrop(180),
]

def augment_image(img_path, save_path):
    try:
        img = Image.open(img_path).convert("RGB")
        aug = random.choice(aug_transforms)
        img_aug = aug(img)
        img_aug = img_aug.resize((224, 224), Image.LANCZOS)
        img_aug.save(save_path, quality=90)
        return True
    except Exception as e:
        print(f"  Warning: Could not augment {img_path}: {e}")
        return False

total_added = 0
for class_dir in sorted(DATA_DIR.iterdir()):
    if not class_dir.is_dir():
        continue
    
    existing = [f for f in class_dir.glob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    count = len(existing)
    
    if count >= TARGET_PER_CLASS:
        print(f"  {class_dir.name}: Already has {count} images — skipping")
        continue
    
    needed = TARGET_PER_CLASS - count
    print(f"  {class_dir.name}: {count} images -> adding {needed} augmented copies")
    
    aug_idx = count + 1
    added = 0
    attempts = 0
    
    while added < needed and attempts < needed * 5:
        src = random.choice(existing)
        save_name = f"aug_{aug_idx:05d}{src.suffix}"
        save_path = class_dir / save_name
        
        if augment_image(src, save_path):
            aug_idx += 1
            added += 1
        attempts += 1
    
    total_added += added
    new_total = len([f for f in class_dir.glob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    print(f"    Done! Now has {new_total} images")

print(f"\nAugmentation complete! Added {total_added} images total.")
print("Each class now has ~200 training images for better model performance.")
