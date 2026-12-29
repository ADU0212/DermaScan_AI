import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from pathlib import Path
from collections import Counter

DATA_DIR = Path(__file__).parent / "images" / "multi_disease_dataset"
MODEL_SAVE_PATH = Path(__file__).parent / "skin_disease_model.pth"
CLASSES_SAVE_PATH = Path(__file__).parent / "classes.json"

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Image Transformations & Medical Augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # 2. Load dataset from directory
    full_dataset = datasets.ImageFolder(root=str(DATA_DIR), transform=train_transform)
    classes = full_dataset.classes
    print(f"\nDetected {len(classes)} clinical disease classes:")
    for i, c in enumerate(classes, 1):
        print(f"  {i}. {c}")
    
    with open(CLASSES_SAVE_PATH, "w") as f:
        json.dump(classes, f, indent=2)
    print(f"\nSaved class mappings to {CLASSES_SAVE_PATH}")
    
    # 3. Train / Validation Split (80% train, 20% validation)
    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)
    
    train_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=8, shuffle=False)
    
    print(f"Total images: {len(full_dataset)} (Training: {train_size}, Validation: {val_size})")
    
    # 4. Model Architecture: Transfer Learning with MobileNetV3
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    
    # Replace final classification head
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, len(classes))
    )
    model = model.to(device)
    
    # 5. Loss & Optimizer (handling class balance)
    class_counts = Counter([full_dataset.targets[i] for i in train_subset.indices])
    total_train = len(train_subset)
    weights_tensor = torch.tensor([
        total_train / (len(classes) * max(class_counts[c], 1)) for c in range(len(classes))
    ], dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)
    
    # 6. Training Loop
    epochs = 12
    print(f"\nStarting multi-disease model training for {epochs} epochs...")
    best_val_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
        scheduler.step()
        train_loss = running_loss / total
        train_acc = (correct / total) * 100.0
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        val_loss /= max(val_total, 1)
        val_acc = (val_correct / max(val_total, 1)) * 100.0
        
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:5.1f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:5.1f}%")
        
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print(f"\nTraining Complete! Best Multi-Disease Validation Accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()
