import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from pathlib import Path
from collections import Counter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from models import get_mobilenet_v3, get_resnet18

DATA_DIR = Path(__file__).parent / "images" / "multi_disease_dataset"
BENCHMARK_SAVE_PATH = Path(__file__).parent / "benchmark_results.json"
CLASSES_SAVE_PATH = Path(__file__).parent / "classes.json"

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_single_model(model_name, model, train_loader, val_loader, criterion, device, epochs=10):
    print(f"\n=======================================================")
    print(f"Training Architecture: {model_name} ({count_parameters(model):,} parameters)")
    print(f"=======================================================")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None
    
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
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
        train_loss = running_loss / max(total, 1)
        train_acc = (correct / max(total, 1)) * 100.0
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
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
        
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        
        print(f"[{model_name}] Ep {epoch:2d}/{epochs} | Tr Loss: {train_loss:.4f} Acc: {train_acc:5.1f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:5.1f}%")
        
        if val_acc >= best_val_acc or best_state is None:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()
            
    total_train_time = round(time.time() - start_time, 2)
    model.load_state_dict(best_state)
    return model, history, total_train_time

def evaluate_model(model, val_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    latencies = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            t0 = time.time()
            outputs = model(images)
            latencies.append((time.time() - t0) / images.size(0))
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            
    avg_latency_ms = round(sum(latencies) / max(len(latencies), 1) * 1000, 2)
    acc = round(accuracy_score(all_labels, all_preds) * 100.0, 2)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()
    
    return {
        "accuracy": acc,
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "latency_ms": avg_latency_ms,
        "confusion_matrix": cm,
        "predictions": all_preds,
        "true_labels": all_labels
    }

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Multi-Model Training Pipeline initiated on device: {device}")
    
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    full_dataset = datasets.ImageFolder(root=str(DATA_DIR), transform=transform_train)
    classes = full_dataset.classes
    num_classes = len(classes)
    
    with open(CLASSES_SAVE_PATH, "w") as f:
        json.dump(classes, f, indent=2)
        
    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)
    
    train_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=8, shuffle=False)
    
    class_counts = Counter([full_dataset.targets[i] for i in train_subset.indices])
    weights_tensor = torch.tensor([
        len(train_subset) / (num_classes * max(class_counts[c], 1)) for c in range(num_classes)
    ], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    
    models_dict = {
        "MobileNetV3_Small": get_mobilenet_v3(num_classes).to(device),
        "ResNet18": get_resnet18(num_classes).to(device)
    }
    
    results = {}
    trained_models = {}
    
    for name, model in models_dict.items():
        trained_model, hist, train_time = train_single_model(
            name, model, train_loader, val_loader, criterion, device, epochs=10
        )
        eval_metrics = evaluate_model(trained_model, val_loader, device)
        save_path = Path(__file__).parent / f"{name.lower()}.pth"
        torch.save(trained_model.state_dict(), save_path)
        print(f"Saved weights for {name} to {save_path.name}")
        
        results[name] = {
            "parameters": count_parameters(model),
            "training_time_s": train_time,
            "accuracy": eval_metrics["accuracy"],
            "precision": eval_metrics["precision"],
            "recall": eval_metrics["recall"],
            "f1_score": eval_metrics["f1_score"],
            "latency_ms": eval_metrics["latency_ms"],
            "history": hist,
            "confusion_matrix": eval_metrics["confusion_matrix"],
            "weights_file": f"{name.lower()}.pth"
        }
        trained_models[name] = trained_model
        
    # Build & Evaluate Soft-Voting Ensemble
    print("\n=======================================================")
    print("Evaluating Soft-Voting Ensemble (MobileNetV3 + ResNet18)")
    print("=======================================================")
    ens_preds, all_labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            p_mob = torch.softmax(trained_models["MobileNetV3_Small"](images), dim=1)
            p_res = torch.softmax(trained_models["ResNet18"](images), dim=1)
            
            # Weighted average
            p_ens = 0.50 * p_mob + 0.50 * p_res
            _, preds = torch.max(p_ens, 1)
            ens_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            
    ens_acc = round(accuracy_score(all_labels, ens_preds) * 100.0, 2)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, ens_preds, average="weighted", zero_division=0)
    cm_ens = confusion_matrix(all_labels, ens_preds).tolist()
    
    results["Ensemble_Classifier"] = {
        "parameters": sum(r["parameters"] for r in results.values()),
        "training_time_s": sum(r["training_time_s"] for r in results.values()),
        "accuracy": ens_acc,
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "latency_ms": round(sum(r["latency_ms"] for r in results.values()), 2),
        "confusion_matrix": cm_ens,
        "weights_file": "ensemble"
    }
    
    with open(BENCHMARK_SAVE_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll models trained and benchmarked! Saved results to {BENCHMARK_SAVE_PATH}")
    
    # Also save the best single model weights as default skin_disease_model.pth
    best_single = max(
        [k for k in results if k != "Ensemble_Classifier"],
        key=lambda k: results[k]["accuracy"]
    )
    best_file = Path(__file__).parent / f"{best_single.lower()}.pth"
    import shutil
    shutil.copy2(best_file, Path(__file__).parent / "skin_disease_model.pth")
    print(f"Set best single model ({best_single} - {results[best_single]['accuracy']}%) as default skin_disease_model.pth")

if __name__ == "__main__":
    main()
