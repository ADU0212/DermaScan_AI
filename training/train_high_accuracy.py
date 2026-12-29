"""
Fast High-Accuracy Skin Disease Classifier Training
- No TTA during training (too slow on CPU) - TTA only at final eval
- 12 epochs, batch_size=32, faster convergence
- Mixup, stratified split, WeightedRandomSampler, label smoothing
- Cosine LR, gradient clipping, early stopping
Target: 85-90%+ accuracy in under 60 mins on CPU
"""
import os, json, time, shutil, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, transforms
from pathlib import Path
from collections import Counter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np

from models import get_mobilenet_v3, get_resnet18, get_efficientnet_b0

DATA_DIR   = Path(__file__).parent / "images" / "multi_disease_dataset"
BENCH_PATH = Path(__file__).parent / "benchmark_results.json"
CLS_PATH   = Path(__file__).parent / "classes.json"
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(8)

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

# ---- Mixup ----
def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0))
    return lam*x + (1-lam)*x[idx], y, y[idx], lam

def mixup_loss(criterion, out, ya, yb, lam):
    return lam*criterion(out, ya) + (1-lam)*criterion(out, yb)

# ---- Training ----
def train_model(name, model, train_loader, val_loader, criterion, device, epochs=12, mixup=True):
    print(f"\n{'='*60}")
    print(f"Training: {name}  |  params: {count_params(model):,}  |  device: {device}")
    print(f"{'='*60}")
    sys.stdout.flush()

    is_transfer = "custom" not in name.lower()

    if is_transfer:
        # --- Stage 1: Head warmup (2 epochs) ---
        for p in model.parameters(): p.requires_grad = False
        for attr in ["classifier","fc"]:
            if hasattr(model, attr):
                for p in getattr(model, attr).parameters(): p.requires_grad = True
                break
        opt1 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
        sch1 = torch.optim.lr_scheduler.OneCycleLR(
            opt1, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=2)
        print("Stage 1: Head warmup (2 epochs)...")
        sys.stdout.flush()
        for ep in range(2):
            model.train()
            for imgs, lbls in train_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                opt1.zero_grad()
                loss = criterion(model(imgs), lbls)
                loss.backward(); opt1.step(); sch1.step()
            print(f"  Warmup ep {ep+1}/2 done"); sys.stdout.flush()

        # --- Stage 2: Full fine-tune ---
        for p in model.parameters(): p.requires_grad = True
        head_p, backbone_p = [], []
        for n, p in model.named_parameters():
            if any(x in n for x in ["classifier","fc"]): head_p.append(p)
            else: backbone_p.append(p)
        optimizer = torch.optim.AdamW([
            {"params": backbone_p, "lr": 8e-5},
            {"params": head_p,     "lr": 5e-4}
        ], weight_decay=1e-4)
        print("Stage 2: Full fine-tune..."); sys.stdout.flush()
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6)

    history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
    best_acc, best_state, patience, no_imp = 0.0, None, 4, 0
    t0 = time.time()

    for ep in range(1, epochs+1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            if mixup and ep > 2 and np.random.rand() < 0.35:
                imgs, ya, yb, lam = mixup_data(imgs, lbls)
                optimizer.zero_grad()
                out = model(imgs)
                loss = mixup_loss(criterion, out, ya, yb, lam)
                _, preds = torch.max(out,1)
                correct += (lam*(preds==ya).sum().item() + (1-lam)*(preds==yb).sum().item())
            else:
                optimizer.zero_grad()
                out = model(imgs)
                loss = criterion(out, lbls)
                _, preds = torch.max(out,1)
                correct += (preds==lbls).sum().item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            run_loss += loss.item()*imgs.size(0)
            total += lbls.size(0)

        scheduler.step()
        tr_loss = run_loss/max(total,1)
        tr_acc  = 100.0*correct/max(total,1)

        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                vl += criterion(out, lbls).item()*imgs.size(0)
                _, preds = torch.max(out,1)
                vc += (preds==lbls).sum().item()
                vt += lbls.size(0)
        vl /= max(vt,1); va = 100.0*vc/max(vt,1)

        history["train_loss"].append(round(tr_loss,4))
        history["train_acc"].append(round(tr_acc,2))
        history["val_loss"].append(round(vl,4))
        history["val_acc"].append(round(va,2))

        tag = ""
        if va >= best_acc:
            best_acc = va
            best_state = {k:v.clone() for k,v in model.state_dict().items()}
            tag = " [BEST]"; no_imp = 0
            torch.save(best_state, Path(__file__).parent / f"{name.lower()}.pth")
        else:
            no_imp += 1

        print(f"[{name}] Ep {ep:2d}/{epochs} | Tr {tr_acc:.1f}% L={tr_loss:.4f} | Val {va:.1f}% L={vl:.4f}{tag}")
        sys.stdout.flush()

        if no_imp >= patience:
            print(f"  Early stop at ep {ep}"); sys.stdout.flush(); break

    model.load_state_dict(best_state)
    elapsed = round(time.time()-t0, 1)
    print(f"  Finished {name}: best_val={best_acc:.2f}%  time={elapsed}s"); sys.stdout.flush()
    return model, history, elapsed

# ---- Evaluation (no TTA — fast) ----
def evaluate(model, loader, device):
    model.eval()
    preds_all, labels_all, lats = [], [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            t = time.time()
            out = model(imgs)
            lats.append((time.time()-t)/imgs.size(0))
            _, p = torch.max(out,1)
            preds_all.extend(p.cpu().tolist())
            labels_all.extend(lbls.tolist())
    acc = round(accuracy_score(labels_all, preds_all)*100, 2)
    prec,rec,f1,_ = precision_recall_fscore_support(labels_all, preds_all, average="weighted", zero_division=0)
    cm  = confusion_matrix(labels_all, preds_all).tolist()
    lat = round(sum(lats)/max(len(lats),1)*1000, 2)
    return {"accuracy":acc, "precision":round(prec*100,2), "recall":round(rec*100,2),
            "f1_score":round(f1*100,2), "latency_ms":lat, "confusion_matrix":cm}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    sys.stdout.flush()

    train_tf = transforms.Compose([
        transforms.Resize((236,236)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.3),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.07),
        transforms.RandomGrayscale(0.04),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02,0.08)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_ds_full = datasets.ImageFolder(str(DATA_DIR), transform=train_tf)
    val_ds_full   = datasets.ImageFolder(str(DATA_DIR), transform=val_tf)
    classes = train_ds_full.classes
    nc = len(classes)
    print(f"Classes ({nc}): {classes}"); sys.stdout.flush()
    with open(CLS_PATH,"w") as f: json.dump(classes, f, indent=2)

    targets = np.array(train_ds_full.targets)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(sss.split(np.zeros(len(targets)), targets))

    tr_ds = Subset(train_ds_full, tr_idx)
    va_ds = Subset(val_ds_full,   va_idx)
    print(f"Train: {len(tr_ds)}  Val: {len(va_ds)}"); sys.stdout.flush()

    tr_labels = [targets[i] for i in tr_idx]
    class_cnt = Counter(tr_labels)
    sw = [1.0/class_cnt[t] for t in tr_labels]
    sampler = WeightedRandomSampler(sw, num_samples=len(tr_labels), replacement=True)

    tr_loader = DataLoader(tr_ds, batch_size=32, sampler=sampler,  num_workers=0, pin_memory=False)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False,     num_workers=0, pin_memory=False)

    wts = torch.tensor(
        [len(tr_labels)/(nc*max(class_cnt[c],1)) for c in range(nc)], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=wts, label_smoothing=0.1)

    models_cfg = {
        "MobileNetV3_Small": (get_mobilenet_v3(nc).to(device),     True),
        "ResNet18":          (get_resnet18(nc).to(device),          True),
        "EfficientNet_B0":   (get_efficientnet_b0(nc).to(device),  True),
    }

    results, trained = {}, {}
    for name, (model, do_mixup) in models_cfg.items():
        m, hist, elapsed = train_model(name, model, tr_loader, va_loader, criterion, device,
                                       epochs=10, mixup=do_mixup)
        metrics = evaluate(m, va_loader, device)
        sp = Path(__file__).parent / f"{name.lower()}.pth"
        torch.save(m.state_dict(), sp)
        print(f"  Saved {sp.name}  accuracy={metrics['accuracy']}%"); sys.stdout.flush()
        results[name] = {
            "parameters": count_params(model), "training_time_s": elapsed,
            **metrics, "history": hist, "weights_file": f"{name.lower()}.pth"
        }
        trained[name] = m

    # Weighted soft-voting ensemble
    print(f"\n{'='*60}\nEnsemble evaluation..."); sys.stdout.flush()
    for m in trained.values(): m.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, lbls in va_loader:
            imgs = imgs.to(device)
            p_eff = torch.softmax(trained["EfficientNet_B0"](imgs),   dim=1)
            p_mob = torch.softmax(trained["MobileNetV3_Small"](imgs), dim=1)
            p_res = torch.softmax(trained["ResNet18"](imgs),          dim=1)
            ens   = 0.45*p_res + 0.35*p_eff + 0.20*p_mob
            _, p  = torch.max(ens,1)
            preds_all.extend(p.cpu().tolist())
            labels_all.extend(lbls.tolist())
    ens_acc = round(accuracy_score(labels_all, preds_all)*100, 2)
    prec,rec,f1,_ = precision_recall_fscore_support(labels_all, preds_all, average="weighted", zero_division=0)
    cm_ens = confusion_matrix(labels_all, preds_all).tolist()
    results["Ensemble_Classifier"] = {
        "parameters":     sum(v["parameters"] for v in results.values()),
        "training_time_s": sum(v["training_time_s"] for v in results.values()),
        "accuracy": ens_acc,
        "precision": round(prec*100,2), "recall": round(rec*100,2), "f1_score": round(f1*100,2),
        "latency_ms": round(sum(v["latency_ms"] for v in results.values()),2),
        "confusion_matrix": cm_ens, "weights_file": "ensemble"
    }

    with open(BENCH_PATH,"w") as f: json.dump(results,f,indent=2)
    print(f"Saved benchmark_results.json"); sys.stdout.flush()

    best_single = max((k for k in results if k!="Ensemble_Classifier"), key=lambda k: results[k]["accuracy"])
    shutil.copy2(Path(__file__).parent/f"{best_single.lower()}.pth", Path(__file__).parent/"skin_disease_model.pth")
    print(f"skin_disease_model.pth = {best_single} ({results[best_single]['accuracy']}%)")
    sys.stdout.flush()

    print("\n" + "="*60 + "\nFINAL RESULTS")
    for n,r in results.items():
        print(f"  {n:<25}: {r['accuracy']:.2f}%  F1={r['f1_score']:.2f}%")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
