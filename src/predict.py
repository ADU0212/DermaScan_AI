import sys
import json
import argparse
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models

ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / "weights"
CONFIGS_DIR = ROOT_DIR / "configs"

MODEL_PATH = WEIGHTS_DIR / "skin_disease_model.pth" if (WEIGHTS_DIR / "skin_disease_model.pth").exists() else (ROOT_DIR / "skin_disease_model.pth")
CLASSES_PATH = CONFIGS_DIR / "classes.json" if (CONFIGS_DIR / "classes.json").exists() else (ROOT_DIR / "classes.json")

try:
    from .models import get_resnet18, get_mobilenet_v3, get_efficientnet_b0
except ImportError:
    from models import get_resnet18, get_mobilenet_v3, get_efficientnet_b0


DISEASE_INFO = {
    "Acne_and_Rosacea": {
        "title": "Acne / Rosacea",
        "category": "Inflammatory Condition",
        "risk": "Low Risk",
        "description": "Common skin condition causing pimples, pustules, redness, and inflamed oil glands."
    },
    "Viral_Warts_Herpes": {
        "title": "Viral Warts / Herpes",
        "category": "Viral Infection",
        "risk": "Low-Moderate Risk",
        "description": "Skin eruption caused by viral infection (such as HPV warts, Molluscum, or Herpes virus)."
    },
    "Ringworm_Fungal": {
        "title": "Ringworm (Tinea)",
        "category": "Fungal Infection",
        "risk": "Low-Moderate Risk",
        "description": "Superficial fungal infection causing circular, itchy, red scaly rashes."
    },
    "Scalp_Infections": {
        "title": "Scalp Dermatitis / Folliculitis",
        "category": "Scalp Infection / Eczema",
        "risk": "Low Risk",
        "description": "Inflammation or bacterial/fungal irritation affecting the scalp and hair follicles."
    },
    "Lupus_Disease": {
        "title": "Cutaneous Lupus",
        "category": "Autoimmune Condition",
        "risk": "Moderate-High Risk",
        "description": "Autoimmune disease causing photosensitive rash (malar/butterfly rash or discoid lesions)."
    },
    "Melanoma_Cancer": {
        "title": "Melanoma Skin Cancer",
        "category": "Malignant Skin Cancer",
        "risk": "HIGH RISK (Malignant)",
        "description": "Serious skin malignancy originating in pigment-producing cells. Requires urgent oncology biopsy."
    },
    "Nevus_Mole": {
        "title": "Benign Nevus (Mole)",
        "category": "Harmless Growth",
        "risk": "Benign (Safe)",
        "description": "Common non-cancerous skin mole. Normal skin pigmentation growth."
    },
    "Healthy_Skin": {
        "title": "Healthy Normal Skin",
        "category": "Normal",
        "risk": "None",
        "description": "Clear skin with no signs of active lesion, rash, or fungal/bacterial infection."
    }
}

def load_model(device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run train_model.py first!")
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"Classes file not found at {CLASSES_PATH}.")
        
    with open(CLASSES_PATH, "r") as f:
        classes = json.load(f)
        
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    num_classes = len(classes)
    if "layer4.1.conv2.weight" in state_dict or "fc.1.weight" in state_dict:
        model = get_resnet18(num_classes)
    elif any("features." in k for k in state_dict):
        model = get_efficientnet_b0(num_classes)
    else:
        model = get_mobilenet_v3(num_classes)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, classes

def predict_image(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(device)
    
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found at: {img_path}")
        
    img = Image.open(img_path).convert("RGB")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        
    top_prob, top_idx = torch.topk(probs, k=len(classes))
    
    predicted_class = classes[top_idx[0].item()]
    confidence = top_prob[0].item() * 100.0
    info = DISEASE_INFO.get(predicted_class, {
        "title": predicted_class,
        "category": "Unknown",
        "risk": "Consult Doctor",
        "description": "Skin condition detected."
    })
    
    print("=" * 65)
    print("           AI SKIN DISEASE DETECTION REPORT")
    print("=" * 65)
    print(f"Input Image : {img_path.name}")
    print(f"Diagnosis   : {info['title']}")
    print(f"Category    : {info['category']}")
    print(f"Risk Level  : {info['risk']}")
    print(f"Confidence  : {confidence:.2f}%")
    print(f"Description : {info['description']}")
    print("-" * 65)
    print("Top Diagnosis Probabilities:")
    for idx, prob in zip(top_idx[:5], top_prob[:5]):
        c_name = classes[idx.item()]
        display_name = DISEASE_INFO.get(c_name, {}).get("title", c_name)
        bar = "#" * int(prob.item() * 25)
        print(f"  {display_name:<28} : {prob.item() * 100.0:5.2f}%  [{bar:<25}]")
    print("=" * 65)
    
    return {
        "prediction": predicted_class,
        "title": info["title"],
        "confidence": confidence,
        "risk": info["risk"],
        "probabilities": {classes[i.item()]: p.item() for i, p in zip(top_idx, top_prob)}
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Disease Skin Classifier")
    parser.add_argument("--image", type=str, help="Path to input skin image file")
    args = parser.parse_args()
    
    if args.image:
        predict_image(args.image)
    else:
        # Default test on an acne photo
        sample_path = Path(__file__).parent / "images" / "multi_disease_dataset" / "Acne_and_Rosacea" / "Acne_and_Rosacea_1.jpg"
        if sample_path.exists():
            print(f"No image passed. Running demo test on sample: {sample_path.name}\n")
            predict_image(sample_path)
        else:
            print("Usage: python predict.py --image path/to/skin_image.jpg")
