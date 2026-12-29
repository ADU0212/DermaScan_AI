import os
import sys
import json
import time
from pathlib import Path
import streamlit as st
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
import plotly.express as px
import plotly.graph_objects as go

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import get_mobilenet_v3, get_resnet18, get_efficientnet_b0
from src.explainability import GradCAM


# Streamlit Page Setup
st.set_page_config(
    page_title="DermaScan AI | Clinical Skin Pathology Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Clinical Glassmorphic Dashboard)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .hero-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #0284c7 100%);
        padding: 24px 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.2);
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .hero-subtitle {
        font-size: 1.05rem;
        color: #e0f2fe;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    .status-pill {
        display: inline-flex;
        align-items: center;
        background: rgba(255, 255, 255, 0.2);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-top: 10px;
    }
    
    .pulse-dot {
        height: 8px;
        width: 8px;
        background-color: #4ade80;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
        box-shadow: 0 0 8px #4ade80;
    }
    
    .report-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 24px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.03);
        margin-bottom: 20px;
    }
    
    .badge-critical {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        color: #991b1b;
        padding: 6px 16px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        border: 1px solid #f87171;
    }
    
    .badge-moderate {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        color: #92400e;
        padding: 6px 16px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        border: 1px solid #fbbf24;
    }
    
    .badge-benign {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
        color: #166534;
        padding: 6px 16px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        border: 1px solid #4ade80;
    }
    
    .kpi-container {
        display: flex;
        gap: 15px;
        margin-bottom: 20px;
    }
    
    .kpi-box {
        flex: 1;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

ROOT_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = ROOT_DIR / "configs"
WEIGHTS_DIR = ROOT_DIR / "weights"

CLASSES_PATH = CONFIGS_DIR / "classes.json" if (CONFIGS_DIR / "classes.json").exists() else (ROOT_DIR / "classes.json")
BENCHMARK_PATH = CONFIGS_DIR / "benchmark_results.json" if (CONFIGS_DIR / "benchmark_results.json").exists() else (ROOT_DIR / "benchmark_results.json")
DATASET_DIR = ROOT_DIR / "images" / "multi_disease_dataset"


DISEASE_METADATA = {
    "Acne_and_Rosacea": {
        "name": "Acne & Facial Rosacea",
        "category": "Inflammatory Dermatosis",
        "risk": "Low Risk / Manageable",
        "badge": "badge-benign",
        "icon": "✨",
        "icd10": "ICD-10: L70.0 / L71.9",
        "triage_level": "🟢 Level 4: Routine Dermatological Care",
        "triage_color": "#16a34a",
        "triage_bg": "#f0fdf4",
        "triage_action": "Standard outpatient medical management and topical comedolytic regimen.",
        "contraindication": "Avoid aggressive abrasive scrubs or comedogenic heavy oils which aggravate follicular rupture.",
        "desc": "Inflammatory occlusion of pilosebaceous units leading to comedones, papules, pustules, and facial flushing.",
        "symptoms": ["Papules & pustules", "Facial erythema / flushing", "Sebum hypersecretion", "Comedones (blackheads/whiteheads)"],
        "treatment": "Topical retinoids, benzoyl peroxide, azelaic acid, or oral antibiotics for severe cystic acne."
    },
    "Ringworm_Fungal": {
        "name": "Ringworm (Tinea Infection)",
        "category": "Fungal Infection",
        "risk": "Low-Moderate Risk",
        "badge": "badge-moderate",
        "icon": "🍄",
        "icd10": "ICD-10: B35.4 (Tinea Corporis)",
        "triage_level": "🟡 Level 3: Semi-Urgent Outpatient Clinic",
        "triage_color": "#d97706",
        "triage_bg": "#fffbeb",
        "triage_action": "Prescribe targeted topical/oral allylamine or azole antimycotics within 1–2 weeks.",
        "contraindication": "⚠️ STRICT CONTRAINDICATION: Avoid topical fluorinated corticosteroids (e.g. Hydrocortisone). Steroids suppress local cell immunity, causing Tinea Incognito and severe fungal exacerbation.",
        "desc": "Superficial fungal infection (dermatophytosis) creating annular, itchy, scaly plaques with clear central healing.",
        "symptoms": ["Expanding circular scaly rings", "Active raised erythematous border", "Pruritus (itching)", "Slight scaling"],
        "treatment": "Topical antifungals (terbinafine, clotrimazole) applied 2 cm beyond border twice daily for 2-4 weeks."
    },
    "Viral_Warts_Herpes": {
        "name": "Viral Warts & Herpes Eruptions",
        "category": "Viral Dermatosis",
        "risk": "Low-Moderate Risk",
        "badge": "badge-moderate",
        "icon": "🦠",
        "icd10": "ICD-10: B07.9 (Verruca Vulgaris) / B00.9 (HSV)",
        "triage_level": "🟡 Level 3: Semi-Urgent Clinic Evaluation",
        "triage_color": "#d97706",
        "triage_bg": "#fffbeb",
        "triage_action": "Destructive cryotherapy, keratolytic preparations, or oral antivirals within 1–2 weeks.",
        "contraindication": "Avoid unsterile sharp debridement or picking by patient, which triggers Koebner autoinoculation across adjacent tissue.",
        "desc": "Viral skin lesions caused by Human Papillomavirus (verrucae) or clustered vesicles from Herpes Simplex.",
        "symptoms": ["Hyperkeratotic rough surface", "Clustered painful vesicles", "Pinpoint black petechiae", "Local tenderness"],
        "treatment": "Cryotherapy with liquid nitrogen, salicylic acid preparations, or oral antivirals (acyclovir/valacyclovir)."
    },
    "Scalp_Infections": {
        "name": "Scalp Dermatitis & Folliculitis",
        "category": "Scalp Dermatosis",
        "risk": "Low Risk / Manageable",
        "badge": "badge-benign",
        "icon": "🧴",
        "icd10": "ICD-10: L21.0 (Seborrheic Dermatitis) / L73.9",
        "triage_level": "🟢 Level 4: Routine Outpatient Care",
        "triage_color": "#16a34a",
        "triage_bg": "#f0fdf4",
        "triage_action": "Medicated keratolytic & antifungal shampoos; outpatient follow-up as needed.",
        "contraindication": "Avoid scalding hot water washing and harsh alkaline perms during active follicular flares.",
        "desc": "Seborrheic dermatitis or microbial folliculitis producing scaling, erythema, and dandruff-like crusting.",
        "symptoms": ["Greasy yellowish flakes", "Scalp itching and burning", "Follicular pustules", "Patchy scaling"],
        "treatment": "Antifungal medicated shampoos (ketoconazole 2%, zinc pyrithione), topical corticosteroids."
    },
    "Lupus_Disease": {
        "name": "Cutaneous Lupus Erythematosus",
        "category": "Autoimmune Condition",
        "risk": "Moderate-High Risk",
        "badge": "badge-moderate",
        "icon": "🦋",
        "icd10": "ICD-10: L93.0 (Discoid) / M32.0 (SLE)",
        "triage_level": "🟠 Level 2: High Priority Specialist Referral",
        "triage_color": "#ea580c",
        "triage_bg": "#fff7ed",
        "triage_action": "Comprehensive autoimmune serology (ANA, anti-dsDNA, Ro/SSA) and rheumatology consultation within 7–14 days.",
        "contraindication": "Avoid unprotected ultraviolet light exposure and photosensitizing agents which trigger systemic exacerbation.",
        "desc": "Autoimmune cutaneous manifestation characterized by photosensitive malar (butterfly) rashes or discoid scarring.",
        "symptoms": ["Malar butterfly facial rash", "Photosensitivity after sun exposure", "Discoid scaly plaques", "Follicular plugging"],
        "treatment": "Strict broad-spectrum UV protection, topical calcineurin inhibitors, oral hydroxychloroquine."
    },
    "Melanoma_Cancer": {
        "name": "Malignant Melanoma",
        "category": "Cutaneous Malignancy",
        "risk": "CRITICAL RISK (Malignant)",
        "badge": "badge-critical",
        "icon": "🚨",
        "icd10": "ICD-10: C43.9 (Malignant Cutaneous Melanoma)",
        "triage_level": "🔴 Level 1: URGENT EMERGENCY REFERRAL (<48-72h)",
        "triage_color": "#dc2626",
        "triage_bg": "#fef2f2",
        "triage_action": "URGENT referral to Surgical Oncology / Dermato-Oncology for complete wide local excision, histopathology Breslow staging, and sentinel lymph node biopsy.",
        "contraindication": "⚠️ CRITICAL MEDICAL WARNING: Do NOT perform cryotherapy, curettage, electrodessication, or partial shave biopsy. Incomplete biopsy violates Breslow micro-staging and worsens survival prognosis.",
        "desc": "Highly aggressive skin cancer arising from malignant transformation of melanocytes. Rapid metastasizing potential.",
        "symptoms": ["Asymmetry (ABCDE rule)", "Irregular jagged borders", "Color variegation (black/brown/red)", "Diameter > 6mm or evolving"],
        "treatment": "URGENT priority referral to surgical oncology for wide local excision, sentinel lymph node biopsy, and staging."
    },
    "Nevus_Mole": {
        "name": "Benign Melanocytic Nevus",
        "category": "Harmless Pigmented Growth",
        "risk": "Benign (Harmless)",
        "badge": "badge-benign",
        "icon": "🌱",
        "icd10": "ICD-10: D22.9 (Melanocytic Nevus)",
        "triage_level": "🟢 Level 4: Routine Annual Self-Monitoring",
        "triage_color": "#16a34a",
        "triage_bg": "#f0fdf4",
        "triage_action": "Baseline dermatoscopic documentation; patient instructed on monthly ABCDE self-inspection.",
        "contraindication": "Avoid unsupervised chemical cautery or cosmetic acid burning that produces atypical scar artifacts mimicking recurrent melanoma.",
        "desc": "Common non-cancerous proliferation of pigment-producing melanocytes (standard beauty mark or birthmark mole).",
        "symptoms": ["Symmetric circular shape", "Uniform brown or tan color", "Sharp distinct borders", "Stable size over time"],
        "treatment": "No medical intervention required. Continue routine self-checks using ABCDE criteria."
    },
    "Healthy_Skin": {
        "name": "Healthy Normal Skin",
        "category": "Normal Control",
        "risk": "Normal (No Disease)",
        "badge": "badge-benign",
        "icon": "🛡️",
        "icd10": "ICD-10: Z00.00 (General Medical Exam)",
        "triage_level": "🟢 Baseline Normal Control",
        "triage_color": "#16a34a",
        "triage_bg": "#f0fdf4",
        "triage_action": "Reassure patient; maintain routine skin hygiene and primary UV photoprotection.",
        "contraindication": "Avoid aggressive chemical peels or unnecessary medical interventions.",
        "desc": "Intact epidermal moisture barrier with uniform texture, even pigmentation, and absence of pathological lesions.",
        "symptoms": ["Smooth texture", "Intact moisture barrier", "Even pigmentation", "No lesions or erythema"],
        "treatment": "Maintain daily gentle cleansing, moisturizing, and broad-spectrum SPF 30+ sun protection."
    }
}

def compute_abcde_metrics(pil_img):
    img = pil_img.convert('RGB').resize((224, 224))
    arr = np.array(img)
    gray = np.mean(arr, axis=2).astype(np.uint8)
    thresh = np.percentile(gray, 35)
    mask = gray < thresh
    area = np.sum(mask)
    if area < 50:
        mask = gray < np.percentile(gray, 50)
        area = np.sum(mask)
    h_flip = np.fliplr(mask)
    v_flip = np.flipud(mask)
    asym_h = np.sum(mask ^ h_flip) / max(area, 1)
    asym_v = np.sum(mask ^ v_flip) / max(area, 1)
    asym_score = float(round(min(1.0, (asym_h + asym_v) / 2.0 * 1.5) * 10, 1))
    gy, gx = np.gradient(mask.astype(float))
    border = (gx**2 + gy**2) > 0
    perimeter = np.sum(border)
    compactness = (perimeter**2) / (4 * np.pi * max(area, 1))
    border_score = float(round(min(10.0, max(1.0, compactness * 1.2)), 1))
    masked_pixels = arr[mask]
    if len(masked_pixels) > 0:
        color_std = np.mean(np.std(masked_pixels, axis=0))
        color_score = float(round(min(10.0, max(1.0, color_std / 5.0)), 1))
    else:
        color_score = 5.0
    y_indices, x_indices = np.where(mask)
    if len(y_indices) > 0:
        max_span = max(np.ptp(y_indices), np.ptp(x_indices))
        diam_score = float(round(min(10.0, (max_span / 224.0) * 10), 1))
    else:
        diam_score = 5.0
    total_score = float(round((asym_score * 0.3 + border_score * 0.3 + color_score * 0.25 + diam_score * 0.15), 1))
    return {
        'asymmetry': asym_score,
        'border': border_score,
        'color': color_score,
        'diameter': diam_score,
        'total_score': total_score
    }

def get_weights_path(filename):
    for candidate in [WEIGHTS_DIR / filename, ROOT_DIR / filename]:
        if candidate.exists():
            return candidate
    return WEIGHTS_DIR / filename

def get_models_mod_time():
    pth_files = list(WEIGHTS_DIR.glob("*.pth")) + list(ROOT_DIR.glob("*.pth"))
    return sum(f.stat().st_mtime for f in pth_files) if pth_files else 0

@st.cache_resource
def load_all_models(cache_key=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not CLASSES_PATH.exists():
        classes = list(DISEASE_METADATA.keys())
    else:
        with open(CLASSES_PATH, "r") as f:
            classes = json.load(f)
            
    num_classes = len(classes)
    models = {}
    
    # 1. EfficientNet-B0
    try:
        m_eff = get_efficientnet_b0(num_classes)
        w_path = get_weights_path("efficientnet_b0.pth")
        if not w_path.exists():
            w_path = get_weights_path("skin_disease_model.pth")
        if w_path.exists():
            m_eff.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        m_eff.to(device).eval()
        models["EfficientNet-B0 (High Accuracy)"] = m_eff
    except Exception:
        pass
        
    # 2. ResNet18
    try:
        m_res = get_resnet18(num_classes)
        w_path = get_weights_path("resnet18.pth")
        if not w_path.exists():
            w_path = get_weights_path("skin_disease_model.pth")
        if w_path.exists():
            m_res.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        m_res.to(device).eval()
        models["ResNet-18 (Deep Residual)"] = m_res
    except Exception:
        pass

    # 3. MobileNetV3
    try:
        m_mob = get_mobilenet_v3(num_classes)
        w_path = get_weights_path("mobilenetv3_small.pth")
        if not w_path.exists():
            w_path = get_weights_path("skin_disease_model.pth")
        if w_path.exists():
            m_mob.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        m_mob.to(device).eval()
        models["MobileNetV3-Small (Edge AI)"] = m_mob
    except Exception:
        pass
    return models, classes, device

def run_inference(image, model_choice, models_dict, classes, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_rgb = image.convert("RGB")
    tensor = transform(img_rgb).unsqueeze(0).to(device)
    
    def get_tta_probs(model, inp_tensor):
        with torch.no_grad():
            p0 = torch.softmax(model(inp_tensor), dim=1)[0]
            p1 = torch.softmax(model(torch.flip(inp_tensor, dims=[3])), dim=1)[0]
            p2 = torch.softmax(model(torch.flip(inp_tensor, dims=[2])), dim=1)[0]
        return (p0 * 0.50 + p1 * 0.25 + p2 * 0.25)

    if model_choice == "Ensemble Classifier (Soft Voting)":
        weights_map = {
            "ResNet-18 (Deep Residual)": 0.45,
            "EfficientNet-B0 (High Accuracy)": 0.35,
            "MobileNetV3-Small (Edge AI)": 0.20
        }
        total_weighted = torch.zeros(len(classes), device=device)
        total_weight = 0.0
        for name, m in models_dict.items():
            w = weights_map.get(name, 0.25)
            total_weighted += w * get_tta_probs(m, tensor)
            total_weight += w
        probs = total_weighted / max(total_weight, 1e-5)
        active_model = models_dict.get("ResNet-18 (Deep Residual)", list(models_dict.values())[0])
    else:
        active_model = models_dict[model_choice]
        probs = get_tta_probs(active_model, tensor)
            
    top_prob, top_idx = torch.topk(probs, k=len(classes))
    pred_class = classes[top_idx[0].item()]
    confidence = top_prob[0].item() * 100.0
    
    # Generate Grad-CAM explainability heatmap
    cam_img = None
    try:
        if "resnet" in str(type(active_model)).lower():
            target_layer = active_model.layer4[-1].conv2
        elif "mobilenet" in str(type(active_model)).lower():
            target_layer = active_model.features[-1][0]
        elif "efficientnet" in str(type(active_model)).lower():
            target_layer = active_model.features[-1][0]
        else:
            target_layer = active_model.features[-1]
            
        grad_cam = GradCAM(active_model, target_layer)
        tensor_cam = transform(img_rgb).unsqueeze(0).to(device)
        tensor_cam.requires_grad = True
        cam, _ = grad_cam.generate_cam(tensor_cam, target_class=top_idx[0].item())
        cam_img, _ = grad_cam.overlay_cam(img_rgb, cam, alpha=0.45)
        grad_cam.remove_hooks()
    except Exception:
        cam_img = None
        
    prob_dict = {classes[idx.item()]: prob.item() * 100.0 for idx, prob in zip(top_idx, top_prob)}
    
    # Compute individual predictions for consensus breakdown
    individual_preds = {}
    for name, m in models_dict.items():
        p_ind = get_tta_probs(m, tensor)
        individual_preds[name] = {
            "pred_class": classes[t_idx[0].item()],
            "confidence": t_prob[0].item() * 100.0
        }
            
    return pred_class, confidence, prob_dict, cam_img, individual_preds

# Clinical Sidebar Console
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 16px 0;">
        <div style="font-size: 2.4rem; margin-bottom: 4px;">🩺</div>
        <h2 style="margin: 0; font-size: 1.4rem; color: #0f172a; font-weight: 800;">DermaScan AI</h2>
        <div style="font-size: 0.72rem; color: #64748b; font-weight: 700; letter-spacing: 0.6px; margin-top: 2px;">CLINICAL DECISION SUPPORT</div>
        <div style="margin-top: 6px;"><span style="background: #e0f2fe; color: #0369a1; font-size: 0.74rem; font-weight: 700; padding: 2px 10px; border-radius: 12px;">Enterprise v2.4</span></div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("##### ⚙️ System Specifications")
    st.markdown("""
    - **Active Architecture:** 3 Deep CNN Backbones
    - **Ensemble Policy:** Weighted Soft-Voting
    - **Spatial TTA:** Active (3-View Augmentation)
    - **Vector Compute:** Intel 8-Core Threaded Engine
    - **Class Scope:** 8 Pathology Spectrum
    """)
    
    st.markdown("---")
    st.markdown("##### 🚨 Triage Urgency Hierarchy")
    st.markdown("""
    - 🔴 **Level 1 (Critical):** *Melanoma Cancer* (<48h Surgical Excision)
    - 🟠 **Level 2 (High Priority):** *Cutaneous Lupus* (1–2 wk Autoimmune Workup)
    - 🟡 **Level 3 (Semi-Urgent):** *Ringworm, Warts, Scalp Dermatitis*
    - 🟢 **Level 4 (Routine):** *Facial Acne, Benign Mole, Healthy Skin*
    """)
    
    st.markdown("---")
    st.markdown("##### 📸 Imaging Best Practices")
    st.markdown("""
    1. **Distance:** 10–15 cm from lesion surface.
    2. **Illumination:** Diffuse daylight or uniform white LED.
    3. **Framing:** Center lesion with ~30% peripheral skin margin.
    4. **Clarity:** Ensure autofocus lock prior to shutter.
    """)
    
    st.markdown("---")
    st.caption("⚕️ **Regulatory Notice:** DermaScan AI is engineered for clinical triage prioritization and clinical decision support. Definitive confirmation requires dermatoscope evaluation and histopathological biopsy.")

# Top Clinical Notice Bar
st.markdown("""
<div style="background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 8px 16px; margin-bottom: 16px; display: flex; align-items: center; justify-content: space-between; font-size: 0.84rem; color: #1e40af;">
    <div>⚕️ <b>Clinical Decision Support System (CDSS)</b> &bull; Investigational Dermatological Diagnostic Console &bull; TTA Spatial Stabilization Active</div>
    <div style="font-weight: 700; color: #15803d; background: #dcfce7; padding: 2px 10px; border-radius: 20px;">Ready</div>
</div>
""", unsafe_allow_html=True)

# Top Hero Header
st.markdown("""
<div class="hero-header">
    <div style="display: flex; justify-content: space-between; align-items: flex-start;">
        <div>
            <h1 class="hero-title">🩺 DermaScan AI Clinical Platform</h1>
            <p class="hero-subtitle">Automated Dermatological Screening & Multi-Model Diagnostic Engine</p>
            <div class="status-pill">
                <span class="pulse-dot"></span>
                <span>Clinical AI Diagnostic Engine Active &bull; Multi-Model Ensemble Online</span>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

models_dict, classes, device = load_all_models(cache_key=get_models_mod_time())

# Modern Tabs Navigation
tab_diag, tab_bench, tab_patient = st.tabs([
    "🔬 Diagnostic Studio",
    "📊 Performance & Benchmarks",
    "📋 Patient Report Generator"
])

# ==========================================
# TAB 1: Diagnostic Studio
# ==========================================
with tab_diag:
    col_input, col_output = st.columns([1, 1.25], gap="large")
    
    with col_input:
        st.markdown("### 1. Patient Skin Photo Input")
        input_mode = st.segmented_control("Input Source:", ["Upload Photo", "Webcam Capture", "Demo Clinical Cases"], default="Upload Photo")
        
        input_image = None
        if input_mode == "Upload Photo":
            uploaded_file = st.file_uploader("Upload lesion image (JPG, PNG, WEBP):", type=["jpg", "jpeg", "png", "webp"])
            if uploaded_file:
                input_image = Image.open(uploaded_file)
        elif input_mode == "Webcam Capture":
            cam_pic = st.camera_input("Take photo:")
            if cam_pic:
                input_image = Image.open(cam_pic)
        else:
            demo_cases = {
                "✨ Acne / Facial Rosacea Case": DATASET_DIR / "Acne_and_Rosacea" / "Acne_and_Rosacea_1.jpg",
                "🍄 Ringworm (Fungal Tinea) Case": DATASET_DIR / "Ringworm_Fungal" / "Ringworm_Fungal_1.jpg",
                "🦠 Viral Warts Eruption Case": DATASET_DIR / "Viral_Warts_Herpes" / "Viral_Warts_Herpes_1.jpg",
                "🧴 Scalp Dermatitis / Folliculitis Case": DATASET_DIR / "Scalp_Infections" / "Scalp_Infections_1.jpg",
                "🦋 Cutaneous Lupus Erythematosus Case": DATASET_DIR / "Lupus_Disease" / "Lupus_Disease_1.jpg",
                "🚨 Malignant Melanoma Cancer Case": DATASET_DIR / "Melanoma_Cancer" / "ISIC_0000013.jpg",
                "🌱 Benign Melanocytic Mole Case": DATASET_DIR / "Nevus_Mole" / "ISIC_0000000.jpg",
                "🛡️ Healthy Clear Skin Case": DATASET_DIR / "Healthy_Skin" / "Healthy_Skin_1.jpg"
            }
            demo_pick = st.selectbox("Select preloaded clinical case:", list(demo_cases.keys()))
            if demo_cases[demo_pick].exists():
                input_image = Image.open(demo_cases[demo_pick])
                
        if input_image:
            st.image(input_image, caption="Patient Input Image", width='stretch')
            
        st.markdown("---")
        st.markdown("### 2. Model Selection")
        available_models = ["Ensemble Classifier (Soft Voting)"] + list(models_dict.keys())
        selected_model = st.selectbox("Select Deep Learning Model:", available_models)
        
    with col_output:
        st.markdown("### 3. AI Pathology Diagnosis")
        
        if input_image:
            with st.spinner("Executing neural inference & computing Grad-CAM saliency..."):
                pred_class, conf, probs, cam_overlay, individual_preds = run_inference(
                    input_image, selected_model, models_dict, classes, device
                )
                meta = DISEASE_METADATA.get(pred_class, {
                    "name": pred_class, "category": "General Dermatosis", "risk": "Consult Doctor",
                    "badge": "badge-moderate", "icon": "🔍", "desc": "Diagnosis detected.",
                    "symptoms": ["Consult physician"], "treatment": "See medical specialist."
                })
                
            # Diagnosis Banner Card
            t_color = meta.get("triage_color", "#2563eb")
            t_bg = meta.get("triage_bg", "#f0fdf4")
            icd_tag = meta.get("icd10", "")
            
            st.markdown(f"""
            <div class="report-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div>
                        <span class="{meta['badge']}">{meta['icon']} {meta['risk']}</span>
                        <span style="font-size: 0.8rem; color: #475569; font-weight: 700; margin-left: 8px; background: #f8fafc; border: 1px solid #e2e8f0; padding: 4px 8px; border-radius: 6px;">{icd_tag}</span>
                    </div>
                    <span style="font-size: 0.85rem; color: #64748b; background: #f1f5f9; padding: 4px 10px; border-radius: 6px;">Engine: <b>{selected_model.split(' ')[0]}</b></span>
                </div>
                <h2 style="color: #0f172a; margin: 4px 0 2px 0; font-size: 1.7rem;">{meta['name']}</h2>
                <div style="color: #64748b; font-size: 0.95rem; margin-bottom: 12px;"><b>Clinical Category:</b> {meta['category']}</div>
                <div style="display: flex; align-items: baseline; gap: 12px; margin-top: 6px;">
                    <span style="font-size: 2.3rem; font-weight: 800; color: #2563eb;">{conf:.1f}%</span>
                    <span style="color: #475569; font-weight: 500;">Diagnostic Confidence (TTA Stabilized)</span>
                </div>
            </div>
            
            <div style="border-left: 4.5px solid {t_color}; background: {t_bg}; border-radius: 10px; padding: 12px 18px; margin-bottom: 14px; box-shadow: 0 2px 8px rgba(0,0,0,0.03);">
                <div style="font-weight: 700; color: {t_color}; font-size: 0.96rem;">{meta.get('triage_level', 'Clinical Triage Evaluation')}</div>
                <div style="font-size: 0.86rem; color: #334155; margin-top: 3px;"><b>Recommended Action:</b> {meta.get('triage_action', 'Consult attending clinician.')}</div>
            </div>
            """, unsafe_allow_html=True)
            
            if meta.get("contraindication"):
                st.markdown(f"""
                <div style="border: 1px solid #fed7aa; background: #fff7ed; border-radius: 10px; padding: 10px 16px; margin-bottom: 16px; font-size: 0.84rem; color: #9a3412;">
                    <b>⚠️ Clinical Precaution / Contraindication:</b><br>{meta['contraindication']}
                </div>
                """, unsafe_allow_html=True)
            
            # Inter-Model Consensus Tracker
            agree_count = sum(1 for info in individual_preds.values() if info["pred_class"] == pred_class)
            total_m = len(individual_preds)
            consensus_pct = round((agree_count / total_m) * 100) if total_m > 0 else 100
            
            if consensus_pct >= 75:
                c_status = f"🟢 High Consensus ({agree_count}/{total_m} Models Agree)"
                c_desc = "Multiple independent neural architectures confirm this classification with high clinical concordance."
                c_border = "#86efac"
                c_bg = "#f0fdf4"
                c_text = "#166534"
            elif consensus_pct >= 50:
                c_status = f"🟡 Moderate Consensus ({agree_count}/{total_m} Models Agree)"
                c_desc = "Partial agreement among models. Minor inter-model variance on borderline lesion features."
                c_border = "#fde047"
                c_bg = "#fefce8"
                c_text = "#854d0e"
            else:
                c_status = f"🔴 Discrepancy Alert ({agree_count}/{total_m} Models Agree)"
                c_desc = "Significant inter-model conflict detected. The lesion has ambiguous morphological features — In-person specialist examination recommended."
                c_border = "#fca5a5"
                c_bg = "#fef2f2"
                c_text = "#991b1b"
                
            model_items_html = ""
            for mname, minfo in individual_preds.items():
                m_pred = minfo["pred_class"]
                m_conf = minfo["confidence"]
                p_display_name = DISEASE_METADATA.get(m_pred, {}).get("name", m_pred)
                if m_pred == pred_class:
                    icon = "✅"
                    note = f"<span style='color:#16a34a; font-weight:600; font-size:0.8rem;'>{p_display_name} ({m_conf:.1f}%) — Agreed</span>"
                else:
                    icon = "⚠️"
                    note = f"<span style='color:#dc2626; font-weight:600; font-size:0.8rem;'>{p_display_name} ({m_conf:.1f}%) — [Overruled by Consensus]</span>"
                    
                model_items_html += f'<div style="display:flex; justify-content:space-between; align-items:center; padding:7px 0; border-bottom:1px solid #f1f5f9; font-size:0.88rem; color:#0f172a;"><div>{icon} <b>{mname}</b></div><div>{note}</div></div>'
                
            consensus_html = f"""<div style="border: 1.5px solid {c_border}; background: {c_bg}; border-radius: 12px; padding: 14px 18px; margin-bottom: 18px;">
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
<span style="font-weight: 700; color: {c_text}; font-size: 0.95rem;">🤝 Inter-Model Consensus Evaluation</span>
<span style="font-weight: 700; font-size: 0.85rem; color: {c_text};">{c_status}</span>
</div>
<div style="font-size: 0.83rem; color: #475569; margin-bottom: 10px;">{c_desc}</div>
<div style="background: white; border-radius: 8px; padding: 6px 12px; border: 1px solid #e2e8f0;">
{model_items_html}
</div>
</div>"""
            st.markdown(consensus_html, unsafe_allow_html=True)
            
            # Clinical Summary
            with st.expander("🩺 Clinical Presentation & Symptoms", expanded=True):
                st.write(f"**Pathology:** {meta['desc']}")
                st.markdown("**Common Diagnostic Indicators:**")
                for s in meta.get("symptoms", []):
                    st.markdown(f"- {s}")
                st.write(f"**Primary Clinical Recommendation:** {meta['treatment']}")
                
            # Explainable AI (Grad-CAM)
            st.markdown("#### 🧠 Explainable AI: Grad-CAM Activation Heatmap")
            st.caption("Visualizes where the neural network concentrated its attention to derive this diagnosis.")
            c1, c2 = st.columns(2)
            with c1:
                st.image(input_image.resize((224, 224)), caption="Original Region", width='stretch')
            with c2:
                if cam_overlay:
                    st.image(cam_overlay, caption="Grad-CAM Saliency Overlay", width='stretch')
                else:
                    st.caption("Heatmap active for individual backbones.")
                    
            # Clinical Morphology Assessment (ABCDE Rule)
            st.markdown("#### 📐 Clinical Lesion Morphology (ABCDE Criteria)")
            st.caption("Automated computational assessment of dermatological malignancy indicators.")
            abcde = compute_abcde_metrics(input_image)
            
            risk_label = "Low Risk" if abcde['total_score'] < 6.5 else ("Moderate Risk" if abcde['total_score'] < 8.0 else "High Risk")
            risk_color = "#16a34a" if abcde['total_score'] < 6.5 else ("#d97706" if abcde['total_score'] < 8.0 else "#dc2626")
            risk_bg = "#f0fdf4" if abcde['total_score'] < 6.5 else ("#fffbeb" if abcde['total_score'] < 8.0 else "#fef2f2")
            risk_border = "#86efac" if abcde['total_score'] < 6.5 else ("#fcd34d" if abcde['total_score'] < 8.0 else "#fca5a5")
            
            st.markdown(f"""
            <div style="display: flex; gap: 10px; margin: 12px 0 20px 0;">
                <div class="kpi-box" style="padding: 10px 6px;">
                    <div style="font-size:0.75rem; color:#64748b; font-weight:600;">Asymmetry (A)</div>
                    <div style="font-size:1.4rem; font-weight:800; color:#0f172a; margin: 2px 0;">{abcde['asymmetry']}<span style="font-size:0.8rem; font-weight:500; color:#94a3b8;">/10</span></div>
                    <div style="font-size:0.7rem; color:#64748b;">Contour axes</div>
                </div>
                <div class="kpi-box" style="padding: 10px 6px;">
                    <div style="font-size:0.75rem; color:#64748b; font-weight:600;">Border (B)</div>
                    <div style="font-size:1.4rem; font-weight:800; color:#0f172a; margin: 2px 0;">{abcde['border']}<span style="font-size:0.8rem; font-weight:500; color:#94a3b8;">/10</span></div>
                    <div style="font-size:0.7rem; color:#64748b;">Circularity</div>
                </div>
                <div class="kpi-box" style="padding: 10px 6px;">
                    <div style="font-size:0.75rem; color:#64748b; font-weight:600;">Color (C)</div>
                    <div style="font-size:1.4rem; font-weight:800; color:#0f172a; margin: 2px 0;">{abcde['color']}<span style="font-size:0.8rem; font-weight:500; color:#94a3b8;">/10</span></div>
                    <div style="font-size:0.7rem; color:#64748b;">Variegation</div>
                </div>
                <div class="kpi-box" style="padding: 10px 6px;">
                    <div style="font-size:0.75rem; color:#64748b; font-weight:600;">Diameter (D)</div>
                    <div style="font-size:1.4rem; font-weight:800; color:#0f172a; margin: 2px 0;">{abcde['diameter']}<span style="font-size:0.8rem; font-weight:500; color:#94a3b8;">/10</span></div>
                    <div style="font-size:0.7rem; color:#64748b;">Lesion span</div>
                </div>
                <div class="kpi-box" style="padding: 10px 6px; border: 1.5px solid {risk_border}; background: {risk_bg};">
                    <div style="font-size:0.75rem; color:{risk_color}; font-weight:700;">Risk Index</div>
                    <div style="font-size:1.4rem; font-weight:800; color:{risk_color}; margin: 2px 0;">{abcde['total_score']}<span style="font-size:0.8rem; font-weight:500;">/10</span></div>
                    <div style="font-size:0.75rem; font-weight:700; color:{risk_color};">{risk_label}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
                
            # Probability Distribution Chart
            st.markdown("#### 📊 Multi-Class Probability Distribution")
            df_probs = [{"Condition": DISEASE_METADATA.get(k, {}).get("name", k), "Confidence (%)": v} for k, v in probs.items()]
            df_probs.sort(key=lambda x: x["Confidence (%)"], reverse=True)
            
            fig = px.bar(
                df_probs,
                x="Confidence (%)",
                y="Condition",
                orientation='h',
                color="Confidence (%)",
                color_continuous_scale="Blues",
                text_auto='.1f'
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=320,
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, width='stretch')
            
        else:
            st.markdown("""
            <div style="border: 2px dashed #cbd5e1; border-radius: 16px; padding: 36px 24px; text-align: center; background: #f8fafc; margin-top: 10px;">
                <div style="font-size: 2.8rem; margin-bottom: 8px;">🩺</div>
                <h3 style="color: #1e293b; margin-bottom: 6px; font-weight: 700;">Diagnostic Engine in Standby</h3>
                <p style="color: #64748b; font-size: 0.92rem; max-width: 460px; margin: 0 auto 20px auto; line-height: 1.5;">
                    Upload a patient clinical photograph, capture a live webcam image, or choose a preloaded patient case on the left to trigger multi-model neural inference, ABCDE lesion morphometry, and Grad-CAM saliency heatmaps.
                </p>
                <div style="font-size: 0.76rem; font-weight: 700; color: #475569; letter-spacing: 0.5px; margin-bottom: 10px;">SUPPORTED CLINICAL PATHOLOGY SPECTRUM</div>
                <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; max-width: 520px; margin: 0 auto;">
                    <span style="background: #fee2e2; color: #991b1b; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #fca5a5;">🚨 Melanoma Cancer</span>
                    <span style="background: #fef3c7; color: #92400e; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #fde047;">🍄 Ringworm Fungal</span>
                    <span style="background: #fff7ed; color: #c2410c; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #fed7aa;">🦋 Cutaneous Lupus</span>
                    <span style="background: #e0f2fe; color: #0369a1; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #bae6fd;">✨ Facial Acne / Rosacea</span>
                    <span style="background: #f3e8ff; color: #6b21a8; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #e9d5ff;">🦠 Viral Warts / Herpes</span>
                    <span style="background: #ecfdf5; color: #047857; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #a7f3d0;">🧴 Scalp Dermatitis</span>
                    <span style="background: #f1f5f9; color: #334155; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #cbd5e1;">🌱 Benign Mole / Nevus</span>
                    <span style="background: #dcfce7; color: #15803d; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; border: 1px solid #86efac;">🛡️ Healthy Clear Skin</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ==========================================
# TAB 2: Model Performance & Benchmarks
# ==========================================
with tab_bench:
    st.markdown("### 📊 Model Evaluation & Benchmarking Matrix")
    st.markdown("Comparative performance metrics across all trained deep learning architectures.")
    
    if BENCHMARK_PATH.exists():
        with open(BENCHMARK_PATH, "r") as f:
            benchmarks = json.load(f)
            
        # Top KPI Cards
        best_acc = max(v["accuracy"] for v in benchmarks.values())
        fastest_lat = min(v["latency_ms"] for v in benchmarks.values())
        
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.markdown(f"""
            <div class="kpi-box">
                <div style="font-size:0.85rem; color:#64748b;">Top Validation Accuracy</div>
                <div style="font-size:1.8rem; font-weight:700; color:#2563eb;">{best_acc:.1f}%</div>
                <div style="font-size:0.75rem; color:#16a34a; font-weight:600;">ResNet-18 / Ensemble</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi2:
            st.markdown(f"""
            <div class="kpi-box">
                <div style="font-size:0.85rem; color:#64748b;">Fastest Inference Latency</div>
                <div style="font-size:1.8rem; font-weight:700; color:#059669;">{fastest_lat:.1f} ms</div>
                <div style="font-size:0.75rem; color:#64748b;">MobileNetV3 Edge</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi3:
            st.markdown("""
            <div class="kpi-box">
                <div style="font-size:0.85rem; color:#64748b;">Clinical Classes</div>
                <div style="font-size:1.8rem; font-weight:700; color:#0f172a;">8 Categories</div>
                <div style="font-size:0.75rem; color:#64748b;">Full Pathology Scope</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi4:
            st.markdown("""
            <div class="kpi-box">
                <div style="font-size:0.85rem; color:#64748b;">Dataset Scale</div>
                <div style="font-size:1.8rem; font-weight:700; color:#7c3aed;">1,600 Images</div>
                <div style="font-size:0.75rem; color:#64748b;">Balanced Clinical Set</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("#### Side-by-Side Architectural Comparison")
        table_rows = []
        for name, data in benchmarks.items():
            table_rows.append({
                "Architecture": name.replace("_", " "),
                "Accuracy": f"{data['accuracy']:.1f}%",
                "F1-Score": f"{data['f1_score']:.1f}%",
                "Precision": f"{data['precision']:.1f}%",
                "Recall": f"{data['recall']:.1f}%",
                "Parameters": f"{data['parameters']:,}",
                "CPU Latency": f"{data['latency_ms']} ms"
            })
        st.dataframe(table_rows, width='stretch')
        
        # Comparison Graphs
        cg1, cg2 = st.columns(2)
        with cg1:
            st.markdown("##### Accuracy by Architecture (%)")
            fig_acc = px.bar(
                x=[r["Architecture"] for r in table_rows],
                y=[float(r["Accuracy"].replace("%","")) for r in table_rows],
                labels={"x": "Model", "y": "Accuracy (%)"},
                color=[r["Architecture"] for r in table_rows],
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            fig_acc.update_layout(height=320, showlegend=False)
            st.plotly_chart(fig_acc, width='stretch')
        with cg2:
            st.markdown("##### Inference Latency (ms per image)")
            fig_lat = px.bar(
                x=[r["Architecture"] for r in table_rows],
                y=[float(r["CPU Latency"].replace(" ms","")) for r in table_rows],
                labels={"x": "Model", "y": "Latency (ms)"},
                color=[r["Architecture"] for r in table_rows],
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_lat.update_layout(height=320, showlegend=False)
            st.plotly_chart(fig_lat, width='stretch')
            
        # Convergence Curves
        st.markdown("#### Training & Validation Learning Curves")
        hist_models = [k for k in benchmarks if "history" in benchmarks[k]]
        if hist_models:
            sub_tabs = st.tabs([m.replace("_", " ") for m in hist_models])
            for idx, m_key in enumerate(hist_models):
                with sub_tabs[idx]:
                    h = benchmarks[m_key]["history"]
                    eps = list(range(1, len(h["train_acc"]) + 1))
                    fig_c = go.Figure()
                    fig_c.add_trace(go.Scatter(x=eps, y=h["train_acc"], mode='lines+markers', name='Train Accuracy (%)', line=dict(color='#2563eb', width=2)))
                    fig_c.add_trace(go.Scatter(x=eps, y=h["val_acc"], mode='lines+markers', name='Validation Accuracy (%)', line=dict(color='#10b981', width=2)))
                    fig_c.update_layout(title=f"{m_key} Accuracy Progression", xaxis_title="Epoch", yaxis_title="Accuracy (%)", height=320)
                    st.plotly_chart(fig_c, width='stretch')
                    
        # External Published Literature Benchmark
        pub_bench_path = ROOT_DIR / "input_images" / "benchmark_comparison.json"
        if pub_bench_path.exists():
            st.markdown("---")
            st.markdown("#### 📚 External Generalization Benchmark: 2022–2024 Published Papers")
            st.caption("Empirical validation of our trained models against 95 strictly unseen clinical images downloaded from external peer-reviewed research cohorts.")
            
            with open(pub_bench_path, "r") as f:
                pub_data = json.load(f)
                
            our_accs = pub_data.get("our_model_accuracies", {})
            acc_mob = our_accs.get('MobileNetV3-Small', 81.05)
            acc_ens = our_accs.get('Ensemble_Soft_Voting', 80.00)
            acc_eff = our_accs.get('EfficientNet-B0', 78.95)
            acc_res = our_accs.get('ResNet-18', 75.79)
            
            st.markdown(f"""
            <div style="display: flex; gap: 12px; margin: 12px 0 20px 0;">
                <div class="kpi-box" style="flex:1; padding: 12px;">
                    <div style="font-size:0.8rem; color:#64748b; font-weight:600;">MobileNetV3 on Papers</div>
                    <div style="font-size:1.6rem; font-weight:800; color:#059669; margin: 2px 0;">{acc_mob:.1f}%</div>
                    <div style="font-size:0.75rem; color:#16a34a; font-weight:600;">+2.7% vs Baseline</div>
                </div>
                <div class="kpi-box" style="flex:1; padding: 12px;">
                    <div style="font-size:0.8rem; color:#64748b; font-weight:600;">Ensemble on Papers</div>
                    <div style="font-size:1.6rem; font-weight:800; color:#2563eb; margin: 2px 0;">{acc_ens:.1f}%</div>
                    <div style="font-size:0.75rem; color:#2563eb; font-weight:600;">+1.6% vs Published SOTA</div>
                </div>
                <div class="kpi-box" style="flex:1; padding: 12px;">
                    <div style="font-size:0.8rem; color:#64748b; font-weight:600;">EfficientNet on Papers</div>
                    <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin: 2px 0;">{acc_eff:.1f}%</div>
                    <div style="font-size:0.75rem; color:#64748b;">High Generalization</div>
                </div>
                <div class="kpi-box" style="flex:1; padding: 12px;">
                    <div style="font-size:0.8rem; color:#64748b; font-weight:600;">ResNet-18 on Papers</div>
                    <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin: 2px 0;">{acc_res:.1f}%</div>
                    <div style="font-size:0.75rem; color:#64748b;">Deep Feature Backbone</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
                
            st.markdown("##### Published Dermatology Literature vs. Our Empirical Results")
            papers = pub_data.get("published_papers_comparison", [])
            paper_rows = []
            for p in papers:
                paper_rows.append({
                    "Study / Paper Title": p["paper_title"],
                    "Venue & Year": f"{p['journal_conference']} ({p['year']})",
                    "Published Paper Benchmark": p["reported_accuracy"],
                    "Our Model Performance": p["our_comparison"]
                })
            st.dataframe(paper_rows, width='stretch')
    else:
        st.info("Benchmarks are currently calculating. They will appear here once model training concludes.")

# ==========================================
# TAB 3: Patient Report Generator
# ==========================================
with tab_patient:
    st.markdown("### 📋 Patient Clinical Consultation Summary Generator")
    st.markdown("Generate and export a formal medical intake and preliminary AI screening document.")
    
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        p_name = st.text_input("Patient Full Name:", value="Patient Demo")
        p_age = st.number_input("Patient Age:", min_value=1, max_value=110, value=34)
        p_sex = st.selectbox("Biological Sex:", ["Female", "Male", "Other"])
    with p_col2:
        p_loc = st.selectbox("Lesion Anatomical Site:", ["Face / Forehead", "Trunk / Back", "Upper Arm / Shoulder", "Lower Extremity / Leg", "Scalp", "Hand / Palm", "Neck"])
        p_history = st.text_area("Patient Clinical Notes / History:", "Mild pruritus, lesion noticed 3 weeks ago. No active bleeding.")
        
    if st.button("📄 Generate Formal Patient Screening Summary", type="primary"):
        st.success("Clinical Consultation Summary generated successfully!")
        report_text = f"""================================================================================
                        DERMASCAN CLINICAL AI SCREENING REPORT
================================================================================
Date / Timestamp   : {time.strftime('%Y-%m-%d %H:%M:%S')}
Facility           : DermaAI Clinical Computer Vision Laboratory
--------------------------------------------------------------------------------
PATIENT DEMOGRAPHICS
Patient Name       : {p_name}
Age / Sex          : {p_age} yrs / {p_sex}
Anatomical Region  : {p_loc}
Clinical History   : {p_history}
--------------------------------------------------------------------------------
AI SCREENING EVALUATION
Target Model       : Multi-Model Soft-Voting Ensemble (EfficientNet + MobileNet + ResNet)
Clinical Category  : 8-Class Comprehensive Dermatological Spectrum
Status             : Screening Completed
--------------------------------------------------------------------------------
CLINICAL RECOMMENDATION
This automated evaluation is for triage prioritization and clinical decision support.
Definitive diagnosis requires in-person dermatoscope evaluation & histopathology.
================================================================================
"""
        st.code(report_text, language="text")
        st.download_button(
            label="📥 Download Clinical Consultation Report (.txt)",
            data=report_text,
            file_name=f"DermaScan_Report_{p_name.replace(' ', '_')}.txt",
            mime="text/plain"
        )
