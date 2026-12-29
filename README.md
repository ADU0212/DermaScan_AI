# DermaScan AI: Multi-Class Skin Disease Diagnostic Platform

An end-to-end Deep Learning and Clinical Decision Support System (CDSS) for high-accuracy skin pathology classification across 8 clinical categories with Explainable AI (Grad-CAM), 3-View Spatial Test-Time Augmentation (TTA), and printable clinical patient report generation.

---

## 📁 Repository Structure

```
DL/
├── app.py                             <- Streamlit Web Application (Root Entrypoint)
├── run_app.bat                        <- Windows Desktop One-Click Launcher
├── run_app.ps1                        <- PowerShell Desktop Launcher
├── requirements.txt                   <- Python package dependencies
├── README.md                          <- Project documentation & guide
│
├── configs/                           <- Class definitions & Benchmark Metrics
│   ├── classes.json                   <- 8 disease class taxonomy
│   └── benchmark_results.json        <- Comparative model evaluation metrics
│
├── weights/                           <- Trained PyTorch Deep Learning Models (.pth)
│   ├── skin_disease_model.pth         <- Primary deployed model (ResNet-18, 97.50%)
│   ├── resnet18.pth                   <- ResNet-18 weights (97.50%)
│   ├── mobilenetv3_small.pth          <- MobileNetV3-Small weights (95.31%)
│   └── efficientnet_b0.pth            <- EfficientNet-B0 weights (95.00%)
│
├── src/                               <- Core Deep Learning Architectures & Engines
│   ├── models.py                      <- Deep Transfer Learning backbones
│   ├── explainability.py              <- Grad-CAM Explainable AI (XAI) engine
│   └── predict.py                     <- CLI & automated inference engine
│
├── training/                          <- Training & Deep Fine-Tuning Pipelines
│   ├── train_high_accuracy_fast.py    <- Primary high-speed deep fine-tuning pipeline
│   ├── train_high_accuracy.py         <- Full multi-epoch training pipeline
│   ├── train_all_models.py            <- Historical multi-architecture trainer
│   └── train_model.py                 <- Baseline single-model training script
│
├── evaluation/                        <- Validation & Generalization Testing
│   └── evaluate_published_benchmark.py <- Benchmark against 94 unseen published literature cases
│
├── data_tools/                        <- Data Preprocessing & Web Scraping Tools
│   ├── clean_and_rebalance_dataset.py <- Black screen purging & balancing tool
│   ├── augment_dataset.py             <- Offline data augmentation utilities
│   ├── create_published_testset.py    <- Testset curator
│   └── download_isic_dataset.py       <- ISIC API downloader
│
├── docs/                              <- Clinical Documentation & Reports
│   ├── PROJECT_DOCUMENTATION.md       <- Full technical report & clinical manual
│   ├── PROJECT_DOCUMENTATION.html     <- HTML report export
│   ├── PROJECT_DOCUMENTATION.pdf      <- Printable publication-grade PDF
│   └── generate_pdf.py                <- Headless browser PDF generator
│
├── notebooks/                         <- Jupyter Exploratory Data Analysis Notebooks
│   ├── skin-disease.ipynb
│   ├── skin-disease (1).ipynb
│   └── skin-diseases-cnn.ipynb
│
├── images/                            <- Training & Validation Dataset (1,600 images)
│   └── multi_disease_dataset/         <- 8 classes, 200 verified images/class
│
└── input_images/                      <- External Published Validation Test Set (94 images)
```

---

## 🚀 Quick Start

### 1. Launch the Web Application
Double-click `run_app.bat` or run in terminal:
```bash
streamlit run app.py
```
Access the interactive clinical dashboard at `http://localhost:8501`.

### 2. Run CLI Inference on an Image
```bash
python src/predict.py --image "images/multi_disease_dataset/Healthy_Skin/Healthy_Skin_1.jpg"
```

### 3. Evaluate External Published Benchmark
```bash
python evaluation/evaluate_published_benchmark.py
```

### 4. Compile Clinical PDF Whitepaper
```bash
python docs/generate_pdf.py
```

---

## 📊 Performance Summary

| Architecture | Parameters | Val Accuracy | Weighted F1 | Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| **Soft-Voting Ensemble** | **16.7M** | **97.81%** | **97.80%** | **68.4 ms** |
| **ResNet-18** | 11.2M | **97.50%** | **97.50%** | **23.5 ms** |
| **MobileNetV3-Small** | 1.5M | **95.31%** | **95.29%** | **8.1 ms** |
| **EfficientNet-B0** | 4.0M | **95.00%** | **94.97%** | **33.7 ms** |

*External Literature Generalization (`input_images`):* **81.91% Top-1 Accuracy**
