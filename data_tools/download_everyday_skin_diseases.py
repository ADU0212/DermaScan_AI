import os
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).parent / "images" / "multi_disease_dataset"
BASE_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0"}

def fetch_github_file_urls(subfolder, limit=70):
    api_url = f"https://api.github.com/repos/shhubhxm/Skin-Disease-Detection-Team-Technophile/contents/MamData800/{subfolder}"
    req = urllib.request.Request(api_url, headers=HEADERS)
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    urls = [item["download_url"] for item in data if item["type"] == "file"][:limit]
    return urls

def fetch_acne04_urls(limit=70):
    api_url = "https://huggingface.co/api/datasets/ManuelHettich/acne04"
    req = urllib.request.Request(api_url, headers=HEADERS)
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    filenames = [s["rfilename"] for s in data.get("siblings", []) if s["rfilename"].endswith(".jpg")][:limit]
    urls = [f"https://huggingface.co/datasets/ManuelHettich/acne04/resolve/main/{fn}" for fn in filenames]
    return urls

def fetch_dermnet_urls(subfolder, limit=70):
    api_url = "https://huggingface.co/api/datasets/ayselrajabli/DermnetForDiplom"
    req = urllib.request.Request(api_url, headers=HEADERS)
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    filenames = [s["rfilename"] for s in data.get("siblings", []) if subfolder in s["rfilename"]][:limit]
    urls = [f"https://huggingface.co/datasets/ayselrajabli/DermnetForDiplom/resolve/main/{urllib.parse.quote(fn)}" for fn in filenames]
    return urls

def fetch_more_isic_melanoma(limit=40):
    # Fetch additional melanoma images directly from ISIC API
    api_url = "https://api.isic-archive.com/api/v2/images/?limit=100&offset=50"
    req = urllib.request.Request(api_url, headers=HEADERS)
    urls = []
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
        for item in data.get("results", []):
            diag = item.get("metadata", {}).get("clinical", {}).get("diagnosis_1", "")
            if "melanoma" in diag.lower():
                u = item.get("files", {}).get("full", {}).get("url")
                if u:
                    urls.append(u)
            if len(urls) >= limit:
                break
    except Exception as e:
        print(f"ISIC fetch error: {e}")
    return urls

def download_file(url, out_path):
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as resp:
            content = resp.read()
        with open(out_path, "wb") as f:
            f.write(content)
        try:
            with Image.open(out_path) as im:
                im.convert("RGB").save(out_path.with_suffix(".jpg"))
            if out_path.suffix.lower() != ".jpg":
                out_path.unlink(missing_ok=True)
        except Exception:
            pass
        return True
    except Exception as e:
        return False

def main():
    print("Expanding multi-disease dataset to ~60-70 images per class for high accuracy...")
    
    tasks = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        # 1. Acne (from acne04 + dermnet)
        acne_dir = BASE_DIR / "Acne_and_Rosacea"
        acne_dir.mkdir(parents=True, exist_ok=True)
        for idx, u in enumerate(fetch_acne04_urls(limit=65)):
            out_f = acne_dir / f"Acne_04_{idx+1}.jpg"
            if not out_f.exists():
                tasks.append(executor.submit(download_file, u, out_f))
                
        # 2. Viral Warts (from dermnet)
        warts_dir = BASE_DIR / "Viral_Warts_Herpes"
        warts_dir.mkdir(parents=True, exist_ok=True)
        import urllib.parse
        for idx, u in enumerate(fetch_dermnet_urls("Herpes HPV and other STDs Photos", limit=65)):
            out_f = warts_dir / f"Warts_{idx+1}.jpg"
            if not out_f.exists():
                tasks.append(executor.submit(download_file, u, out_f))
                
        # 3. Ringworm, Scalp, Lupus, Healthy (from MamData800)
        for cat, key in [
            ("Ringworm_Fungal", "ringworm"),
            ("Scalp_Infections", "scalp_infections"),
            ("Lupus_Disease", "lupus"),
            ("Healthy_Skin", "healthy")
        ]:
            c_dir = BASE_DIR / cat
            c_dir.mkdir(parents=True, exist_ok=True)
            for idx, u in enumerate(fetch_github_file_urls(key, limit=65)):
                out_f = c_dir / f"{cat}_mam_{idx+1}.jpg"
                if not out_f.exists():
                    tasks.append(executor.submit(download_file, u, out_f))
                    
        # 4. Melanoma & Nevus (from ISIC)
        mel_dir = BASE_DIR / "Melanoma_Cancer"
        nev_dir = BASE_DIR / "Nevus_Mole"
        mel_dir.mkdir(parents=True, exist_ok=True)
        nev_dir.mkdir(parents=True, exist_ok=True)
        
        # Pull extra melanoma
        for idx, u in enumerate(fetch_more_isic_melanoma(limit=30)):
            out_f = mel_dir / f"ISIC_extra_mel_{idx+1}.jpg"
            if not out_f.exists():
                tasks.append(executor.submit(download_file, u, out_f))
                
        for fut in as_completed(tasks):
            fut.result()
            
    print("\nDataset Expansion Complete! Summary:")
    total = 0
    for c_dir in sorted(BASE_DIR.iterdir()):
        if c_dir.is_dir():
            count = len(list(c_dir.glob("*.jpg")) + list(c_dir.glob("*.png")))
            total += count
            print(f"  {c_dir.name:<30}: {count} images")
    print(f"Total images in dataset: {total}")

if __name__ == "__main__":
    main()
