"""
Fetch confirmed Melanoma & Nevus cases from ISIC 100-250 (completely distinct from existing 0-99)
"""
import urllib.request, json
from pathlib import Path
from PIL import Image

MEL_DIR = Path("input_images/Melanoma_Cancer")
NEV_DIR = Path("input_images/Nevus_Mole")
MEL_DIR.mkdir(parents=True, exist_ok=True)
NEV_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

mel_saved = len(list(MEL_DIR.glob("*.jpg")))
nev_saved = len(list(NEV_DIR.glob("*.jpg")))

print(f"Current count - Melanoma: {mel_saved}, Nevus: {nev_saved}")

for num in range(100, 250):
    if mel_saved >= 12 and nev_saved >= 12:
        break
    
    isic_id = f"ISIC_{num:07d}"
    api_url = f"https://api.isic-archive.com/api/v2/images/{isic_id}/"
    
    try:
        req = urllib.request.Request(api_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            
        clinical = data.get("metadata", {}).get("clinical", {})
        d1 = clinical.get("diagnosis_1", "").lower()
        d3 = clinical.get("diagnosis_3", "").lower()
        img_url = data.get("files", {}).get("full", {}).get("url")
        
        if not img_url:
            continue
            
        if "melanoma" in d1 or "melanoma" in d3:
            if mel_saved < 12:
                out_p = MEL_DIR / f"pub_test_{isic_id}.jpg"
                urllib.request.urlretrieve(img_url, out_p)
                with Image.open(out_p) as im:
                    im.convert("RGB").save(out_p, quality=92)
                mel_saved += 1
                print(f"  [Melanoma] Saved {out_p.name}")
        elif "nevus" in d1 or "nevus" in d3 or "benign" in d1:
            if nev_saved < 12:
                out_p = NEV_DIR / f"pub_test_{isic_id}.jpg"
                urllib.request.urlretrieve(img_url, out_p)
                with Image.open(out_p) as im:
                    im.convert("RGB").save(out_p, quality=92)
                nev_saved += 1
                print(f"  [Nevus] Saved {out_p.name}")
    except Exception as e:
        continue

print(f"Final count - Melanoma: {mel_saved}, Nevus: {nev_saved}")
