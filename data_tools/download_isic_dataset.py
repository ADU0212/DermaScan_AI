import os
import csv
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).parent / "images" / "isic_dataset"
BASE_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://api.isic-archive.com/api/v2/images/?limit=100"

def fetch_image_batch(limit=100):
    print(f"Fetching metadata for {limit} skin lesion images from ISIC Archive API...")
    req = urllib.request.Request(API_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    return data.get("results", [])

def sanitize(name):
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in name)

def download_single(item):
    isic_id = item.get("isic_id")
    clinical = item.get("metadata", {}).get("clinical", {})
    diag = (
        clinical.get("diagnosis_3") 
        or clinical.get("diagnosis_2") 
        or clinical.get("diagnosis_1") 
        or clinical.get("diagnosis") 
        or "Other_Lesion"
    )
    diag_folder = sanitize(diag.strip())
    dest_folder = BASE_DIR / diag_folder
    dest_folder.mkdir(parents=True, exist_ok=True)
    
    img_url = item.get("files", {}).get("full", {}).get("url")
    if not img_url:
        img_url = item.get("files", {}).get("thumbnail_256", {}).get("url")
    if not img_url:
        return None
        
    out_file = dest_folder / f"{isic_id}.jpg"
    
    if not out_file.exists() or out_file.stat().st_size == 0:
        req = urllib.request.Request(img_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
            with open(out_file, "wb") as f:
                f.write(content)
                
    return {
        "image_id": isic_id,
        "diagnosis": diag,
        "category_folder": diag_folder,
        "file_path": str(out_file),
        "benign_malignant": clinical.get("benign_malignant", "Unknown"),
        "sex": clinical.get("sex", "Unknown"),
        "age": clinical.get("age_approx", "Unknown"),
        "anatomical_site": clinical.get("anatom_site_1", "Unknown"),
        "size_bytes": out_file.stat().st_size if out_file.exists() else 0
    }

def main():
    items = fetch_image_batch(limit=100)
    print(f"Retrieved {len(items)} image records. Starting concurrent download...")
    
    records = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(download_single, item): item for item in items}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                res = fut.result()
                if res:
                    records.append(res)
                    if i % 10 == 0 or i == len(items):
                        print(f"  [{i}/{len(items)}] Downloaded: {res['image_id']} -> {res['category_folder']}")
            except Exception as e:
                print(f"  Error downloading image: {e}")
                
    csv_file = BASE_DIR / "dataset_metadata.csv"
    if records:
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
            
    print(f"\nSuccessfully downloaded {len(records)} images into {BASE_DIR}")
    print(f"Metadata saved to: {csv_file}")

if __name__ == "__main__":
    main()
