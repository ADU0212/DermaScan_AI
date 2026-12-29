"""
Download remaining 4 classes: Lupus, Scalp, Healthy, and Viral Warts
"""
import urllib.request, json, hashlib
from pathlib import Path
from PIL import Image

BASE = Path("input_images")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

existing_hashes = set()
for p in Path("images").rglob("*"):
    if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
        try:
            with open(p, "rb") as f:
                existing_hashes.add(hashlib.md5(f.read()).hexdigest())
        except Exception:
            pass

def fetch_github_class(subfolder, target_dir, prefix, max_needed=12):
    cnt = len(list(target_dir.glob("*.jpg")))
    if cnt >= max_needed:
        print(f"{target_dir.name} already has {cnt} images.")
        return
    api_url = f"https://api.github.com/repos/shhubhxm/Skin-Disease-Detection-Team-Technophile/contents/MamData800/{subfolder}"
    req = urllib.request.Request(api_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode())
    
    # Pick items starting from index 200 to be far from training samples
    items = data[200:]
    saved = cnt
    for item in items:
        if saved >= max_needed:
            break
        d_url = item.get("download_url")
        if not d_url:
            continue
        try:
            img_r = urllib.request.Request(d_url, headers=HEADERS)
            with urllib.request.urlopen(img_r, timeout=20) as resp:
                b = resp.read()
            h = hashlib.md5(b).hexdigest()
            if h in existing_hashes:
                continue
            out_p = target_dir / f"pub_test_{prefix}_{saved+1:02d}.jpg"
            with open(out_p, "wb") as f:
                f.write(b)
            with Image.open(out_p) as im:
                im.convert("RGB").save(out_p, quality=92)
            existing_hashes.add(h)
            saved += 1
            print(f"  [{target_dir.name}] Saved {out_p.name}")
        except Exception as e:
            continue
    print(f"Done {target_dir.name}: {saved} images.")

print("Fetching Lupus...")
fetch_github_class("lupus", BASE / "Lupus_Disease", "lupus")

print("Fetching Scalp...")
fetch_github_class("scalp_infections", BASE / "Scalp_Infections", "scalp")

print("Fetching Healthy...")
fetch_github_class("healthy", BASE / "Healthy_Skin", "healthy")

# Viral Warts from DermNet
print("Fetching Viral Warts from DermNet...")
w_dir = BASE / "Viral_Warts_Herpes"
w_cnt = len(list(w_dir.glob("*.jpg")))
if w_cnt < 12:
    req = urllib.request.Request("https://huggingface.co/api/datasets/ayselrajabli/DermnetForDiplom", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        ddata = json.loads(r.read().decode())
    wart_files = [s["rfilename"] for s in ddata.get("siblings", []) if "Warts" in s["rfilename"] or "warts" in s["rfilename"]]
    wart_files = wart_files[180:] # far from training set
    saved_w = w_cnt
    for wf in wart_files:
        if saved_w >= 12:
            break
        u = f"https://huggingface.co/datasets/ayselrajabli/DermnetForDiplom/resolve/main/{urllib.parse.quote(wf)}"
        try:
            r = urllib.request.Request(u, headers=HEADERS)
            with urllib.request.urlopen(r, timeout=20) as resp:
                b = resp.read()
            h = hashlib.md5(b).hexdigest()
            if h in existing_hashes:
                continue
            out_p = w_dir / f"pub_test_warts_{saved_w+1:02d}.jpg"
            with open(out_p, "wb") as f:
                f.write(b)
            with Image.open(out_p) as im:
                im.convert("RGB").save(out_p, quality=92)
            existing_hashes.add(h)
            saved_w += 1
            print(f"  [Viral_Warts_Herpes] Saved {out_p.name}")
        except Exception as e:
            continue

print("All remaining classes finished!")
