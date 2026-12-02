"""
Preprocess all IDRiD External Images (Test 103 + Full Cohort 516) using Ben Graham's method
"""

import os
import glob
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

RAW_DIR = os.path.join("data", "raw_idrid")
OUT_DIR = os.path.join("data", "processed_idrid")
MANIFEST_DIR = "manifests"
IMG_SIZE = 256

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MANIFEST_DIR, exist_ok=True)

def crop_image_from_gray(img, tol=7):
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    elif img.ndim == 3:
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = gray_img > tol
        check_shape = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0]
        if check_shape == 0:
            return img
        else:
            img1 = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
            img2 = img[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
            img3 = img[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
            return np.stack([img1, img2, img3], axis=-1)

def ben_graham_preprocess(img_path, output_size=IMG_SIZE, sigmaX=10):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = crop_image_from_gray(img)
    img = cv2.resize(img, (output_size, output_size))
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX), -4, 128)
    return img

print("🔍 Indexing all raw images in", RAW_DIR)
all_images = glob.glob(os.path.join(RAW_DIR, "**", "*.[jJ][pP][gG]"), recursive=True) + \
             glob.glob(os.path.join(RAW_DIR, "**", "*.[tT][iI][fF]"), recursive=True)

img_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in all_images}
print(f"📷 Total raw images found: {len(img_dict)}")

# Look for all CSV label files
csv_files = glob.glob(os.path.join(RAW_DIR, "**", "*.csv"), recursive=True)
print(f"📄 Found CSV files: {[os.path.basename(c) for c in csv_files]}")

def parse_csv(csv_path):
    df = pd.read_csv(csv_path)
    img_col = [c for c in df.columns if any(k in c.lower() for k in ["image", "id"])][0]
    grade_col = [c for c in df.columns if any(k in c.lower() for k in ["grade", "retinopathy", "diagnosis"])][0]
    df = df.dropna(subset=[img_col, grade_col])
    df['id_code'] = df[img_col].astype(str).str.strip().apply(lambda x: os.path.splitext(x)[0])
    df['diagnosis'] = df[grade_col].astype(int)
    return df[['id_code', 'diagnosis']]

dfs = []
test_df = None

for c in csv_files:
    try:
        parsed = parse_csv(c)
        if "test" in os.path.basename(c).lower():
            test_df = parsed
        dfs.append(parsed)
    except Exception:
        continue

combined_df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=['id_code'])
print(f"📊 Total unique labeled images: {len(combined_df)}")

# Process images (skip if already processed)
print("⚙️ Processing images with Ben Graham enhancement...")
valid_rows = []

for _, row in tqdm(combined_df.iterrows(), total=len(combined_df)):
    img_id = row['id_code']
    grade = row['diagnosis']
    out_path = os.path.join(OUT_DIR, f"{img_id}.png")
    
    if not os.path.exists(out_path):
        if img_id in img_dict:
            proc = ben_graham_preprocess(img_dict[img_id])
            if proc is not None:
                cv2.imwrite(out_path, cv2.cvtColor(proc, cv2.COLOR_RGB2BGR))
    
    if os.path.exists(out_path):
        valid_rows.append({"id_code": img_id, "diagnosis": grade, "processed_path": out_path})

all_manifest = pd.DataFrame(valid_rows)
all_manifest.to_csv(os.path.join(MANIFEST_DIR, "manifest_idrid_all.csv"), index=False)

if test_df is not None:
    test_manifest = all_manifest[all_manifest['id_code'].isin(test_df['id_code'])].copy()
    test_manifest.to_csv(os.path.join(MANIFEST_DIR, "manifest_idrid_test.csv"), index=False)
    print(f"✅ Saved official test set manifest: {len(test_manifest)} images to 'manifests/manifest_idrid_test.csv'")
else:
    all_manifest.to_csv(os.path.join(MANIFEST_DIR, "manifest_idrid_test.csv"), index=False)

print(f"✅ Saved full cohort manifest: {len(all_manifest)} images to 'manifests/manifest_idrid_all.csv'")