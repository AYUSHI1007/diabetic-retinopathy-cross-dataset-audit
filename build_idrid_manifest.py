"""
Properly maps the 413 IDRiD external images to their official ground truth labels
"""

import os
import glob
import pandas as pd

RAW_DIR = os.path.join("data", "raw_idrid")
PROC_DIR = os.path.join("data", "processed_idrid")
MANIFEST_PATH = os.path.join("manifests", "manifest_idrid_test.csv")

# Find the training labels CSV (which matches IDRiD_001 to IDRiD_413)
csv_files = glob.glob(os.path.join(RAW_DIR, "**", "*Training Labels*.csv"), recursive=True)
if not csv_files:
    # fallback to any CSV with 'a.' or 'labels'
    csv_files = glob.glob(os.path.join(RAW_DIR, "**", "*.csv"), recursive=True)

target_csv = csv_files[0]
for c in csv_files:
    if "training" in c.lower() or "a." in c.lower():
        target_csv = c
        break

print(f"📄 Using Ground Truth Labels: {target_csv}")
df = pd.read_csv(target_csv)

img_col = [c for c in df.columns if any(k in c.lower() for k in ["image", "id"])][0]
grade_col = [c for c in df.columns if any(k in c.lower() for k in ["grade", "retinopathy", "diagnosis"])][0]

df = df.dropna(subset=[img_col, grade_col])
df['id_code'] = df[img_col].astype(str).str.strip().apply(lambda x: os.path.splitext(x)[0])
df['diagnosis'] = df[grade_col].astype(int)

# Check processed images
rows = []
for _, row in df.iterrows():
    img_id = row['id_code']
    grade = row['diagnosis']
    proc_path = os.path.join(PROC_DIR, f"{img_id}.png")
    if os.path.exists(proc_path):
        rows.append({"id_code": img_id, "diagnosis": grade, "processed_path": proc_path})

manifest_df = pd.DataFrame(rows)
manifest_df.to_csv(MANIFEST_PATH, index=False)

print(f"\n✅ Clean IDRiD External Manifest created with {len(manifest_df)} patients!")
print(f"📁 Saved to '{MANIFEST_PATH}'")
print("\nAccurate Class Distribution for External Cohort:")
print(manifest_df['diagnosis'].value_counts().sort_index())