import os
import cv2
import numpy as np
from tqdm import tqdm

RAW_DIR = os.path.join("data", "raw", "train_images")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

def crop_and_enhance(image_path, target_size=256, sigma_x=10):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Automatic border cropping using threshold mask
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > 8
    if mask.any():
        coords = np.argwhere(mask)
        x0, y0 = coords.min(axis=0)
        x1, y1 = coords.max(axis=0) + 1
        img = img[x0:x1, y0:y1]

    # 2. Resize to standard square
    img = cv2.resize(img, (target_size, target_size))

    # 3. Ben Graham illumination normalization
    blur = cv2.GaussianBlur(img, (0, 0), sigma_x)
    enhanced = cv2.addWeighted(img, 4, blur, -4, 128)

    # 4. Soft circular vignette mask to remove corner artifacts
    h, w, _ = enhanced.shape
    circle_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle_mask, (w // 2, h // 2), int(w * 0.48), 255, -1)
    enhanced = cv2.bitwise_and(enhanced, enhanced, mask=circle_mask)

    return enhanced

if __name__ == "__main__":
    if not os.path.exists(RAW_DIR):
        print(f"❌ Could not find '{RAW_DIR}'. Please ensure raw images are there.")
        exit()

    files = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"\n🔬 Starting Ben Graham Retinal Preprocessing on {len(files)} images...")
    print(f"Saving normalized 256x256 images to: '{PROCESSED_DIR}'\n")

    success_count = 0
    for f in tqdm(files, desc="Enhancing Retinas"):
        src = os.path.join(RAW_DIR, f)
        dst = os.path.join(PROCESSED_DIR, os.path.splitext(f)[0] + ".png")
        
        # Skip if already processed
        if os.path.exists(dst):
            success_count += 1
            continue

        processed = crop_and_enhance(src, target_size=256)
        if processed is not None:
            # Save as BGR for OpenCV
            cv2.imwrite(dst, cv2.cvtColor(processed, cv2.COLOR_RGB2BGR))
            success_count += 1

    print(f"\n✅ Finished! {success_count}/{len(files)} retinal images successfully preprocessed!")