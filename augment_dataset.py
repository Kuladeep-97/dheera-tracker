import cv2
import os
import random
import numpy as np
import yaml

DATASET_DIR = "dataset_occlusion_v1"
IMG_DIR = os.path.join(DATASET_DIR, "images/train")
LBL_DIR = os.path.join(DATASET_DIR, "labels/train")

# Verify directories exist
if not os.path.exists(IMG_DIR) or not os.path.exists(LBL_DIR):
    print(f"ERROR: {IMG_DIR} or {LBL_DIR} does not exist.")
    print("Please ensure you have placed your downloaded Colab dataset into 'dataset_occlusion_v1'.")
    exit(1)

# Read base dataset
base_dataset = []
for filename in os.listdir(IMG_DIR):
    if filename.endswith(".jpg"):
        img_path = os.path.join(IMG_DIR, filename)
        lbl_path = os.path.join(LBL_DIR, filename.replace(".jpg", ".txt"))
        
        if os.path.exists(lbl_path):
            img = cv2.imread(img_path)
            masks = []
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) > 1:
                        # Convert flat list back to Nx2 array
                        coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
                        masks.append(coords)
            base_dataset.append({"image": img, "masks": masks, "filename": filename})

print(f"Loaded {len(base_dataset)} base labeled frames.")
if len(base_dataset) == 0:
    print("No valid labels found. Exiting.")
    exit(1)

def save_sample(img, masks_xyn, prefix, idx):
    img_name = f"{prefix}_{idx:04d}.jpg"
    txt_name = f"{prefix}_{idx:04d}.txt"
    cv2.imwrite(os.path.join(IMG_DIR, img_name), img)
    with open(os.path.join(LBL_DIR, txt_name), "w") as f:
        for mask in masks_xyn:
            if len(mask) == 0: continue
            mask_flat = mask.reshape(-1).tolist()
            coords_str = ' '.join([f"{c:.6f}" for c in mask_flat])
            f.write(f"0 {coords_str}\n")

print("Applying synthetic augmentations...")
aug_idx = 0

# 1. Cutout / Hide-and-Seek
print("Applying Cutout...")
for item in base_dataset:
    img = item["image"].copy()
    h, w = img.shape[:2]
    # randomly draw black boxes
    for _ in range(random.randint(2, 5)):
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        bw = random.randint(30, 100)
        bh = random.randint(30, 100)
        cv2.rectangle(img, (max(0, cx-bw), max(0, cy-bh)), (min(w, cx+bw), min(h, cy+bh)), (0, 0, 0), -1)
    
    save_sample(img, item["masks"], "aug_cutout", aug_idx)
    aug_idx += 1

# 2. Copy-Paste / CutMix
print("Applying Copy-Paste...")
for i in range(len(base_dataset)):
    item1 = base_dataset[i]
    item2 = base_dataset[random.randint(0, len(base_dataset)-1)]
    
    img_bg = item1["image"].copy()
    masks_bg = list(item1["masks"])
    
    img_fg = item2["image"].copy()
    masks_fg = item2["masks"]
    
    h, w = img_bg.shape[:2]
    
    for m in masks_fg:
        if len(m) == 0: continue
        pts = (m * [w, h]).astype(np.int32)
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(fg_mask, [pts], 255)
        
        # Shift mask slightly to simulate occlusion offset
        shift_x = random.randint(-50, 50)
        shift_y = random.randint(-50, 50)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        fg_mask_shifted = cv2.warpAffine(fg_mask, M, (w, h))
        img_fg_shifted = cv2.warpAffine(img_fg, M, (w, h))
        
        fg_pixels = cv2.bitwise_and(img_fg_shifted, img_fg_shifted, mask=fg_mask_shifted)
        bg_mask = cv2.bitwise_not(fg_mask_shifted)
        bg_pixels = cv2.bitwise_and(img_bg, img_bg, mask=bg_mask)
        img_bg = cv2.add(fg_pixels, bg_pixels)
        
        # Adjust mask coordinates
        m_shifted = m.copy()
        m_shifted[:, 0] += shift_x / w
        m_shifted[:, 1] += shift_y / h
        m_shifted = np.clip(m_shifted, 0, 1)
        masks_bg.append(m_shifted)
        
    save_sample(img_bg, masks_bg, "aug_copypaste", aug_idx)
    aug_idx += 1

# 3. Mosaic (simple 4-way)
print("Applying Mosaic...")
for i in range(20): # Generate 20 mosaic frames
    items = random.sample(base_dataset, min(4, len(base_dataset)))
    if len(items) < 4: break
    
    h, w = items[0]["image"].shape[:2]
    mosaic_img = np.zeros((h, w, 3), dtype=np.uint8)
    mosaic_masks = []
    
    cx, cy = w // 2, h // 2
    
    for idx, item in enumerate(items):
        img = cv2.resize(item["image"], (cx, cy))
        
        if idx == 0: # Top-left
            mosaic_img[:cy, :cx] = img
            offset_x, offset_y = 0, 0
        elif idx == 1: # Top-right
            mosaic_img[:cy, cx:] = img
            offset_x, offset_y = cx, 0
        elif idx == 2: # Bottom-left
            mosaic_img[cy:, :cx] = img
            offset_x, offset_y = 0, cy
        elif idx == 3: # Bottom-right
            mosaic_img[cy:, cx:] = img
            offset_x, offset_y = cx, cy
            
        for m in item["masks"]:
            if len(m) == 0: continue
            m_scaled = m.copy()
            m_scaled[:, 0] = (m_scaled[:, 0] * cx + offset_x) / w
            m_scaled[:, 1] = (m_scaled[:, 1] * cy + offset_y) / h
            mosaic_masks.append(m_scaled)
            
    save_sample(mosaic_img, mosaic_masks, "aug_mosaic", aug_idx)
    aug_idx += 1

# Write YOLO dataset configuration
data = {
    'path': f'/content/{DATASET_DIR}', # Adjusted path for Colab training
    'train': 'images/train',
    'val': 'images/train',
    'names': {0: 'glove'}
}
with open(os.path.join(DATASET_DIR, 'data.yaml'), 'w') as f:
    yaml.dump(data, f, sort_keys=False)

print(f"Data Augmentation complete! Total augmented dataset size: {len(os.listdir(IMG_DIR))} images.")
print(f"You can now ZIP '{DATASET_DIR}' and upload it to Colab to train the model!")
