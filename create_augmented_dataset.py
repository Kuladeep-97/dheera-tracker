import cv2
import os
import random
import numpy as np
import yaml
from ultralytics import YOLO

INPUT_VIDEO = "input.mp4"
DATASET_DIR = "dataset_occlusion_v1"
IMG_DIR = os.path.join(DATASET_DIR, "images/train")
LBL_DIR = os.path.join(DATASET_DIR, "labels/train")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

print("Loading best.pt to extract clean gloves for augmentation...")
model = YOLO("best.pt")
cap = cv2.VideoCapture(INPUT_VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)

base_dataset = []
frame_idx = 0

# 1. Extract clean base frames with good detections
print("Extracting frames and base masks...")
while cap.isOpened() and len(base_dataset) < 40: # Get 40 solid base frames
    ret, frame = cap.read()
    if not ret: break
    
    if frame_idx % int(fps) == 0:
        results = model.predict(frame, conf=0.5, verbose=False)[0]
        if results.masks is not None and len(results.masks.xyn) > 0:
            masks = [m for m in results.masks.xyn if len(m) > 0]
            if masks:
                base_dataset.append({"image": frame.copy(), "masks": masks})
                print(f"Extracted {len(base_dataset)}/40 base frames...", end="\r")
                
    frame_idx += 1
cap.release()
print(f"\nSuccessfully extracted {len(base_dataset)} base frames.")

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

# Save the plain ones too
for i, item in enumerate(base_dataset):
    save_sample(item["image"], item["masks"], "base", i)

print("\n--- Applying Occlusion Augmentations ---")
aug_idx = 0

# A. Cutout & Hide-and-Seek
print("1. Applying Cutout / Hide-and-Seek (randomly masking regions)...")
for item in base_dataset:
    img = item["image"].copy()
    h, w = img.shape[:2]
    # randomly draw 3 to 6 black boxes to simulate extreme occlusion
    for _ in range(random.randint(3, 6)):
        cx, cy = random.randint(0, w), random.randint(0, h)
        bw, bh = random.randint(40, 150), random.randint(40, 150)
        cv2.rectangle(img, (max(0, cx-bw), max(0, cy-bh)), (min(w, cx+bw), min(h, cy+bh)), (0, 0, 0), -1)
    
    save_sample(img, item["masks"], "aug_cutout", aug_idx)
    aug_idx += 1

# B. Copy-Paste / CutMix (Overlaying gloves to simulate overlaps)
print("2. Applying Copy-Paste / CutMix (simulating overlapping gloves)...")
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
        
        # Shift mask to place it near existing gloves
        shift_x = random.randint(-80, 80)
        shift_y = random.randint(-80, 80)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        fg_mask_shifted = cv2.warpAffine(fg_mask, M, (w, h))
        img_fg_shifted = cv2.warpAffine(img_fg, M, (w, h))
        
        fg_pixels = cv2.bitwise_and(img_fg_shifted, img_fg_shifted, mask=fg_mask_shifted)
        bg_mask = cv2.bitwise_not(fg_mask_shifted)
        bg_pixels = cv2.bitwise_and(img_bg, img_bg, mask=bg_mask)
        img_bg = cv2.add(fg_pixels, bg_pixels)
        
        m_shifted = m.copy()
        m_shifted[:, 0] += shift_x / w
        m_shifted[:, 1] += shift_y / h
        m_shifted = np.clip(m_shifted, 0, 1)
        masks_bg.append(m_shifted)
        
    save_sample(img_bg, masks_bg, "aug_copypaste", aug_idx)
    aug_idx += 1

# C. Mosaic
print("3. Applying Mosaic (combining 4 frames into 1)...")
for i in range(20): # Generate 20 mosaic frames
    items = random.sample(base_dataset, min(4, len(base_dataset)))
    if len(items) < 4: break
    
    h, w = items[0]["image"].shape[:2]
    mosaic_img = np.zeros((h, w, 3), dtype=np.uint8)
    mosaic_masks = []
    
    cx, cy = w // 2, h // 2
    
    for idx, item in enumerate(items):
        img = cv2.resize(item["image"], (cx, cy))
        
        if idx == 0:
            mosaic_img[:cy, :cx] = img
            offset_x, offset_y = 0, 0
        elif idx == 1:
            mosaic_img[:cy, cx:] = img
            offset_x, offset_y = cx, 0
        elif idx == 2:
            mosaic_img[cy:, :cx] = img
            offset_x, offset_y = 0, cy
        elif idx == 3:
            mosaic_img[cy:, cx:] = img
            offset_x, offset_y = cx, cy
            
        for m in item["masks"]:
            if len(m) == 0: continue
            m_scaled = m.copy()
            m_scaled[:, 0] = (m_scaled[:, 0] * cx + offset_x) / w
            m_scaled[:, 1] = (m_scaled[:, 1] * cy + offset_y) / h
            mosaic_masks.append(m_scaled)
            
    # Add Cutout to Mosaic to make it even harder!
    for _ in range(random.randint(2, 4)):
        bx, by = random.randint(0, w), random.randint(0, h)
        bw, bh = random.randint(30, 80), random.randint(30, 80)
        cv2.rectangle(mosaic_img, (max(0, bx-bw), max(0, by-bh)), (min(w, bx+bw), min(h, by+bh)), (0, 0, 0), -1)
            
    save_sample(mosaic_img, mosaic_masks, "aug_mosaic", aug_idx)
    aug_idx += 1

# Write YOLO dataset configuration
data = {
    'path': f'/content/{DATASET_DIR}', 
    'train': 'images/train',
    'val': 'images/train',
    'names': {0: 'glove'}
}
with open(os.path.join(DATASET_DIR, 'data.yaml'), 'w') as f:
    yaml.dump(data, f, sort_keys=False)

print(f"\nDone! Fully augmented dataset with ALL requested techniques saved in '{DATASET_DIR}'.")
