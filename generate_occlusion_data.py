import cv2
import os
from ultralytics import YOLO

INPUT_VIDEO = "input.mp4"
OUTPUT_DIR = "occlusion_raw_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Starting fast extraction of occlusion frames...")
cap = cv2.VideoCapture(INPUT_VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps != fps: fps = 30.0

best_model = YOLO("best.pt")
frame_idx = 0
saved_count = 0

while cap.isOpened() and saved_count < 100:
    ret, frame = cap.read()
    if not ret: break
    
    # Scan every 15 frames to speed things up
    if frame_idx % 15 == 0: 
        results = best_model.predict(frame, conf=0.15, verbose=False)[0]
        bboxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else []
        
        is_occluded = False
        if len(bboxes) >= 2:
            for i in range(len(bboxes)):
                for j in range(i+1, len(bboxes)):
                    x1_i, y1_i, x2_i, y2_i = bboxes[i]
                    x1_j, y1_j, x2_j, y2_j = bboxes[j]
                    
                    dx = max(0, max(x1_i, x1_j) - min(x2_i, x2_j))
                    dy = max(0, max(y1_i, y1_j) - min(y2_i, y2_j))
                    
                    # If boxes overlap or are very close (within 20 pixels)
                    if dx <= 20 and dy <= 20: 
                        is_occluded = True
                        break
        
        # Save frame if occlusion detected, or force a save every 2 seconds for baseline
        if is_occluded or (frame_idx % int(fps*2) == 0):
            out_path = os.path.join(OUTPUT_DIR, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved_count += 1
            print(f"Saved {saved_count}/100 frames...", end="\r")
            
    frame_idx += 1

cap.release()
print(f"\nDone! Extracted {saved_count} frames to '{OUTPUT_DIR}' directory.")
