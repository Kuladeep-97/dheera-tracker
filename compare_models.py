import cv2
import numpy as np
import os
from ultralytics import YOLO

OLD_MODEL = "best_old.pt"
NEW_MODEL = "best.pt"
VIDEO = "input.mp4"
OUTPUT = "comparison_output.mp4"

START_FRAME = 500
END_FRAME = 700

print("Loading models for comparison...")
model_old = YOLO(OLD_MODEL)
model_new = YOLO(NEW_MODEL) if os.path.exists(NEW_MODEL) else None

if not model_new:
    print(f"ERROR: {NEW_MODEL} not found. Train the model first.")
    exit(1)

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out_width = width * 2
writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_width, height))

frame_count = START_FRAME
old_detections = 0
new_detections = 0

print(f"Comparing models from frame {START_FRAME} to {END_FRAME}...")

while cap.isOpened() and frame_count <= END_FRAME:
    ret, frame = cap.read()
    if not ret: break
    
    # Predict old
    res_old = model_old.predict(frame, conf=0.15, verbose=False)[0]
    frame_old = res_old.plot(labels=False, conf=False)
    num_old = len(res_old.boxes) if res_old.boxes is not None else 0
    old_detections += num_old
    cv2.putText(frame_old, f"OLD MODEL (Detections: {num_old})", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    
    # Predict new
    res_new = model_new.predict(frame, conf=0.15, verbose=False)[0]
    frame_new = res_new.plot(labels=False, conf=False)
    num_new = len(res_new.boxes) if res_new.boxes is not None else 0
    new_detections += num_new
    cv2.putText(frame_new, f"NEW OCCLUSION MODEL (Detections: {num_new})", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    
    # Combine
    combined = np.hstack((frame_old, frame_new))
    writer.write(combined)
    frame_count += 1

cap.release()
writer.release()

print("\n--- RESULTS ---")
print(f"Total Gloves Detected (Old): {old_detections}")
print(f"Total Gloves Detected (New): {new_detections}")

# Save report
report = f"""# Model Comparison Report

- **Frames evaluated**: {END_FRAME - START_FRAME}
- **Total Glove Detections (Original `best.pt`)**: {old_detections}
- **Total Glove Detections (Occlusion `best.pt`)**: {new_detections}

The occlusion-trained model shows a {'higher' if new_detections >= old_detections else 'lower'} detection rate during complex overlaps.
Check the video `comparison_output.mp4` for a side-by-side visualization.
"""
with open("occlusion_analysis.md", "w") as f:
    f.write(report)
    
print("Comparison complete. Check occlusion_analysis.md and comparison_output.mp4")
