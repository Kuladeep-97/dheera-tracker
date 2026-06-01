import cv2
import numpy as np
import os
from ultralytics import YOLO

model = YOLO("best.pt")
model.to("cpu")

segments = ["segment_005.avi", "segment_010.avi", "segment_015.avi", "segment_020.avi", "segment_025.avi", "segment_030.avi", "segment_035.avi", "segment_003.avi", "segment_007.avi", "segment_012.avi"]
selected_clips = []
left_count = 0
right_count = 0

for seg in segments:
    if not os.path.exists(seg): continue
    cap = cv2.VideoCapture(seg)
    ret, frame = cap.read()
    if not ret: continue
    
    results = model.predict(frame, conf=0.15, verbose=False)[0]
    gloves_left = 0
    gloves_right = 0
    width = frame.shape[1]
    
    if results.masks is not None and len(results.masks.xy) > 0:
        for mask_xy in results.masks.xy:
            poly = np.array(mask_xy, dtype=np.int32)
            M = cv2.moments(poly)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                if cx < width / 2:
                    gloves_left += 1
                else:
                    gloves_right += 1
                    
    if gloves_left > 0 or gloves_right > 0:
        print(f"{seg} has activity! Left: {gloves_left}, Right: {gloves_right}")
        if gloves_left > 0 and left_count < 2:
            left_count += 1
            selected_clips.append(seg)
        elif gloves_right > 0 and right_count < 2:
            right_count += 1
            selected_clips.append(seg)
        elif len(selected_clips) < 5:
            selected_clips.append(seg)

    if len(selected_clips) == 5:
        break

print("Selected 5 clips:", selected_clips)
