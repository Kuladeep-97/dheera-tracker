import cv2
import json
import numpy as np
import os
from ultralytics import YOLO

model = YOLO("best.pt")
model.to("cpu")

with open("ports.json", "r") as f:
    ports_data = json.load(f)

target_ports = ["port_1", "port_2"]
port_polygons = {}
for port in ports_data:
    if port["id"] in target_ports:
        port_polygons[port["id"]] = np.array(port["polygon"], dtype=np.int32)

found_clips = []

# Precompute masks for a 2304x1296 frame (typical size from test_video.avi)
width, height = 2304, 1296
port_masks = {}
for p_id, poly in port_polygons.items():
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    port_masks[p_id] = mask

for i in range(40):
    seg = f"segment_{i:03d}.avi"
    if not os.path.exists(seg): continue
    
    cap = cv2.VideoCapture(seg)
    ret, frame = cap.read()
    if not ret: continue
    
    results = model.predict(frame, conf=0.15, verbose=False)[0]
    
    if results.masks is not None and len(results.masks.xy) > 0:
        for mask_xy in results.masks.xy:
            glove_poly = np.array(mask_xy, dtype=np.int32)
            glove_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(glove_mask, [glove_poly], 255)
            
            for p_id, p_mask in port_masks.items():
                intersection = cv2.bitwise_and(glove_mask, p_mask)
                if cv2.countNonZero(intersection) > 10:
                    print(f"FOUND {p_id} insertion in {seg}!")
                    if seg not in found_clips:
                        found_clips.append(seg)

print("Finished scanning! Found clips with Port 1/2:", found_clips)
