import cv2
import json
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")
model.to("cpu")

# Load ports
with open("ports.json", "r") as f:
    ports_data = json.load(f)

# Extract polygons for Port 1 and Port 2
target_ports = ["port_1", "port_2"]
port_polygons = {}
for port in ports_data:
    if port["id"] in target_ports:
        port_polygons[port["id"]] = np.array(port["polygon"], dtype=np.int32)

cap = cv2.VideoCapture("test_video.avi")
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps != fps: fps = 30.0

frame_skip = int(fps * 30) # Check every 30 seconds
frame_count = 0

found_port_1_2 = []

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Precompute masks
port_masks = {}
for p_id, poly in port_polygons.items():
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    port_masks[p_id] = mask

while frame_count < fps * 60 * 60: # Check up to 60 mins
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
    ret, frame = cap.read()
    if not ret: break
    
    results = model.predict(frame, conf=0.15, verbose=False)[0]
    
    if results.masks is not None and len(results.masks.xy) > 0:
        for mask_xy in results.masks.xy:
            glove_poly = np.array(mask_xy, dtype=np.int32)
            glove_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(glove_mask, [glove_poly], 255)
            
            for p_id, p_mask in port_masks.items():
                intersection = cv2.bitwise_and(glove_mask, p_mask)
                if cv2.countNonZero(intersection) > 100:
                    minute = frame_count / fps / 60
                    print(f"FOUND {p_id} insertion at {minute:.2f} min (Frame {frame_count})")
                    found_port_1_2.append(minute)
                    
    frame_count += frame_skip

print("Finished scanning for Port 1 and Port 2:", found_port_1_2)
