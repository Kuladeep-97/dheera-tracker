import cv2
import json
import numpy as np
from ultralytics import YOLO

video_path = "test_video.avi"
model = YOLO("best.pt")

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

# Check every 5 seconds
frame_skip = int(fps * 5)
frame_count = 0

activity = []

while True:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
    ret, frame = cap.read()
    if not ret:
        break
        
    results = model.predict(frame, conf=0.15, verbose=False)[0]
    
    if results.masks is not None and len(results.masks.xy) > 0:
        timestamp = frame_count / fps
        
        # Calculate centroids of detected gloves
        gloves_left = 0
        gloves_right = 0
        width = frame.shape[1]
        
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
            activity.append({"time": timestamp, "left": gloves_left, "right": gloves_right})
            print(f"Activity at {timestamp/60:.1f} min: Left={gloves_left}, Right={gloves_right}")

    frame_count += frame_skip

with open("activity_log.json", "w") as f:
    json.dump(activity, f)
print("Activity scanning complete.")
