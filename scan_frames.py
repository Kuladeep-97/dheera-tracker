import cv2
import os
import glob
from ultralytics import YOLO

model = YOLO("best.pt")
model.to("cpu")
frames = sorted(glob.glob("test_frames/frame_*.jpg"))

for frame_path in frames:
    frame = cv2.imread(frame_path)
    if frame is None: continue
    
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
                    
        minute = int(os.path.basename(frame_path).replace("frame_", "").replace(".jpg", "")) - 1
        print(f"Minute {minute:02d}: Left={gloves_left}, Right={gloves_right}")
