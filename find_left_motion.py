import cv2
import os

found = []

for i in range(15):
    seg = f"segment_{i:03d}.avi"
    if not os.path.exists(seg): continue
    
    cap = cv2.VideoCapture(seg)
    ret, frame1 = cap.read()
    if not ret: continue
    
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    
    # We only care about the left side (Port 1 and 2 area)
    left_x_max = int(frame1.shape[1] * 0.3)
    
    motion_frames = 0
    
    # Check 100 frames
    for _ in range(100):
        ret, frame2 = cap.read()
        if not ret: break
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        diff = cv2.absdiff(gray1[:, :left_x_max], gray2[:, :left_x_max])
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        if cv2.countNonZero(thresh) > 5000:
            motion_frames += 1
            
        gray1 = gray2
        
    if motion_frames > 20:
        print(f"{seg} HAS MAJOR LEFT SIDE MOTION!")
        found.append(seg)
    else:
        print(f"{seg} left motion: {motion_frames} frames")
        
print("Segments with left port activity:", found)
