import os
import subprocess

print("Extracting 15:15 to 18:15 (3 Minutes)...")
subprocess.run(["ffmpeg", "-y", "-ss", "00:15:15", "-i", "test_video.avi", "-t", "00:03:00", "-c:v", "copy", "-c:a", "copy", "new_clip_1.avi"])

print("Extracting 16:50 to 17:50 (1 Minute)...")
subprocess.run(["ffmpeg", "-y", "-ss", "00:16:50", "-i", "test_video.avi", "-t", "00:01:00", "-c:v", "copy", "-c:a", "copy", "new_clip_2.avi"])

clips = ["new_clip_1.avi", "new_clip_2.avi"]

for clip in clips:
    if not os.path.exists(clip):
        print(f"Skipping {clip}")
        continue
        
    print(f"\nProcessing {clip}...")
    
    os.system(f"cp {clip} input.avi")
    subprocess.run(["python3", "pipeline_v1.py"])
    
    mp4_name = clip.replace('.avi', '.mp4')
    os.rename("output_analytics_v1.mp4", f"temp_{mp4_name}")
    os.rename("analytics_v1.csv", f"analytics_{clip.replace('.avi', '.csv')}")
    
    # Fix codec
    subprocess.run(["ffmpeg", "-y", "-i", f"temp_{mp4_name}", "-vcodec", "libx264", "-preset", "fast", "-crf", "22", f"output_{mp4_name}"])
    os.remove(f"temp_{mp4_name}")
    
    print(f"Finished {clip}! Output saved as output_{mp4_name}")

if os.path.exists("input.avi"):
    os.remove("input.avi")
