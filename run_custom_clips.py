import os
import subprocess

print("Extracting 15:15 to 16:15...")
subprocess.run(["ffmpeg", "-y", "-ss", "00:15:15", "-i", "test_video.avi", "-t", "00:01:00", "-c:v", "copy", "-c:a", "copy", "custom_clip_1.avi"])

print("Extracting 16:50 to 17:50...")
subprocess.run(["ffmpeg", "-y", "-ss", "00:16:50", "-i", "test_video.avi", "-t", "00:01:00", "-c:v", "copy", "-c:a", "copy", "custom_clip_2.avi"])

custom_clips = ["custom_clip_1.avi", "custom_clip_2.avi"]

print("Starting Local Test Run on Custom Clips...")
for i, clip in enumerate(custom_clips):
    if not os.path.exists(clip):
        print(f"Skipping {clip} - Extraction failed.")
        continue
        
    print(f"\nProcessing {clip}...")
    
    # Backup existing input.avi if it exists
    if os.path.exists("input.avi"):
        os.rename("input.avi", "input_backup.avi")
        
    # Copy the current test clip to input.avi
    os.system(f"cp {clip} input.avi")
    
    # Run the pipeline
    subprocess.run(["python3", "pipeline_v1.py"])
    
    # Rename outputs so they aren't overwritten
    os.rename("output_analytics_v1.mp4", f"output_{clip.replace('.avi', '.mp4')}")
    os.rename("analytics_v1.csv", f"analytics_{clip.replace('.avi', '.csv')}")
    
    print(f"Finished {clip}! Output saved as output_{clip.replace('.avi', '.mp4')}")

# Cleanup
if os.path.exists("input.avi"):
    os.remove("input.avi")
if os.path.exists("input_backup.avi"):
    os.rename("input_backup.avi", "input.avi")

print("\nCustom clips processed!")
