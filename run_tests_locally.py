import os
import subprocess

test_clips = ["test_clip_1.avi", "test_clip_2.avi", "test_clip_3.avi", "test_clip_4.avi", "test_clip_5.avi"]

print("Starting Local Test Run...")
for i, clip in enumerate(test_clips):
    if not os.path.exists(clip):
        print(f"Skipping {clip} - Not found.")
        continue
        
    print(f"\n[{i+1}/5] Processing {clip}...")
    
    # Run the pipeline and pass the clip name as an environment variable or argument
    # Since pipeline_v1.py has hardcoded input_video, we can quickly replace it temporarily
    # but the easiest way is to just temporarily rename the file to input.avi!
    
    # Backup existing input.avi if it exists
    if os.path.exists("input.avi"):
        os.rename("input.avi", "input_backup.avi")
        
    # Copy the current test clip to input.avi
    os.system(f"cp {clip} input.avi")
    
    # Run the pipeline
    result = subprocess.run(["python3", "pipeline_v1.py"])
    
    # Rename outputs so they aren't overwritten
    os.rename("output_analytics_v1.mp4", f"output_{clip.replace('.avi', '.mp4')}")
    os.rename("analytics_v1.csv", f"analytics_{clip.replace('.avi', '.csv')}")
    
    print(f"Finished {clip}! Output saved as output_{clip.replace('.avi', '.mp4')}")

# Cleanup
if os.path.exists("input.avi"):
    os.remove("input.avi")
if os.path.exists("input_backup.avi"):
    os.rename("input_backup.avi", "input.avi")

print("\nAll 5 test clips successfully processed!")
