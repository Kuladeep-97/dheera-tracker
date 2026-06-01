#!/bin/bash

# Process Clip 1
cp custom_clip_1.avi input.avi
python3 pipeline_v1.py
mv output_analytics_v1.mp4 temp_output_1.mp4
ffmpeg -y -i temp_output_1.mp4 -vcodec libx264 -preset fast -crf 22 output_custom_clip_1_fixed.mp4
rm temp_output_1.mp4

# Process Clip 2
cp custom_clip_2.avi input.avi
python3 pipeline_v1.py
mv output_analytics_v1.mp4 temp_output_2.mp4
ffmpeg -y -i temp_output_2.mp4 -vcodec libx264 -preset fast -crf 22 output_custom_clip_2_fixed.mp4
rm temp_output_2.mp4

echo "Done! Videos are ready and fixed."
