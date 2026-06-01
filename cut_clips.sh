#!/bin/bash
ffmpeg -y -ss 00:05:00 -i test_video.avi -t 00:01:00 -c:v copy -c:a copy test_clip_1.avi
ffmpeg -y -ss 00:15:00 -i test_video.avi -t 00:01:00 -c:v copy -c:a copy test_clip_2.avi
ffmpeg -y -ss 00:25:00 -i test_video.avi -t 00:01:00 -c:v copy -c:a copy test_clip_3.avi
ffmpeg -y -ss 00:35:00 -i test_video.avi -t 00:01:00 -c:v copy -c:a copy test_clip_4.avi
ffmpeg -y -ss 00:45:00 -i test_video.avi -t 00:01:00 -c:v copy -c:a copy test_clip_5.avi
