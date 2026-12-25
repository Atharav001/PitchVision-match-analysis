#!/usr/bin/env bash
# Rebuild the README media using frames from the same analysis pass.
set -euo pipefail
input=input_videos/08fd33_4.mp4
analysis=output_videos/08fd33_4.mp4.annotated
mkdir -p docs detection
ffmpeg -v error -y -i "$analysis.avi" -an -c:v libx264 -preset veryfast -crf 24 \
    -pix_fmt yuv420p -movflags +faststart detection/08fd33_4.mp4
ffmpeg -v error -y -i "$input" -i "$analysis.avi" -filter_complex \
    '[0:v]scale=800:450[left];[1:v]scale=800:450[right];[left][right]hstack=shortest=1[out]' \
    -map '[out]' -an -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p \
    -movflags +faststart docs/comparison.mp4
ffmpeg -v error -y -i docs/comparison.mp4 -t 4 -vf 'fps=6,scale=1024:288' \
    -c:v libwebp_anim -quality 56 -loop 0 docs/preview.webp
cp "$analysis.json" docs/sample-report.json
