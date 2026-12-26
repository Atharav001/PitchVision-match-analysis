# PitchVision

Football match analysis from a single camera. PitchVision tracks players and officials, marks the ball, and estimates team control. Within a calibrated area of the pitch, it also estimates player speed and distance.

## Match preview

**Input footage on the left · PitchVision predictions on the right**

[![Synchronized match footage showing the original camera view on the left and player IDs, ball location, speed estimates and possession on the right](docs/preview.webp)](docs/comparison.mp4)

[Watch the full comparison](docs/comparison.mp4) · [Download the original input](https://github.com/Atharav001/PitchVision-match-analysis/releases/download/sample-assets-v1/08fd33_4.mp4) · [View the annotated output](detection/08fd33_4.mp4)

The preview shows the opening four seconds. The full comparison pairs all 750 frames from the same 30-second clip. On the prediction side, the number under each player is a tracking ID. A mint ring marks a detected ball, a gold ring marks an interpolated position, and a gold arrow marks the player who meets the control rule.

## Inside the analysis

| Component | Technology | What it does |
|---|---|---|
| Object detection | Ultralytics YOLO, PyTorch | Locates players, goalkeepers, referees and the ball in batches of frames. |
| Player tracking | ByteTrack, Supervision | Associates people across frames so each track can accumulate movement and possession observations. |
| Team assignment | OpenCV, scikit-learn | Samples shirt colors in LAB space, clusters them with K-means and combines votes across each player’s track. |
| Camera and pitch geometry | OpenCV, NumPy | Follows background features with optical flow, fits camera motion with RANSAC and maps player foot positions onto the pitch using a planar homography. |
| Ball control and movement | Python, NumPy | Fills short gaps between ball sightings, checks proximity to players over consecutive frames and estimates speed from smoothed ground positions. |
| Video and data export | OpenCV, FFmpeg | Writes an annotated video and a JSON summary per clip. FFmpeg produces the side-by-side demo. |

## Sample results

The detector processed every frame of a **1920 × 1080** clip recorded at **25 fps**. These figures describe how much of the footage supported each estimate.

| Measure | Result |
|---|---:|
| Ball directly detected | 278 of 750 frames |
| Ball location estimated between sightings | 129 frames |
| Ball location missing | 343 frames |
| Team control assigned | 128 of 750 frames (17.1%) |
| Player observations with a speed estimate | 9,218 of 15,071 (61.2%) |

Of the 128 frames with assigned control, Team 1 accounted for 22 and Team 2 for 106. The overlay shows this coverage alongside each team’s share so the split can be interpreted in context.

## Run locally

Use Python 3.11 or 3.12. From the repository root, create an environment and install the pinned dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p models input_videos
```

Download [the model and sample clip](https://github.com/Atharav001/PitchVision-match-analysis/releases/tag/sample-assets-v1). Place `best.pt` in `models/` and `08fd33_4.mp4` in `input_videos/`.

```sh
# Analyze one clip
python main.py input_videos/08fd33_4.mp4

# Analyze a folder and reuse matching detections
python main.py input_videos --cache-dir .cache --output-dir output_videos

# Run the test suite
python -m unittest discover -s tests -v
```

Each run writes `<filename>.annotated.avi` and `<filename>.annotated.json` to the output directory. Folder mode accepts MP4, MOV, AVI, MKV and M4V inputs.

**Using your own footage.** For a new camera angle, set four corresponding image and pitch landmarks in a copy of [config.json](config.json) and pass it with `--config`. Split clips at camera cuts. Speed and distance estimates depend on that calibration, and player IDs can change after a long occlusion.
