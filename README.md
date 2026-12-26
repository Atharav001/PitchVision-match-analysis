# PitchVision match analysis

PitchVision follows players, goalkeepers, referees and the ball in football footage from a single camera. It exports an annotated video and a JSON report showing where the detector saw the ball, when a team qualified for possession, and where pitch calibration supported a speed estimate.

[![Original footage alongside the annotated match](docs/preview.webp)](docs/comparison.mp4)

[Full comparison](docs/comparison.mp4) · [Annotated sample](detection/08fd33_4.mp4) · [Sample report](docs/sample-report.json)

## Development stages

| Stage | What changed | Why it mattered |
|---|---|---|
| 1. Reproduce the reference pipeline | Started from Abdullah Tarek’s football analysis project. The baseline combined YOLO detections, ByteTrack player IDs, shirt-color clustering and a four-point pitch calibration. | A single clip exercised the full path from pixels to player movement and possession estimates. |
| 2. Support batch runs | Added file and directory inputs, a fresh tracker for each clip, source frame-rate handling and annotated video output. | Several clips could be processed in one run without sharing player IDs or cached match data. |
| 3. Verify a complete match excerpt | Ran all 750 sample frames, rebuilt the tracking and camera caches, and published the detector, sample input and annotated video. | The project gained a repeatable example with a known input and inspectable output. |
| 4. Improve motion and possession estimates | Composed camera transforms across frames, smoothed continuous player tracks, voted on team colors across observations and limited ball interpolation to short gaps. Added content-keyed detection caching, regression tests and per-run reports. | Missing evidence became visible. A reviewer can distinguish a detected ball, an estimated location and a frame with no assigned team. |

[Batch runner](https://github.com/Atharav001/PitchVision-match-analysis/commit/c9a6896) · [Full sample run](https://github.com/Atharav001/PitchVision-match-analysis/commit/a01a4c7) · [Pipeline and evaluation update](https://github.com/Atharav001/PitchVision-match-analysis/commit/55aa073)

## Technologies and pipeline

| Step | Technology | Role |
|---|---|---|
| Detect | Ultralytics YOLO on PyTorch | Processes four frames per batch by default and returns class labels, confidence scores and bounding boxes. |
| Track | ByteTrack through Supervision | Associates people across frames. The highest-confidence ball box is selected separately. Gaps of up to five frames can be interpolated between observations. |
| Correct camera motion | OpenCV optical flow and RANSAC | Tracks background features outside player boxes and fits a shared translation, rotation and uniform zoom. |
| Measure movement | OpenCV homography and NumPy | Maps player foot positions into a calibrated region of the pitch, smooths continuous tracks and measures distance over elapsed time. |
| Assign teams and control | OpenCV LAB color conversion and scikit-learn K-means | Groups torso colors into two teams and votes by track ID. A nearby player must qualify on two consecutive frames before receiving control. |
| Render and report | OpenCV, Python and FFmpeg | The CLI writes an annotated AVI and JSON report. The demo script turns a completed run into the shareable MP4 comparison and WebP preview. |

For a different camera angle, supply four corresponding image and ground points in a copy of the configuration. Split footage at cuts. The default calibration covers a 23.32 × 68 m region in the sample view. [Configuration](config.json)

## Performance benchmarks

The published CPU run processed a **30-second, 1920 × 1080 clip containing 750 frames at 25 fps**. The detector used a 640-pixel inference setting. The table reports coverage over this clip. Processing throughput requires a wall-clock measurement, and accuracy requires labeled ground truth. Neither is recorded in this run. [Machine-readable benchmark](docs/sample-report.json)

| Measurement | Sample result |
|---|---:|
| Frames with a detected ball | 278 / 750 (37.1%) |
| Frames with an interpolated ball | 129 / 750 (17.2%) |
| Frames with a missing ball | 343 / 750 (45.7%) |
| Frames assigned to a team | 128 / 750 (17.1%) |
| Possession within those 128 assigned frames | Team 1 had 22 (17.19%) and Team 2 had 106 (82.81%) |
| Player observations with a speed estimate | 9,218 / 15,071 (61.2%), including goalkeeper observations in the denominator |
| Camera-motion steps with sufficient feature support | 749 / 749 |

The possession denominator matters. Team 2 qualified for 106 frames, equivalent to 4.24 seconds of the 30-second sample. The reported 82.81% describes its share of the time credited to either team.

## Reproduce the sample

Use Python 3.11 or 3.12 from the repository root. The published run used CPU PyTorch. Exact package versions are listed in [requirements.txt](requirements.txt).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p models input_videos
```

Download the detector to `models/best.pt` and the original sample to `input_videos/08fd33_4.mp4`. Both files are available in the [sample assets release](https://github.com/Atharav001/PitchVision-match-analysis/releases/tag/sample-assets-v1).

```sh
# Run the sample and save fresh detections
python main.py input_videos/08fd33_4.mp4 --rebuild-cache .cache

# Process a directory, reusing matching detections when available
python main.py input_videos --cache-dir .cache --config config.json --output-dir output_videos

# Run the regression suite
python -m unittest discover -s tests -v
```

Each input produces `<filename>.annotated.avi` and `<filename>.annotated.json`. The report records the video and model hashes, configuration, package versions and coverage counts. To rebuild the published comparison after the sample run, use [scripts/demo.sh](scripts/demo.sh).

## Study resources

These materials document the project’s technical starting point and experiments.

- **Reference implementation.** Abdullah Tarek’s project supplied the original football analysis pipeline and links to the pretrained checkpoint and sample footage. [Upstream football analysis repository](https://github.com/abdullahtarek/football_analysis)
- **Detection training.** The project notebook walks through dataset preparation and YOLO fine-tuning. The benchmark above uses the released checkpoint. [Football training notebook](training/football_training_yolo_v5.ipynb)
- **Team-color analysis.** The exploratory notebook shows how player crops and color clustering were investigated before becoming pipeline stages. [Color assignment notebook](development_and_analysis/color_assignement.ipynb)
- **Pipeline walkthrough.** The historical guide explains the original stages and their assumptions. The regression suite gives executable examples of the revised behavior. [Historical guide](Claude%20outputs/31d67b77-football-analysis-complete-guide-v3.html) · [Pipeline tests](tests/test_pipeline.py)
