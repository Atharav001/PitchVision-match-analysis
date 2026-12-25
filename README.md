# PitchVision · Football match analysis

**How much can we learn from a single broadcast camera?** PitchVision finds players, keepers, referees and the ball. It follows people between frames, groups shirts into teams and estimates ball control. Inside a calibrated part of the pitch, it also estimates speed and distance.

### Original footage on the left · PitchVision on the right

[![Synchronized preview of the original match alongside player IDs, ball markers, speeds and estimated team control](docs/preview.webp)](https://github.com/Atharav001/PitchVision-match-analysis/raw/refs/heads/main/docs/comparison.mp4)

[Full 30-second comparison](https://github.com/Atharav001/PitchVision-match-analysis/raw/refs/heads/main/docs/comparison.mp4) · [1080p detections](https://github.com/Atharav001/PitchVision-match-analysis/raw/refs/heads/main/detection/08fd33_4.mp4) · [Original clip](https://drive.google.com/file/d/1t6agoqggZKx6thamUuPAIdN_1zR9v9S_/view) · [Run report](docs/sample-report.json)

The preview loops the first four seconds. Both halves of the full comparison use the same 750 frames in the same order. Click the preview to open or download the full video.

| Mark on the right | How to read it |
|---|---|
| Number under a player | A temporary tracking ID. It can change after an overlap or a long absence. |
| Arc under the feet | Shirt cluster colour for a player, gold for a referee, muted blue for an unassigned player. A G prefix identifies a keeper. |
| Mint or gold ball ring | Mint means YOLO returned a ball box. Gold means the software filled a short gap. A missing ball gets no ring. |
| Gold arrow above a person | The same nearby track passed the control rule on consecutive frames. |
| km/h and m | Estimated speed and accumulated measured distance for this ID. Blank means there is insufficient calibrated data. |
| Screen shift | Where the original image centre has moved, in pixels. The top bar also shows the time, ball state, current control and running team shares. |

[Sample findings](#sample-findings) · [Run locally](#run-locally) · [Before and after](#before-and-after) · [Parameters](#parameters) · [Interview questions](#interview-questions)

## Sample findings

The sample is 30 seconds of 1920 × 1080 video at 25 frames per second. The detector ran on **every frame** using the linked checkpoint on CPU. The figures below come from the [machine-readable report](docs/sample-report.json).

**Only 128 of 750 frames (17.1%) met the team-control rule.** The percentages describe those 128 frames. They are too sparse to draw a conclusion about which club dominated the match.

| Measurement | Result on the sample |
|---|---|
| Tracked people | 15,071 player boxes including goalkeepers and 2,002 referee boxes |
| Ball observed | 278 frames (37.1%). Two frames had two candidates each, giving 280 raw ball boxes. |
| Ball estimated | 129 frames (17.2%) in short gaps |
| Ball missing | 343 frames (45.7%) with no safe interpolation |
| Team control | Team 1 (green) had 22 frames, or 17.19% of assigned frames. Team 2 (light shirts) had 106, or 82.81%. |
| Frames without team credit | 343 missing, 237 loose, 33 pending and 9 unclassified |
| Motion coverage | 9,218 player boxes with a speed estimate. All 749 camera steps met the minimum feature support rule. |

**What changed on the same detections?** Replaying the baseline's tracker, ball filling and nearest-player rule on these raw boxes produced ball coordinates for all 750 frames. It found a nearby player on 515 frames and reused the previous team on the other 235. The updated pipeline draws the ball on 407 frames and never extends a team's credit through missing evidence. The smaller count comes from changing the rules. The detector weights stayed the same.

A player visible for ten frames contributes ten boxes. The counts measure **coverage**. To claim accuracy we would need manually labelled frames, identities and ball ownership for comparison.

## Run locally

Use Python 3.11 or 3.12. The published example used Python 3.12 and CPU PyTorch. Run from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The CPU wheel command is for Linux. For a GPU or another platform, use the matching [PyTorch installation](https://pytorch.org/get-started/locally/) before installing the remaining packages. On Windows use `.venv\Scripts\activate`.

1. Save the [football checkpoint](https://drive.google.com/file/d/1DC2kCygbBWUKheQ_9cFziCsYVSRw6axK/view) as `models/best.pt`. Only load model files you trust. PyTorch checkpoints can contain executable Python objects.
2. Save the [unannotated input](https://drive.google.com/file/d/1t6agoqggZKx6thamUuPAIdN_1zR9v9S_/view) as `input_videos/08fd33_4.mp4`. The similarly named file in `detection/` already contains graphics.
3. Compare `sha256sum models/best.pt input_videos/08fd33_4.mp4` with the two SHA-256 fingerprints in the [sample report](docs/sample-report.json). A different hash means the file contents differ.
4. Run one of the following commands.

```sh
# Fresh inference on the sample and save raw boxes for later use
python main.py input_videos/08fd33_4.mp4 --rebuild-cache .cache

# Reuse a matching cache or create it if absent
python main.py input_videos/08fd33_4.mp4 --cache-dir .cache

# Process a directory in filename order with fresh tracking state per clip
python main.py input_videos --model models/best.pt --config config.json --output-dir output_videos

# Run the tests without the checkpoint or sample video
python -m unittest discover -s tests -v

# Optional, rebuild this README's MP4 files, WebP preview and report after the sample run
# Requires Bash and FFmpeg with libx264 and libwebp_anim
bash scripts/demo.sh
```

The CLI accepts MP4, MOV, AVI, MKV and M4V in directory mode. Each input produces `<filename>.annotated.avi` (silent XVID at the source frame rate) and `<filename>.annotated.json` (counts, configuration, package versions and hashes). Omitting both cache flags runs inference from scratch without writing a cache. The demo script overwrites the sample media.

**Using another camera** — Copy [config.json](config.json) and pass it with `--config`. Pick four visible ground landmarks in the first frame and enter their pixel coordinates and corresponding measured pitch coordinates in the same order around the shape. Set the reference width and height to that calibration image. Test on another known pitch marking. Rescaling works for a resize of the same view. A new camera angle, crop or cut needs new calibration. Split footage at camera cuts.

## Before and after

The baseline is [commit a01a4c7](https://github.com/Atharav001/PitchVision-match-analysis/tree/a01a4c7e37f1e8f123417ec2bfa8ac277d9f39ad). The [project guide](Claude%20outputs/31d67b77-football-analysis-complete-guide-v3.html) describes an earlier tutorial, including its known issues I-1 through I-8. The table compares the actual code in that commit with this version.

**Already present in the baseline** — The CLI could process a directory, decode frames on demand, write incrementally and read the source FPS. It guarded the first unknown possession frame (I-2), skipped zero-duration speed windows (I-3) and could handle an entirely missing ball. It had a requirements file, Python cache ignores and a training notebook that reads `ROBOFLOW_API_KEY` from the environment.

| Stage and implementation | Earlier behaviour | Current behaviour and reason |
|---|---|---|
| 1 · [Read video](utils/video_utils.py) | Indexed frames were decoded on demand. YOLO processed 20 at a time. | Keeps the multi-pass reader, defaults to batches of four and checks output dimensions. Smaller batches lower peak image memory. Raw boxes and per-frame records still grow with clip length (I-7). |
| 2 · [Detect](detector.py) | Detector settings lived inside the tracker. | YOLO returns class, confidence and four box coordinates. The separate detector validates class names, reports progress and exposes confidence, image size, batch size and overlap settings. The pretrained weights are unchanged. |
| 3 · [Track](trackers/tracker.py) | The keeper class was overwritten as player. Ball boxes entered the tracker even though the ball was handled separately. | ByteTrack associates people only, keeps the keeper role and scales its lost-track buffer to clip FPS. A track is one hypothesis about a person across frames. |
| 4 · Ball gaps | The last ball box won. Interpolation plus backfill could give a ball position before the first sighting, after the last and through long gaps. | Select the highest confidence ball per frame. Only fill bounded gaps of up to five frames. Keep an estimated flag and leave the rest missing. This avoids drawing a long imaginary pass. |
| 5 · [Camera motion](camera_movement_estimator/camera_movement_estimator.py) | Feature masks selected fixed columns, including the pitch. The largest movement over 5 px won. A single old-minus-new step was subtracted from each position. | Select top and bottom rows, mask tracked people and fit a shared motion from many background points. Compose motion across frames and apply the inverse. Small pans accumulate and one moving player has less influence (I-1, I-8). |
| 6 · [Pitch mapping](view_transformer/view_transformer.py) | Fixed 1080p vertices and integer-rounded points. Ball interpolation replaced the ball's projected data. | Scale and validate ordered calibration points. Project floating-point foot centres and ball centres after filling gaps and correcting camera movement. Outside the polygon the metric position stays unknown. |
| 7 · [Player motion](speed_and_distance_estimator/speed_and_distance_estimator.py) | A five-frame chord could cross a missing middle frame. The window's final distance appeared at its start. | Split each ID into continuous valid runs. Smooth endpoints locally, measure each chord and distribute distance through the interval. Include the final partial window using its actual duration. Resume totals without bridging blind spots. |
| 8 · [Teams](team_assigner/team_assigner.py) | Two pixel clusters and a corner vote estimated shirt colour. One frame set the team centres. The first crop fixed an ID's team, with ID 91 forced onto Team 1. | Clip the torso crop to image bounds, take its median Lab colour, cluster samples from across the clip and vote by ID. Ignore keepers when learning shirt colours. Empty crops, tied votes and unknown teams receive no forced label. |
| 9 · [Ball control](player_ball_assigner/player_ball_assigner.py) | A ball within 70 pixels of a lower box corner selected a player. The previous team kept credit indefinitely when nobody qualified. | Compare the ball to the nearest foot centre in metres when calibrated or in scaled pixels otherwise. Require consecutive evidence. Count missing, loose, pending and unclassified frames separately. |
| 10 · [Display](render.py) | Fixed 1080p panels and repeated scans of the entire possession history. | Scale graphics to the frame, distinguish observed and estimated balls, and update two team counters once per frame. Counting across N frames now takes O(N) work instead of O(N²). |
| 11 · [Cache and report](detector.py) | Optional pickle stubs had fixed names. The CLI normally recomputed tracks. | An opt-in JSON cache keys raw detections by input, model, config, package versions and schema. A hit still reruns tracking and downstream logic. The main pipeline never loads legacy pickles. Each run saves a JSON summary (I-4). |
| 12 · [Configuration](config.json) and [tests](tests/test_pipeline.py) | Camera geometry, masks and many thresholds lived in separate modules. Dependency ranges allowed versions to drift. | One settings file, pinned direct packages, corrected method names, numeric regression tests and a synthetic video round trip address I-5 and I-6. |

### Follow one frame through the pipeline

1. **Detection** answers “where is it?” A bounding box `[x1, y1, x2, y2]` runs from the upper left to the lower right. Pixels start at the top left. A player box `[480, 300, 520, 400]` has a foot centre of `(500, 400)`.
2. **Tracking** answers “which person was this a moment ago?” ByteTrack predicts a box using a Kalman filter, then matches detections by overlap and confidence. Lower scores get a second chance to continue a track. The ball is selected separately because there is normally one match ball.
3. **Ball interpolation** draws a straight path between nearby observations. If the ball's x coordinate is 400 in frame 1 and 430 in frame 4, frames 2 and 3 get 410 and 420. This calculation is applied to all four box coordinates. A bounce or curved pass can break the assumption.
4. **Camera correction** answers “would a stationary object have moved on screen?” If a landmark moves 5 pixels left in each of three steps, its screen shift is −15 px. A point now at x = 685 maps back to 700. For zoom or rotation the program uses an inverse matrix instead of simple subtraction.
5. **Perspective** answers “where is that on the grass?” A homography maps a flat patch in the first image onto a rectangle in metres. A player near the camera spans more pixels per metre than a distant player. The same mapping is unreliable for an airborne ball.
6. **Movement** uses straight-line ground distance. Travelling 1.2 m over five frame intervals at 25 FPS takes 0.2 s. Speed is 1.2 ÷ 0.2 × 3.6 = **21.6 km/h**. The accumulated distance is the sum of valid segments for this ID.
7. **Team control** combines the nearest qualifying ID with its shirt vote. If Team 1 has 30 assigned frames and Team 2 has 20 out of 100 total, the display reads 60% and 40% with 50/100 assigned. The other 50 frames remain visible in the coverage count.

## Parameters

The [default configuration](config.json) contains the following settings. Tune on labelled clips from several matches and reserve separate footage for evaluation. A visually pleasing overlay can hide a poor threshold.

| Key | Default | Meaning and trade-off |
|---|---|---|
| `confidence` | 0.10 | Minimum YOLO score. A low cutoff keeps weak ball candidates and also admits more false alarms. A score is a ranking signal, not a measured probability of correctness. |
| `iou` | 0.70 | Overlap threshold for non-maximum suppression (NMS). A lower value removes more overlapping boxes and can merge nearby players. |
| `image_size` | 640 | Target inference size in pixels. Ultralytics resizes and pads to the network stride. Larger images can preserve small balls at greater compute cost. |
| `batch_size` | 4 | Frames per model call. Larger batches need more memory. All frames are processed. |
| `track_threshold` | 0.25 | ByteTrack's high-score split. In Supervision 0.25.1 a new ID also has to clear an extra 0.10 margin. Scores above 0.10 and below the split can help continue existing tracks. |
| `track_buffer` | 30 | Lost-track allowance at 30 FPS, scaled by the tracker. At 25 FPS the default keeps a lost track for about 25 frames. Waiting longer can reconnect players or create false matches. |
| `match_threshold` | 0.80 | Maximum first-pass matching cost after combining overlap and confidence. Higher cost tolerance permits weaker matches. This differs from the detector's IoU threshold. |
| `ball_gap` | 5 | Maximum count of consecutive missing frames to interpolate between two observations. At 25 FPS, five missing frames span 0.20 s of missing footage. Set to 0 to disable filling. |
| `possession_m` | 2.0 | If the ball projects inside the calibrated region, compare only players with a valid projected foot point. The nearest must be within this many metres. A player just outside the boundary can be missed. |
| `possession_px` | 70 | Fallback radius when the ball is outside the region. Scaled by width, so a 960-pixel image uses 35 px. It remains sensitive to depth. |
| `hold_frames` | 2 | Consecutive frames required for the same nearest person. The first is pending. Higher settings reduce brief flips and may miss one-touch passes. Estimated ball positions can qualify. |
| `speed_window` | 5 | Number of frame intervals per speed measurement. Longer windows reduce jitter and hide rapid changes or turns. |
| `smooth_window` | 3 | Odd moving-average width for positions at chord endpoints. Shrinks symmetrically at run boundaries. Use 1 for no smoothing. |
| `team_stride` | 10 | Sample torso colours every tenth frame. A smaller step gives short tracks more votes at a CPU cost. |
| `camera_bands` | [0.18, 0.88] | Search the upper 18% and lower 12% of image rows for background details. Avoid score graphics, moving displays and large crowds where possible. |
| `reference_size` | [1920, 1080] | Width and height of the calibration image, also used for pixel threshold scaling. |
| `image_points` | (110,1035), (265,275), (910,260), (1640,915) | Four pixel landmarks in perimeter order on the reference frame. They define the valid area. |
| `pitch_points` | (0,68), (0,0), (23.32,0), (23.32,68) | The same four points in metres. The inherited rectangle covers a **23.32 × 68 m strip**, only part of the pitch. Its real-world accuracy has not been surveyed. |

<details>
<summary>Inside the algorithms — smaller constants and their purpose</summary>

- **Camera features.** A five-pixel margin around tracked people is excluded. Work at a maximum width of 960 pixels and scale fitted motion back to input coordinates. Shi–Tomasi finds up to 180 corners, with quality 0.01 relative to the best corner, 8 px minimum spacing and a 5 px neighbourhood. Corners provide texture in two directions, making them easier to follow than a long straight edge.
- **Lucas–Kanade optical flow.** Compare 21 × 21 patches over pyramid levels 0 through 3. Coarse images capture larger shifts and finer images refine the result. Stop after 20 iterations or a change below 0.03. Accept tracks with successful status and error below 25.
- **RANSAC.** Random sample consensus repeatedly fits a model and counts points agreeing with it. Here the model allows horizontal and vertical translation, rotation and a shared zoom factor. Use a 1.5 working-pixel tolerance and require at least five inliers and 40% support. Otherwise reuse the previous transform and increment `camera_steps_without_support`. Re-detect features for each pair of frames.
- **Matrix order.** If S maps the previous image to the current one, cumulative motion is Cᵢ = Sᵢ × Cᵢ₋₁, starting at identity. Project a current point using H × inverse(Cᵢ), where H is the first-frame homography. Homogeneous coordinates add a third component so translation and projection work as matrix multiplication. Divide by the final third component to return to 2D.
- **Shirt sampling.** Use 25–75% of the box width and 20–50% of its height. Skip crops with fewer than four pixels. OpenCV converts BGR (blue, green, red) to Lab. L measures lightness, a and b describe colour differences. The median reduces the influence of small logos and stray grass. K-means uses two clusters, ten initialisations and random seed 0. Team 1 has the lighter cluster centre. Club names require an external mapping.
- **Counters.** `missing` means no ball. `loose` means no eligible feet in range. `pending` means the holder lacks consecutive evidence. `unclassified` means a person qualifies but lacks a team, including keepers. `team_1` and `team_2` are the only states in the percentage denominator. With no assigned frames, percentages are null and the overlay shows dashes.

</details>

## Interview questions

**How would you describe the project in 30 seconds?**

“I used a football-specific YOLO model to find people and the ball, then ByteTrack to follow people across frames. Shirt colours give me two team groups. Background features tell me how the camera moved, and four pitch landmarks let me measure movement in metres within a small region. I report when the ball is missing and show how much footage supports the possession split.”

**Which parts use machine learning?**

YOLO is a supervised neural network trained on labelled boxes. K-means is unsupervised and learns two shirt groups from this clip. ByteTrack combines motion prediction and association. Optical flow, geometry and the control rule use mathematical models and thresholds. This run uses existing weights. No training took place.

**Which model did you actually run?**

The linked checkpoint identifies its architecture as `yolov5l6u` with four classes. The [training notebook](training/football_training_yolo_v5.ipynb) is a separate experiment starting from `yolov5x.pt` for 100 epochs at image size 640. An epoch is one pass over the training set. Fine-tuning adapts an existing network to labelled examples. The notebook alone does not establish the training history of the downloaded weights.

**What are YOLO, IoU and NMS?**

YOLO means “You Only Look Once”. The network proposes object locations and class scores in one forward pass. Intersection over Union is the shared area of two boxes divided by their combined area. NMS keeps a strong box and removes weaker overlapping duplicates of the same class. Tracking uses overlap again to link boxes across time.

**Why use ByteTrack if YOLO already detects people?**

YOLO processes each image independently. A Kalman filter predicts where a moving box should appear and corrects the prediction using observations. ByteTrack matches boxes to those predictions, giving weak detections a second chance during occlusion, when a person is partly hidden. An ID switch occurs if one person's track is assigned to another. Re-identification would compare appearance to reconnect people after longer gaps.

**Why separate camera motion from perspective?**

The first problem is time. A stationary line slides across the image during a pan. The second is depth. A metre on the far side occupies fewer pixels. Camera correction brings each frame into a common view. A planar homography then converts that view into ground coordinates. A 3 × 3 homography has eight independent values because an overall scale cancels. Four non-degenerate point pairs supply two constraints each. Use extra landmarks to check error.

**Why is the ball difficult?**

At 640 input size the ball may occupy only a few pixels. Motion blur, occlusion and white boots create misses or false positives. Picking the highest score can still jump to a different object. Compare larger inference sizes or tiled crops against the same labelled test frames. Both cost time. A trajectory filter could reject implausible jumps but might reject a real kick.

**Can you call this true possession or total running distance?**

These are estimates. Proximity cannot prove a touch. The nearest person might be defending, and the ball might be in the air. Distance excludes missing and out-of-region segments, is split by ID changes and uses straight lines that cut corners. Noise and camera drift can also inflate it. Very short final windows are particularly sensitive.

**How would you evaluate it?**

| Question | Evidence to collect |
|---|---|
| Are the boxes right? | Label held-out frames by class. Precision = correct detections / all detections. Recall = correct detections / all labelled objects. Average precision summarizes the precision–recall curve. mAP averages AP over classes, with the IoU criteria stated explicitly. |
| Are IDs stable? | Label trajectories and count ID switches. IDF1 balances identity precision and recall. HOTA combines detection and association quality across overlap thresholds. |
| Are the teams and control right? | Map clusters to actual clubs. Label holders and loose balls, report per-state errors and the fraction of frames assigned. Compare observed-only and interpolated frames separately. |
| Are metres and speeds credible? | Measure projection error on landmarks excluded from calibration and compare synchronized speeds to trusted GPS data. Report mean absolute error, the average size of an error regardless of direction. |
| Can it run live? | Measure end-to-end frames per second and peak memory on the target hardware. The current offline passes use future observations for ball gaps, shirt votes and speed. Live operation needs buffers, a latency budget and incremental decisions. |

**How did you test the changes?**

The [tests](tests/test_pipeline.py) cover a known synthetic pan, calibration scaling, a 1 m per frame track at 24 FPS (86.4 km/h), gaps, 751 frames, the highest scoring ball, short interpolation, bad crops, team voting, keeper handling, control accounting, cache invalidation and a six-frame video with no detections. The real clip exercises the detector and rendering together. Synthetic tests check arithmetic and edge cases. A labelled benchmark is still needed for accuracy claims.

**What would you improve next?**

Start with manually labelled ball frames and independent pitch landmarks. Use them to judge whether a larger detector input and automatic pitch-line calibration improve the weak points. Then evaluate re-identification and split long matches into shot-aware segments. The current camera model can drift with strong perspective changes or cuts, and two colour clusters can fail on similar kits or deep shadows.

## Credits

Built on [Abdullah Tarek's football analysis project](https://github.com/abdullahtarek/football_analysis) and its linked detector and sample clip. The [historical guide](Claude%20outputs/31d67b77-football-analysis-complete-guide-v3.html), notebooks and old stubs are retained for reference. Use this README, the current source and the sample report for the implemented behaviour.
