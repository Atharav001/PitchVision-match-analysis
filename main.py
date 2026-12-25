"""Offline football analysis for one clip or a directory of clips."""

import argparse
import json
from collections import Counter
from pathlib import Path

from camera_movement_estimator import CameraMovementEstimator
from detector import detections, fingerprint
from player_ball_assigner import PlayerBallAssigner
from render import annotate
from settings import DEFAULT_CONFIG, Settings, load_config
from speed_and_distance_estimator import SpeedAndDistanceEstimator
from team_assigner import TeamAssigner
from trackers import Tracker
from utils.video_utils import VideoFrames, save_video
from view_transformer import ViewTransformer

EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def summarize(tracks, history, fps):
    states = Counter(entry["state"] for entry in history)
    counts = [states["team_1"], states["team_2"]]
    observed = sum(bool(b) and not b["estimated"] for b in tracks["ball"])
    estimated = sum(bool(b) and b["estimated"] for b in tracks["ball"])
    return {
        "frames": len(history),
        "fps": fps,
        "seconds": len(history) / fps,
        "player_boxes_including_keepers": sum(map(len, tracks["players"])),
        "referee_boxes": sum(map(len, tracks["referees"])),
        "ball_frames": {
            "observed": observed,
            "estimated": estimated,
            "missing": len(history) - observed - estimated,
        },
        "control_frames": dict(states),
        "assigned_frames": sum(counts),
        "team_percent_of_assigned": [round(100 * n / sum(counts), 2) for n in counts]
        if sum(counts)
        else None,
        "player_boxes_with_speed": sum(
            "speed" in p for group in tracks["players"] for p in group.values()
        ),
    }


def analyze(
    source: Path, output: Path, model: Path, config: Settings, cache_dir=None, rebuild=False
):
    with VideoFrames(source) as frames:
        height, width = frames[0].shape[:2]
        fps = frames.fps
        view = ViewTransformer(config, (width, height))
        speed = SpeedAndDistanceEstimator(fps, config["speed_window"], config["smooth_window"])
        metadata = fingerprint(source, model, config)
        rows = detections(frames, model, metadata, cache_dir, rebuild)
        tracks = Tracker(fps, config).get_object_tracks(rows)
        camera = CameraMovementEstimator(config["camera_bands"])
        transforms, skipped = camera.estimate(frames, tracks)
        center = [width / 2, height / 2, 1.0]
        offsets = [((matrix @ center) - center)[:2].tolist() for matrix in transforms]
        view.project(tracks, transforms)
        del rows
        speed.measure(tracks["players"])
        colors = TeamAssigner().assign(frames, tracks["players"], config["team_stride"])
        history = PlayerBallAssigner(config, width).assign(tracks)
        summary = summarize(tracks, history, fps)
        report = {
            **metadata,
            **summary,
            "team_colors_bgr": colors,
            "camera_steps_without_support": skipped,
            "final_screen_shift_px": offsets[-1],
        }
        annotated = (
            annotate(frame, tracks, i, colors, history[i], offsets[i], fps)
            for i, frame in enumerate(frames)
        )
        save_video(annotated, str(output), fps)
        output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("input_videos"))
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_videos"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument(
        "--cache-dir", type=Path, help="Reuse or create matching detection JSON files"
    )
    cache.add_argument(
        "--rebuild-cache", type=Path, metavar="DIR", help="Force fresh detection and cache writes"
    )
    args = parser.parse_args()
    clips = (
        sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if args.input.is_dir()
        else [args.input]
    )
    if not clips or not all(p.is_file() for p in clips):
        parser.error(f"No input video found at {args.input}")
    if not args.model.is_file():
        parser.error(f"Missing detector {args.model}. See the model download in README.md.")
    try:
        config = load_config(args.config)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for clip in clips:
        output = args.output_dir / f"{clip.name}.annotated.avi"
        try:
            analyze(
                clip,
                output,
                args.model,
                config,
                args.cache_dir or args.rebuild_cache,
                args.rebuild_cache is not None,
            )
        except (ValueError, RuntimeError, OSError) as error:
            failures.append(f"{clip}: {error}")
        else:
            print(output)
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
