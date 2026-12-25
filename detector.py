"""Batch inference and optional content-addressed JSON cache."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(video, model, config):
    return {
        "schema": 1,
        "video_sha256": checksum(video),
        "model_sha256": checksum(model),
        "config": config,
        "packages": {
            p: version(p)
            for p in (
                "ultralytics",
                "torch",
                "torchvision",
                "opencv-python",
                "supervision",
                "numpy",
                "scikit-learn",
            )
        },
    }


def detect(frames, model: Path, config: dict) -> list:
    from ultralytics import YOLO

    detector = YOLO(str(model))
    if not {"player", "referee", "ball"} <= set(detector.names.values()):
        raise ValueError(f"Expected the football checkpoint, got {detector.names}")
    batch = config["batch_size"]
    rows = []
    for start in range(0, len(frames), batch):
        results = detector.predict(
            frames[start : start + batch],
            conf=config["confidence"],
            iou=config["iou"],
            imgsz=config["image_size"],
            verbose=False,
        )
        for result in results:
            rows.append(
                [
                    [result.names[int(cls)], score, box]
                    for *box, score, cls in result.boxes.data.tolist()
                ]
            )
        if len(rows) % 20 == 0 or len(rows) == len(frames):
            print(f"Detected {len(rows)}/{len(frames)}", flush=True)
    return rows


def detections(frames, model, metadata, cache_dir=None, rebuild=False):
    if cache_dir is None:
        return detect(frames, model, metadata["config"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"detections-{key}.json"
    if path.exists() and not rebuild:
        data = json.loads(path.read_text())
        if data["metadata"] == metadata and len(data["frames"]) == len(frames):
            return data["frames"]
    rows = detect(frames, model, metadata["config"])
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"metadata": metadata, "frames": rows}, allow_nan=False))
    temp.replace(path)
    return rows
