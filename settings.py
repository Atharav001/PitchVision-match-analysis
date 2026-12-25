"""Public settings accepted by the command-line runner."""

import json
import math
from pathlib import Path
from typing import TypedDict


class Settings(TypedDict):
    confidence: float
    iou: float
    image_size: int
    batch_size: int
    track_threshold: float
    track_buffer: int
    match_threshold: float
    ball_gap: int
    possession_px: float
    possession_m: float
    hold_frames: int
    speed_window: int
    smooth_window: int
    team_stride: int
    camera_bands: list[float]
    reference_size: list[int]
    image_points: list[list[float]]
    pitch_points: list[list[float]]


DEFAULT_CONFIG = Path(__file__).with_name("config.json")


def load_config(path: Path) -> Settings:
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or config.keys() != Settings.__required_keys__:
        raise ValueError("Supply a complete config using the keys in config.json")
    for key, kind in Settings.__annotations__.items():
        value = config[key]
        if kind is int and (type(value) is not int or value < (0 if key == "ball_gap" else 1)):
            raise ValueError(f"Invalid integer for {key}")
        if kind is float and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"Invalid number for {key}")
    for key in ("confidence", "iou", "track_threshold", "match_threshold"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    top, bottom = config["camera_bands"]
    if not 0 < top < bottom < 1:
        raise ValueError("Use row fractions 0 < top < bottom < 1")
    if len(config["reference_size"]) != 2 or min(config["reference_size"]) <= 0:
        raise ValueError("Invalid calibration size")
    if min(config["possession_px"], config["possession_m"]) <= 0:
        raise ValueError("Possession thresholds must be positive")
    if config["smooth_window"] % 2 == 0:
        raise ValueError("Use an odd smooth_window")
    return config
