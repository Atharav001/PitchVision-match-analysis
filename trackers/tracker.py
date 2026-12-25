"""Associate people across frames and keep ball observations separate from estimates."""

import numpy as np
import supervision as sv


def interpolate_ball_positions(balls: list[dict], max_gap: int) -> None:
    previous = None
    for index, ball in enumerate(balls):
        if not ball:
            continue
        if previous is not None and 0 < index - previous - 1 <= max_gap:
            start = np.array(balls[previous]["bbox"])
            delta = np.array(ball["bbox"]) - start
            for j in range(previous + 1, index):
                box = start + delta * ((j - previous) / (index - previous))
                balls[j] = {"bbox": box.tolist(), "estimated": True}
        previous = index


class Tracker:
    def __init__(self, fps, config):
        self.tracker = sv.ByteTrack(
            frame_rate=round(fps),
            track_activation_threshold=config["track_threshold"],
            lost_track_buffer=config["track_buffer"],
            minimum_matching_threshold=config["match_threshold"],
        )
        self.max_gap = config["ball_gap"]

    def get_object_tracks(self, detections: list) -> dict:
        tracks = {"players": [], "referees": [], "ball": []}
        classes = ["player", "goalkeeper", "referee"]
        for rows in detections:
            players, referees = {}, {}
            people = [row for row in rows if row[0] in classes]
            candidates = [row for row in rows if row[0] == "ball"]
            ball = {}
            if candidates:
                _, score, box = max(candidates, key=lambda row: row[1])
                ball = {"bbox": box, "confidence": score, "estimated": False}
            objects = sv.Detections(
                xyxy=np.asarray([row[2] for row in people], dtype=np.float32).reshape(-1, 4),
                confidence=np.asarray([row[1] for row in people], dtype=np.float32),
                class_id=np.asarray([classes.index(row[0]) for row in people], dtype=int),
            )
            for box, _, score, cls, track_id, _ in self.tracker.update_with_detections(objects):
                group = referees if classes[cls] == "referee" else players
                group[int(track_id)] = {
                    "bbox": box.tolist(),
                    "role": classes[cls],
                    "confidence": float(score),
                }
            tracks["players"].append(players)
            tracks["referees"].append(referees)
            tracks["ball"].append(ball)
        interpolate_ball_positions(tracks["ball"], self.max_gap)
        return tracks
