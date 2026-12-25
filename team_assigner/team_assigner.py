from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    @staticmethod
    def shirt(frame, bbox):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        # Central torso, avoiding head, shorts, and grass at the box edges.
        left, right = np.clip([int(x1 + 0.25 * w), int(x1 + 0.75 * w)], 0, width)
        top, bottom = np.clip([int(y1 + 0.2 * h), int(y1 + 0.5 * h)], 0, height)
        crop = frame[top:bottom, left:right]
        if crop.size < 12:
            return None
        return np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)

    def assign(self, frames, players: list, stride: int) -> dict:
        samples, ids = [], []
        for i, frame in enumerate(frames):
            if i % stride:
                continue
            for pid, track in players[i].items():
                if track["role"] == "goalkeeper":
                    continue
                color = self.shirt(frame, track["bbox"])
                if color is not None:
                    ids.append(pid)
                    samples.append(color)
        if len(set(ids)) < 2 or len(np.unique(samples, axis=0)) < 2:
            return {}
        model = KMeans(n_clusters=2, random_state=0, n_init=10).fit(samples)
        # Stable numbering: lighter centre first.
        order = np.argsort(-model.cluster_centers_[:, 0])
        votes = defaultdict(Counter)
        for pid, label in zip(ids, model.labels_, strict=True):
            votes[pid][1 if label == order[0] else 2] += 1
        for group in players:
            for pid, track in group.items():
                vote = votes[pid]
                if track["role"] != "goalkeeper" and vote[1] != vote[2]:
                    track["team"] = 1 if vote[1] > vote[2] else 2
        colors = cv2.cvtColor(
            np.uint8(model.cluster_centers_[order])[None, :, :], cv2.COLOR_LAB2BGR
        )
        return {1: colors[0, 0].tolist(), 2: colors[0, 1].tolist()}
