from collections import defaultdict
from math import dist

import numpy as np


class SpeedAndDistanceEstimator:
    """Measure non-overlapping chords, restarting after any missing position."""

    def __init__(self, fps, window, smooth):
        if fps <= 0 or window < 1 or smooth < 1 or smooth % 2 != 1:
            raise ValueError("Use positive FPS and windows, with an odd smoothing window")
        self.fps = fps
        self.window = window
        self.radius = smooth // 2

    def measure(self, players: list[dict]) -> None:
        runs = {}
        totals = defaultdict(float)
        for frame in [*players, {}]:
            valid = {pid for pid, p in frame.items() if p["metres"] is not None}
            for pid in runs.keys() - valid:
                totals[pid] = self._measure_run(runs.pop(pid), totals[pid])
            for pid in valid:
                runs.setdefault(pid, []).append(frame[pid])

    def _measure_run(self, run, total):
        points = np.array([entry["metres"] for entry in run])

        # Symmetric windows shrink at the edges to avoid moving endpoints.
        def smoothed(i):
            radius = min(self.radius, i, len(run) - 1 - i)
            return points[i - radius : i + radius + 1].mean(axis=0)

        for start in range(0, len(run) - 1, self.window):
            end = min(start + self.window, len(run) - 1)
            length = dist(smoothed(start), smoothed(end))
            speed = length * 3.6 * self.fps / (end - start)
            for j in range(start, end + 1):
                run[j]["speed"] = speed
                run[j]["distance"] = total + length * (j - start) / (end - start)
            total += length
        return total
