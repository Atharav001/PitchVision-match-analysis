from collections import Counter
from math import dist


class PlayerBallAssigner:
    def __init__(self, config, width):
        self.pixel_limit = config["possession_px"] * width / config["reference_size"][0]
        self.metre_limit = config["possession_m"]
        self.hold_frames = config["hold_frames"]

    def nearest(self, players, ball):
        # Compare candidates in the same units. Use feet, not box corners.
        key = "metres" if ball["metres"] is not None else "point"
        limit = self.metre_limit if key == "metres" else self.pixel_limit
        candidates = [
            (dist(p[key], ball[key]), pid) for pid, p in players.items() if p[key] is not None
        ]
        distance, pid = min(candidates, default=(float("inf"), None))
        return pid if distance <= limit else None

    def assign(self, tracks: dict) -> list[dict]:
        previous = None
        streak = 0
        totals = Counter()
        history = []
        for players, ball in zip(tracks["players"], tracks["ball"], strict=True):
            pid = self.nearest(players, ball) if ball else None
            streak = streak + 1 if pid is not None and pid == previous else 1
            previous = pid
            if not ball:
                state = "missing"
            elif pid is None:
                state = "loose"
            elif streak < self.hold_frames:
                state = "pending"
            else:
                players[pid]["has_ball"] = True
                state = {1: "team_1", 2: "team_2"}.get(players[pid].get("team"), "unclassified")
            totals[state] += 1
            history.append({"state": state, "team_1": totals["team_1"], "team_2": totals["team_2"]})
        return history
