"""Draw at the input resolution. OpenCV colours use blue, green, red order."""

import cv2
import numpy as np

INK = (35, 24, 13)
WHITE = (255, 255, 255)
MINT = (185, 255, 78)
GOLD = (61, 202, 255)


def annotate(frame, tracks, index, colors, control, offset, fps):
    h, w = frame.shape[:2]
    scale = min(w / 1920, h / 1080)

    def px(value):
        return max(1, round(value * scale))

    def text(label, x, y, size, color=WHITE, outline=False):
        point = (int(x), int(y))
        if outline:
            cv2.putText(frame, label, point, 0, size * scale, INK, px(5), cv2.LINE_AA)
        cv2.putText(frame, label, point, 0, size * scale, color, px(2), cv2.LINE_AA)

    for role in ("players", "referees"):
        for pid, person in tracks[role][index].items():
            x1, y1, x2, y2 = person["bbox"]
            x, y = int((x1 + x2) / 2), int(y2)
            keeper = person["role"] == "goalkeeper"
            color = GOLD if role == "referees" else colors.get(person.get("team"), (220, 180, 150))
            width = max(px(17), int((x2 - x1) * 0.78))
            cv2.ellipse(
                frame, (x, y), (width, max(2, width // 3)), 0, -40, 220, INK, px(6), cv2.LINE_AA
            )
            cv2.ellipse(
                frame, (x, y), (width, max(2, width // 3)), 0, -40, 220, color, px(4), cv2.LINE_AA
            )
            if role == "referees":
                continue
            if person.get("has_ball"):
                top = int(y1) - px(5)
                arrow = np.array([[x, top], [x - px(12), top - px(18)], [x + px(12), top - px(18)]])
                cv2.fillConvexPoly(frame, arrow, GOLD, cv2.LINE_AA)
                cv2.polylines(frame, [arrow], True, INK, px(2), cv2.LINE_AA)
            tag = f"G{pid}" if keeper else str(pid)
            tw = cv2.getTextSize(tag, 0, 0.58 * scale, px(2))[0][0] // 2
            cv2.rectangle(frame, (x - tw - px(6), y + px(9)), (x + tw + px(6), y + px(33)), INK, -1)
            text(tag, x - tw, y + px(28), 0.58, color)
            if "speed" in person:
                text(f"{person['speed']:.1f} km/h", x + px(22), y + px(26), 0.52, WHITE, True)
                text(f"{person['distance']:.1f} m", x + px(22), y + px(46), 0.52, WHITE, True)

    ball = tracks["ball"][index]
    if ball:
        point = tuple(map(round, ball["point"]))
        cv2.circle(frame, point, px(17), INK, px(6), cv2.LINE_AA)
        cv2.circle(frame, point, px(17), GOLD if ball["estimated"] else MINT, px(4), cv2.LINE_AA)

    strip = frame[: px(90)]
    cv2.addWeighted(strip, 0.16, np.full_like(strip, INK), 0.84, 0, strip)
    text("PITCHVISION", px(30), px(40), 0.94, MINT)
    text(f"{index / fps:05.2f} s    /    FRAME {index + 1}", px(31), px(72), 0.57)
    label = ("ESTIMATED" if ball["estimated"] else "DETECTED") if ball else "MISSING"
    text("BALL   " + label, px(390), px(40), 0.8, MINT if label == "DETECTED" else GOLD)
    text(f"Screen shift   {offset[0]:+.0f}, {offset[1]:+.0f} px", px(390), px(72), 0.58)
    known = control["team_1"] + control["team_2"]
    text("CONTROL   " + control["state"].replace("_", " ").upper(), px(860), px(40), 0.74)
    text(f"Assigned   {known} / {index + 1} frames", px(860), px(72), 0.58)
    for team in (1, 2):
        share = f"{100 * control[f'team_{team}'] / known:.1f}%" if known else "--"
        start = px(1350 + 272 * (team - 1))
        cv2.rectangle(frame, (start, px(20)), (start + px(9), px(70)), colors.get(team, WHITE), -1)
        text(f"TEAM {team}", start + px(26), px(35), 0.6)
        text(share, start + px(26), px(71), 0.92, colors.get(team, WHITE))
    return frame
