import cv2
import numpy as np


class ViewTransformer:
    def __init__(self, config, size):
        scale = np.array(size) / config["reference_size"]
        self.vertices = np.float32(np.array(config["image_points"]) * scale)
        target = np.float32(config["pitch_points"])
        for points in (self.vertices, target):
            if (
                points.shape != (4, 2)
                or not np.isfinite(points).all()
                or not cv2.isContourConvex(points)
            ):
                raise ValueError("Calibration needs four ordered corners of a convex area")
        self.matrix = cv2.getPerspectiveTransform(self.vertices, target)

    def transform_point(self, point, inverse=None):
        # Map current pixels back to the calibration frame before projecting.
        corrected = np.float32(point if inverse is None else (inverse @ [*point, 1])[:2])
        if cv2.pointPolygonTest(self.vertices, tuple(map(float, corrected)), False) < 0:
            return None
        return cv2.perspectiveTransform(corrected.reshape(1, 1, 2), self.matrix)[0, 0].tolist()

    def project(self, tracks: dict, transforms: list) -> None:
        for players, ball, transform in zip(
            tracks["players"], tracks["ball"], transforms, strict=True
        ):
            inverse = np.linalg.inv(transform)
            for player in players.values():
                x1, _, x2, y2 = player["bbox"]
                player["point"] = ((x1 + x2) / 2, y2)
                player["metres"] = self.transform_point(player["point"], inverse)
            if ball:
                x1, y1, x2, y2 = ball["bbox"]
                ball["point"] = ((x1 + x2) / 2, (y1 + y2) / 2)
                ball["metres"] = self.transform_point(ball["point"], inverse)
