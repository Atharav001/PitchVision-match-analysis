"""Estimate screen motion from background features relative to frame zero."""

import cv2
import numpy as np


class CameraMovementEstimator:
    def __init__(self, bands):
        self.top, self.bottom = bands

    def feature_mask(self, shape, people):
        height, width = shape
        mask = np.zeros(shape, np.uint8)
        mask[: round(self.top * height), :] = 255
        mask[round(self.bottom * height) :, :] = 255
        for person in people:
            x1, y1, x2, y2 = map(int, person["bbox"])
            cv2.rectangle(mask, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), 0, -1)
        return mask

    def step(self, previous, current, mask):
        points = cv2.goodFeaturesToTrack(
            previous, maxCorners=180, qualityLevel=0.01, minDistance=8, blockSize=5, mask=mask
        )
        if points is None:
            return None
        new, status, error = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if new is None:
            return None
        valid = (status.ravel() == 1) & (error.ravel() < 25)
        if valid.sum() < 5:
            return None
        # One similarity transform models pan, rotation and uniform zoom.
        matrix, inliers = cv2.estimateAffinePartial2D(
            points[valid], new[valid], method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        if matrix is None or inliers.sum() < 5 or inliers.mean() < 0.4:
            return None
        return np.vstack((matrix, [0.0, 0.0, 1.0]))

    def estimate(self, frames, tracks: dict) -> tuple[list, int]:
        first = frames[0]
        height, width = first.shape[:2]
        ratio = min(1, 960 / width)
        size = (round(width * ratio), max(1, round(height * ratio)))
        scale = np.diag([size[0] / width, size[1] / height, 1.0])
        inverse_scale = np.linalg.inv(scale)

        def grayscale(frame):
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        previous = grayscale(first)
        transforms = [np.eye(3)]
        missing = 0
        for i in range(1, len(frames)):
            current = grayscale(frames[i])
            people = [*tracks["players"][i - 1].values(), *tracks["referees"][i - 1].values()]
            mask = self.feature_mask((height, width), people)
            step = self.step(
                previous, current, cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            )
            if step is None:
                missing += 1
                transforms.append(transforms[-1])
            else:
                # Return to original pixels, then compose frame 0 -> i-1 -> i.
                transforms.append(inverse_scale @ step @ scale @ transforms[-1])
            previous = current
        return transforms, missing
