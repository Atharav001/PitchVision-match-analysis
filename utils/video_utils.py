from itertools import chain

import cv2


class VideoFrames:
    """Read sequential frames on demand, seeking only when a new pass starts."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.next_index = 0
        if self.count < 1 or not self.fps > 0:
            self.cap.release()
            raise ValueError(f"Invalid video: {path}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cap.release()

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index != self.next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            raise ValueError(f"Unable to decode frame {index}")
        self.next_index = index + 1
        return frame


def read_video(video_path, include_fps=False):
    cap = cv2.VideoCapture(video_path)
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Could not decode video: {video_path}")
    if include_fps and not fps > 0:
        raise ValueError(f"Missing frame rate: {video_path}")
    return (frames, fps) if include_fps else frames


def save_video(output_video_frames, output_video_path, fps=24):
    frames = iter(output_video_frames)
    first = next(frames)
    height, width = first.shape[:2]
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))
    try:
        if not out.isOpened():
            raise OSError(f"Could not create video: {output_video_path}")
        for frame in chain((first,), frames):
            if frame.shape != first.shape:
                raise ValueError("Frame dimensions changed during encoding")
            out.write(frame)
    finally:
        out.release()
