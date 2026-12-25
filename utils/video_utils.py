import cv2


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


def save_video(ouput_video_frames, output_video_path, fps=24):
    height, width = ouput_video_frames[0].shape[:2]
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))
    try:
        if not out.isOpened():
            raise OSError(f"Could not create video: {output_video_path}")
        for frame in ouput_video_frames:
            out.write(frame)
    finally:
        out.release()
