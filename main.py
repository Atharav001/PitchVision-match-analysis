import argparse
from pathlib import Path

def analyze(source, output, model, cache_dir=None):
    from utils.video_utils import VideoFrames

    with VideoFrames(source) as frames:
        analyze_frames(frames, output, model, cache_dir)


def analyze_frames(video_frames, output, model, cache_dir):
    from utils import save_video
    from trackers import Tracker
    import numpy as np
    from team_assigner import TeamAssigner
    from player_ball_assigner import PlayerBallAssigner
    from camera_movement_estimator import CameraMovementEstimator
    from view_transformer import ViewTransformer
    from speed_and_distance_estimator import SpeedAndDistance_Estimator

    # Read Video
    fps = video_frames.fps

    # Initialize Tracker
    tracker = Tracker(str(model))

    tracks = tracker.get_object_tracks(video_frames, stub_path=cache_dir / "track_stubs.pkl" if cache_dir else None)
    # Get object positions 
    tracker.add_position_to_tracks(tracks)

    # camera movement estimator
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(video_frames, stub_path=cache_dir / "camera_movement_stub.pkl" if cache_dir else None)
    camera_movement_estimator.add_adjust_positions_to_tracks(tracks,camera_movement_per_frame)


    # View Trasnformer
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # Interpolate Ball Positions
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Speed and distance estimator
    speed_and_distance_estimator = SpeedAndDistance_Estimator(fps)
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Assign Player Teams
    team_assigner = TeamAssigner()
    first_team_frame = next((i for i, players in enumerate(tracks['players']) if len(players) >= 2), None)
    if first_team_frame is not None:
        team_assigner.assign_team_color(video_frames[first_team_frame], tracks['players'][first_team_frame])

    for frame_num, player_track in enumerate(tracks['players']):
        if first_team_frame is None:
            continue
        frame = video_frames[frame_num]
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(frame,
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team 
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    
    # Assign Ball Aquisition
    player_assigner =PlayerBallAssigner()
    team_ball_control= []
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num].get(1, {}).get('bbox')
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox) if ball_bbox and first_team_frame is not None else -1

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else 0)
    team_ball_control= np.array(team_ball_control)


    # Draw output 
    def annotated_frames():
        for index, frame in enumerate(video_frames):
            ## Draw object Tracks
            frames = tracker.draw_annotations([frame], tracks, team_ball_control, start=index)
            ## Draw Camera movement
            frames = camera_movement_estimator.draw_camera_movement(frames, camera_movement_per_frame, start=index)
            ## Draw Speed and Distance
            speed_and_distance_estimator.draw_speed_and_distance(frames, tracks, start=index)
            yield frames[0]

    # Save video
    save_video(annotated_frames(), str(output), fps)

def main():
    parser = argparse.ArgumentParser(description="Analyze one football clip or a directory of clips.")
    parser.add_argument("input", type=Path, nargs="?", default=Path("input_videos"))
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_videos"))
    parser.add_argument("--rebuild-cache", type=Path, metavar="DIR", help="Write fresh tracking and camera caches for a single clip.")
    args = parser.parse_args()
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    clips = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in extensions) if args.input.is_dir() else [args.input]
    if not clips or not all(p.is_file() for p in clips):
        parser.error(f"No input video found at {args.input}")
    if not args.model.is_file():
        parser.error(f"Missing detector {args.model}. See the model download in README.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.rebuild_cache:
        if len(clips) != 1:
            parser.error("--rebuild-cache requires a single clip")
        args.rebuild_cache.mkdir(parents=True, exist_ok=True)
    failures = []
    for clip in clips:
        output = args.output_dir / f"{clip.name}.annotated.avi"
        try:
            analyze(clip, output, args.model, args.rebuild_cache)
        except (ValueError, RuntimeError, OSError) as error:
            failures.append(f"{clip}: {error}")
        else:
            print(output)
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
