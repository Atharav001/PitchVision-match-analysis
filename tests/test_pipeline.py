import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from camera_movement_estimator import CameraMovementEstimator
from detector import detections, fingerprint
from main import analyze, summarize
from player_ball_assigner import PlayerBallAssigner
from settings import DEFAULT_CONFIG, load_config
from speed_and_distance_estimator import SpeedAndDistanceEstimator
from team_assigner import TeamAssigner
from trackers import Tracker
from trackers.tracker import interpolate_ball_positions
from view_transformer import ViewTransformer

CONFIG = load_config(DEFAULT_CONFIG)


class GeometryTests(TestCase):
    def test_cumulative_flow_and_sign(self):
        image = np.random.default_rng(7).integers(0, 256, (320, 480, 3), dtype=np.uint8)
        frames = [np.roll(image, -5 * i, axis=1) for i in range(4)]
        camera = CameraMovementEstimator([0.2, 0.8])
        offsets, skipped = camera.estimate(frames, {"players": [{}] * 4, "referees": [{}] * 4})
        self.assertEqual(skipped, 0)
        np.testing.assert_allclose(offsets[-1][:2, 2], [-15, 0], atol=0.3)
        view = ViewTransformer(CONFIG, (1920, 1080))
        np.testing.assert_allclose(
            view.transform_point([685, 400], np.linalg.inv(offsets[-1])),
            view.transform_point([700, 400]),
            atol=0.03,
        )

    def test_rows_exclude_people_and_empty_flow(self):
        camera = CameraMovementEstimator([0.2, 0.8])
        mask = camera.feature_mask((100, 100), [{"bbox": [45, 5, 55, 11]}])
        self.assertTrue(mask[5, 12] and mask[97, 50])
        self.assertFalse(mask[50, 5] or mask[8, 50])
        self.assertIsNone(camera.step(mask * 0, mask * 0, mask))

    def test_calibration_and_scale(self):
        view = ViewTransformer(CONFIG, (960, 540))
        for image, target in zip(CONFIG["image_points"], CONFIG["pitch_points"], strict=True):
            np.testing.assert_allclose(view.transform_point(np.array(image) / 2), target, atol=1e-4)
        self.assertIsNone(view.transform_point([0, 0]))
        with self.assertRaises(ValueError):
            ViewTransformer({**CONFIG, "image_points": [[0, 0]] * 4}, (1920, 1080))

    def test_speed_with_short_and_exact_windows(self):
        estimator = SpeedAndDistanceEstimator(24, 5, 3)
        for count in (1, 6, 8, 751):
            players = [{1: {"metres": [i, 0]}} for i in range(count)]
            estimator.measure(players)
            if count == 1:
                self.assertNotIn("speed", players[0][1])
            else:
                self.assertAlmostEqual(players[-1][1]["speed"], 86.4)
                self.assertEqual(players[-1][1]["distance"], count - 1)

    def test_no_chords_across_gaps(self):
        players = [{1: {"metres": p}} for p in [[0, 0], [1, 0], None, [50, 0], [51, 0]]]
        SpeedAndDistanceEstimator(25, 5, 3).measure(players)
        self.assertEqual(players[-1][1]["distance"], 2)


class TrackingTests(TestCase):
    def test_best_ball_and_empty_frames(self):
        rows = [["ball", 0.9, [1] * 4], ["ball", 0.1, [2] * 4]]
        result = Tracker(25, CONFIG).get_object_tracks([[], rows, []])
        self.assertEqual(result["ball"][1]["bbox"], [1] * 4)
        self.assertFalse(result["ball"][0] or result["ball"][2])

    def test_interpolate_interior_short_gaps_only(self):
        balls = [
            {},
            {"bbox": [400] * 4},
            {},
            {},
            {"bbox": [430] * 4},
            {},
            {},
            {},
            {"bbox": [470] * 4},
            {},
        ]
        interpolate_ball_positions(balls, 2)
        self.assertEqual(balls[2]["bbox"], [410] * 4)
        self.assertEqual(balls[3]["bbox"], [420] * 4)
        self.assertTrue(balls[2]["estimated"])
        self.assertFalse(any(balls[j] for j in [0, 5, 6, 7, 9]))
        empty = [{}, {}]
        interpolate_ball_positions(empty, 9)
        self.assertEqual(empty, [{}, {}])

    def test_team_vote_overrules_first_bad_crop_and_ignores_keeper(self):
        frames = []
        for i in range(3):
            frame = np.zeros((50, 90, 3), np.uint8)
            frame[:, :30] = [0, 200, 0] if i == 0 else [245] * 3
            frame[:, 30:60] = [0, 200, 0]
            frames.append(frame)
        players = [
            {
                pid: {"bbox": [x, 0, x + 30, 50], "role": "goalkeeper" if pid == 3 else "player"}
                for pid, x in [(2, 0), (91, 30), (3, 60)]
            }
            for _ in frames
        ]
        TeamAssigner().assign(frames, players, 1)
        self.assertEqual(players[0][91]["team"], 2)
        self.assertEqual(players[0][2]["team"], 1)
        self.assertNotIn("team", players[0][3])
        self.assertIsNone(TeamAssigner.shirt(frame, [-20, 0, -1, 20]))

    def test_control_resets_and_denominator(self):
        players = [{i: {"team": i, "metres": [10 * i, 0]} for i in [1, 2]} for _ in range(7)]
        balls = [
            {"metres": [x, 0], "estimated": False} if x else {} for x in [0, 10, 10, 20, 20, 40, 0]
        ]
        tracks = {"players": players, "ball": balls, "referees": [{}] * 7}
        history = PlayerBallAssigner(CONFIG, 1920).assign(tracks)
        self.assertEqual(
            [h["state"] for h in history],
            ["missing", "pending", "team_1", "pending", "team_2", "loose", "missing"],
        )
        self.assertEqual(summarize(tracks, history, 25)["team_percent_of_assigned"], [50, 50])

    def test_fallback_threshold_scales_with_width(self):
        assigner = PlayerBallAssigner(CONFIG, 960)
        players = {1: {"point": [40, 40]}}
        self.assertEqual(assigner.nearest(players, {"point": [5, 40], "metres": None}), 1)
        self.assertIsNone(assigner.nearest(players, {"point": [4, 40], "metres": None}))


class PipelineTests(TestCase):
    def test_config_validation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            for override in (
                {"batch_size": 0},
                {"smooth_window": 2},
                {"camera_bands": [0.8, 0.5]},
                {"ball_gap": -1},
                {"confidence": 1.1},
                {"unknown_key": 1},
            ):
                path.write_text(json.dumps({**CONFIG, **override}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_synthetic_track_through_all_analysis_stages(self):
        rows = [
            ["player", 0.95, [430, 290, 470, 400]],
            ["player", 0.95, [700, 290, 740, 400]],
            ["ball", 0.9, [446, 396, 454, 404]],
        ]
        tracks = Tracker(25, CONFIG).get_object_tracks([rows] * 6)
        ViewTransformer(CONFIG, (1920, 1080)).project(tracks, [np.eye(3)] * 6)
        SpeedAndDistanceEstimator(25, 5, 3).measure(tracks["players"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[290:400, 430:470] = 255
        frame[290:400, 700:740] = [0, 160, 0]
        colors = TeamAssigner().assign([frame] * 6, tracks["players"], 2)
        history = PlayerBallAssigner(CONFIG, 1920).assign(tracks)
        report = summarize(tracks, history, 25)
        self.assertEqual(report["assigned_frames"], 5)
        self.assertEqual(report["team_percent_of_assigned"], [100, 0])
        self.assertEqual(report["player_boxes_with_speed"], 12)
        self.assertEqual(report["ball_frames"]["observed"], 6)
        self.assertEqual(len(colors), 2)

    @patch("detector.detect", return_value=[[]])
    def test_cache_invalidation(self, detect):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            video, model = cache / "video", cache / "model"
            video.write_bytes(b"v")
            model.write_bytes(b"m")

            def run(config=CONFIG):
                detections([None], model, fingerprint(video, model, config), cache)

            run()
            run()
            self.assertEqual(detect.call_count, 1)
            run({**CONFIG, "confidence": 0.5})
            video.write_bytes(b"v2")
            run()
            model.write_bytes(b"m2")
            run()
            self.assertEqual(detect.call_count, 4)

    @patch("detector.detect", return_value=[[] for _ in range(6)])
    def test_video_round_trip_without_detections(self, detect):
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / "input.avi", Path(directory) / "out.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 180))
            for _ in range(6):
                writer.write(np.zeros((180, 320, 3), np.uint8))
            writer.release()
            analyze(source, output, source, CONFIG)
            report = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(report["ball_frames"]["missing"], 6)
            self.assertIsNone(report["team_percent_of_assigned"])
            cap = cv2.VideoCapture(str(output))
            self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 15)
            self.assertEqual(sum(cap.read()[0] for _ in range(7)), 6)
            cap.release()
