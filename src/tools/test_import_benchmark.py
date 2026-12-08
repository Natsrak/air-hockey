# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.rl.evaluate import evaluate
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.train_ppo import load_config, make_env
from tools import import_benchmark


CAPTURE_ID = "a" * 32


def write_capture(capture, camera_format="MJPG", sampled_fps=30):
    video = capture / "rink-video"
    video.mkdir(parents=True)
    sampled = camera_format == "YUYV"
    fps = sampled_fps if sampled else 100
    metadata = dict(version=1, capture_id=CAPTURE_ID, width=800, height=400, fps=fps)
    if sampled:
        metadata.update(version=2, camera_format=camera_format, source_fps=120)
    (video / "metadata.json").write_text(json.dumps(metadata))
    events = [
        dict(event="trajectory_trace_started", version=1),
        dict(event="trajectory_video_started", capture_id=CAPTURE_ID),
        dict(event="trajectory_video_segment", video_segment=1,
             pixel_to_table_mm=[[0, 2, -40], [2, 0, -140], [0, 0, 1]]),
        dict(event="ready", vision_settings=dict(table=dict(width_mm=660.4, length_mm=1348.74),
             hsv=dict(ranges=[dict(lower=[0, 130, 30], upper=[4, 255, 255]),
                              dict(lower=[175, 130, 30], upper=[179, 255, 255])],
                      min_area_px2=250, min_circularity=.6, kernel_size=5))),
    ]
    sim = AirHockeyPhysics()
    state = sim.reset(puck_position=(.33, .74), puck_velocity=(0., -2.5), mallet_position=(.12, .2))
    count = math.ceil(.47 * fps)
    with (video / "frames.csv").open("w", newline="") as index, (video / "frames.mjpg").open("wb") as packets:
        writer = csv.writer(index)
        writer.writerow(("segment", "frame", "monotonic_s", "offset", "nbytes"))
        for index in range(count):
            frame = 1 + index * (120 // fps if sampled else 1)
            stamp = 100 + index / fps
            image = np.zeros((400, 800, 3), np.uint8)
            cv2.circle(image, (round((1000 * state["puck_y"] + 140) / 2),
                               round((1000 * state["puck_x"] + 40) / 2)), 13, (0, 0, 255), -1)
            _, packet = cv2.imencode(".jpg", image)
            writer.writerow((1, frame, stamp, packets.tell(), packet.nbytes))
            packets.write(packet.tobytes())
            events.append(dict(event="trajectory_mallet_state", video_segment=1, monotonic_s=stamp,
                               mallet=[.12, .2, .10, 0.]))
            n_steps = round((index + 1) * 500 / fps) - round(index * 500 / fps)
            state = sim.step(n_steps=n_steps)
    (capture / "trajectory.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    (capture / "complete.json").write_text(json.dumps(dict(version=1, capture_id=CAPTURE_ID, written_frames=count)))


def test_captured_goal_exports_and_enters_normal_ppo(tmp_path):
    capture = tmp_path / "trajectory-capture.test"
    write_capture(capture)
    review, episodes = import_benchmark.process(capture, tmp_path / "videos")
    assert len(episodes) == 1, review
    assert episodes[0]["evidence"] == "visible_crossing"
    assert Path(review["video"]).stat().st_size > 0
    config = load_config(Path("decision_making/rl/configs/match_2d_recorded.json"))
    config["environment_kwargs"]["recorded_episodes"] = [str(capture / "benchmark-report/episodes.jsonl")]
    env = make_env(config)
    try:
        observation, _ = env.reset(seed=1)
        assert observation[2:4] == pytest.approx(episodes[0]["puck_velocity"])
        assert observation[6:8] == pytest.approx([.1, 0.])
        # A contact flag must not turn a subsequent goal into a save.
        env.contact_count = 1
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(np.array([-.78, -.5]))
            done = terminated or truncated
        assert terminated and info["goals_conceded"] == 1 and info["contacted"]
        assert not info["is_success"]
        agent = PPOAgent(len(observation), env.action_space.shape[0], config)
        rows = []
        metrics = evaluate(agent, env, [5], episode_records=rows)
        assert "goal_conceded_rate" in metrics
        assert rows[0]["recorded_shot_id"].startswith(CAPTURE_ID)
    finally:
        env.close()


def test_download_latest_retries_after_failed_transfer(tmp_path, monkeypatch):
    capture = tmp_path / "source/trajectory-capture.new"
    write_capture(capture)
    output = tmp_path / "dest"
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: (
        "1 /home/jetson/benchmark-captures/trajectory-capture.old\n"
        "2 /home/jetson/benchmark-captures/trajectory-capture.new\n"))

    def fail(command, check):
        (Path(command[-1]) / capture.name).mkdir()
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        import_benchmark.download("jetson", None, output)
    assert list(output.iterdir()) == []

    def copy(command, check):
        assert command[-2].endswith(capture.name)
        shutil.copytree(capture, Path(command[-1]) / capture.name)

    monkeypatch.setattr(subprocess, "run", copy)
    assert import_benchmark.download("jetson", None, output) == output / capture.name
    monkeypatch.setattr(subprocess, "run", fail)
    assert import_benchmark.download("jetson", None, output) == output / capture.name


@pytest.mark.parametrize('fps', [30, 60])
def test_sampled_export_speed_updates_video_and_review_timestamps(tmp_path, fps):
    capture = tmp_path / "trajectory-capture.sampled"
    write_capture(capture, camera_format="YUYV", sampled_fps=fps)
    default_review, _ = import_benchmark.process(capture, tmp_path / "quarter-speed")
    review, _ = import_benchmark.process(capture, tmp_path / "half-speed", video_speed=.5)
    assert review["candidates"]
    assert review["playback_rate"] == .5
    assert default_review["playback_rate"] == .25
    assert review["candidates"][0]["end_mp4_s"] == pytest.approx(default_review["candidates"][0]["end_mp4_s"] / 2)
    video = cv2.VideoCapture(review["video"])
    try:
        assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(fps * .5)
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) == math.ceil(.47 * fps)
    finally:
        video.release()


@pytest.mark.parametrize("runner_failed", [False, True])
def test_recorder_only_publishes_cleanly_closed_captures(tmp_path, monkeypatch, runner_failed):
    from touchscreen.record_benchmark import record

    root = tmp_path / "captures"
    monkeypatch.setattr(shutil, "disk_usage", lambda *args: SimpleNamespace(free=10**10))

    class Runner:
        def wait(self):
            return 0

    def launch(command, **kwargs):
        log = Path(command[command.index("--log") + 1])
        capture = log.parent
        assert "--trace-trajectories" in command
        assert not (capture / "complete.json").exists()
        video = capture / "rink-video"
        video.mkdir()
        (video / "metadata.json").write_text(json.dumps(dict(capture_id=CAPTURE_ID)))
        events = [dict(event="trajectory_video_finished", written_frames=47, pending_frames=0, error=None)]
        if runner_failed:
            events.append(dict(event="stop_failed"))
        events.append(dict(event="session_complete"))
        log.write_text("".join(json.dumps(event) + "\n" for event in events))
        return Runner()

    monkeypatch.setattr(subprocess, "Popen", launch)
    status = record(tmp_path / "launch.sh", tmp_path / "model.npz", root, 30)
    assert status == int(runner_failed)
    assert bool(list(root.glob("*/complete.json"))) is not runner_failed
