"""Check the offline report against coefficients from the Pico planner."""
import csv
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from tools.compare_trajectories import Plan, compare, main


GANTRY = Path(__file__).resolve().parents[1] / 'refactor-movement' / 'gantry'


@pytest.fixture
def pico_plan(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('C++ compiler required for planner parity')
    binary = tmp_path / 'trace-plan'
    source = """
#include <cstdio>
#include "trajectory_trace.h"

int main() {
    Limits limits = {2500, 10000, 0, 700, 0, 700};
    Trajectory tr{};
    if (planMove({100, 250}, {20, -10}, {220, 320}, {120, 30},
                 .5f, limits, &tr) != PLAN_OK) return 1;

    for (int i = 0; i < tr.n; ++i) {
        char hex[81];
        encodeTracePiece(tr.piece[i], hex);
        std::puts(hex);
    }
    for (float elapsed : {0.f, .25f, tr.arriveS,
                          (tr.arriveS + tr.endS) / 2, tr.endS}) {
        Vec2 pos, vel;
        tr.eval(elapsed, &pos, &vel);
        std::printf("%.9g %.9g %.9g %.9g %.9g\\n", elapsed, pos.x, pos.y, vel.x, vel.y);
    }
}
"""
    subprocess.run([compiler, '-std=c++17', '-include', 'initializer_list', '-I', str(GANTRY),
                    '-x', 'c++', '-', str(GANTRY / 'trajectory.cpp'), '-o', str(binary)],
                   input=source, text=True, check=True, capture_output=True)
    output = subprocess.check_output([str(binary)], text=True).splitlines()
    trace = dict(version=1, rx_us=50_000_000_000, start_us=50_000_004_000, pieces=output[:3])
    return trace, [list(map(float, sample.split())) for sample in output[3:]]


def test_schedule_sampling_matches_pico_evaluator(pico_plan):
    trace, samples = pico_plan
    plan = Plan.decode(trace)
    assert plan.handoff_s == pytest.approx(.004)
    assert plan.stop_s > plan.arrival_s
    for elapsed, x, y, vx, vy in samples:
        position, velocity = plan.evaluate(elapsed)
        assert position == pytest.approx((x, y), abs=.0001)
        assert velocity == pytest.approx((vx, vy), abs=.0001)


def decision(ident, **fields):
    return dict(event='decision', decision_id=ident, monotonic_s=10.,
                queue_requested_monotonic_s=10., action=[0., 0., 0., 0., 0.], model_xy_m=[.220, .320],
                model_velocity_m_s=[.12, .03], model_duration_s=.504, **fields)


def lifecycle(event, decision_id, **fields):
    return dict(event=event, decision_id=decision_id, move_id=7, connection_generation=1, **fields)


def make_capture(tmp_path, events):
    path = tmp_path / 'capture.jsonl'
    with path.open('w') as stream:
        stream.write(json.dumps(dict(event='trajectory_trace_started', version=1)) + '\n')
        for event in events:
            stream.write(json.dumps(event) + '\n')
    return path


def test_csv_and_plot_show_the_committed_path(tmp_path, pico_plan):
    pytest.importorskip('matplotlib')
    trace, _ = pico_plan
    events = [
        decision(1),
        lifecycle('trajectory_dispatch', 1, monotonic_s=10.005,
                  packet=dict(id=7, cmd='MOVE', x_mm=220., y_mm=320., v_mm_ms=.123693,
                              angle_rad=.244978, t_ms=504., trace_trajectory=True)),
        lifecycle('trajectory_reply', 1, reply=dict(id=7, status='ACCEPTED', t_ms=504.,
                                                    trajectory=trace)),
        lifecycle('trajectory_reply', 1, reply=dict(id=7, status='PREEMPTED')),
        decision(2, timing_skipped='contact_too_soon'),
    ]
    capture = make_capture(tmp_path, events)
    output = tmp_path / 'report'
    assert main([str(capture), '--output-dir', str(output), '--plot-decision', '1']) == 0
    with (output / 'decisions.csv').open() as stream:
        accepted, skipped = csv.DictReader(stream)
    assert accepted['completion'] == 'preempted'
    assert float(accepted['queue_delay_ms']) == pytest.approx(5.)
    assert float(accepted['scheduled_x_mm']) == pytest.approx(220.)
    assert float(accepted['scheduled_vx_mm_s']) == pytest.approx(120.)
    assert float(accepted['model_duration_error_ms']) == pytest.approx(0.)
    assert float(accepted['stop_x_mm']) > 220.
    assert skipped['reason'] == 'contact_too_soon'
    assert skipped['scheduled_x_mm'] == ''
    assert (output / 'decision-1.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')


def test_interrupted_capture_keeps_accepted_move_with_unknown_completion(tmp_path):
    events = [
        decision(1),
        lifecycle('trajectory_dispatch', 1, monotonic_s=10.005,
                  packet=dict(id=7, cmd='MOVE', x_mm=220., y_mm=320., v_mm_ms=0., t_ms=0.)),
        lifecycle('trajectory_reply', 1, reply=dict(id=7, status='ACCEPTED', t_ms=500.)),
    ]
    capture = make_capture(tmp_path, events)
    with capture.open('a') as stream:
        stream.write('{"event":')
    comparison, = compare(capture)
    assert comparison.outcome == 'accepted'
    assert comparison.completion == 'unknown'
    assert comparison.trace_error == 'missing trajectory payload'
    assert comparison.row()['scheduled_x_mm'] is None
    output = tmp_path / 'report'
    assert main([str(capture), '--output-dir', str(output)]) == 0
    assert sorted(path.name for path in output.iterdir()) == ['decisions.csv']


def test_empty_capture_has_csv_header_and_no_plot(tmp_path):
    capture = make_capture(tmp_path, [])
    output = tmp_path / 'report'
    assert main([str(capture), '--output-dir', str(output)]) == 0
    with (output / 'decisions.csv').open() as stream:
        reader = csv.DictReader(stream)
        assert 'decision_id' in reader.fieldnames
        assert list(reader) == []
    assert sorted(path.name for path in output.iterdir()) == ['decisions.csv']


def test_overlay_geometry_projects_targets_and_braking(pico_plan):
    pytest.importorskip('cv2')
    import numpy as np
    from tools.compare_trajectories import Comparison
    from tools.trajectory_video_overlay import APPROACH, BRAKE, MODEL, geometry

    trace, _ = pico_plan
    item = Comparison(decision(1), plan=Plan.decode(trace))
    table_to_pixel = np.array([[0., .5, 10.], [.5, 0., 20.], [0., 0., 1.]])
    paths, markers = geometry(item, table_to_pixel)
    approach, brake = paths
    assert approach[1] == APPROACH
    assert brake[1] == BRAKE
    assert approach[0][0].tolist() == [135, 70]
    assert approach[0][-1].tolist() == brake[0][0].tolist() == [170, 130]
    model = next(pixel for pixel, color, _ in markers if color == MODEL)
    assert model.tolist() == [170, 130]


def test_video_playback_keeps_source_frames_despite_capture_jitter():
    pytest.importorskip('cv2')
    from tools.trajectory_video_overlay import Frame, playback

    frames = [Frame(1, number, stamp, 0, 4)
              for number, stamp in ((1, 10.), (2, 10.024), (3, 10.026), (5, 10.1))]
    assert list(playback(frames, 40)) == [*frames[:3], None, frames[3]]

    sampled = [Frame(segment, number, stamp, 0, 4) for segment, number, stamp in
               ((1, 1, 10.), (1, 5, 10.04), (1, 9, 10.068), (2, 1, 10.14))]
    assert list(playback(sampled, 30, sampled=True)) == [*sampled[:3], None, sampled[3]]


def test_sampled_overlay_keeps_decisions_between_saved_frames(tmp_path):
    pytest.importorskip('cv2')
    from tools.compare_trajectories import Comparison
    from tools.trajectory_video_overlay import Frame, align

    (tmp_path / 'frames.mjpg').write_bytes(bytes(8))
    frames = [Frame(1, 1, 10., 0, 4), Frame(1, 5, 10.04, 4, 4)]
    action = decision(1, video_segment=1, video_frame=3)
    item = Comparison(action)
    events = [dict(event='trajectory_video_started', capture_id='sample'),
              dict(event='trajectory_video_segment', video_segment=1,
                   pixel_to_table_mm=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]), action]
    _, changes, missing = align(tmp_path, events, [item], frames, 'sample', sampled=True)
    assert changes == {1: [(3, item)]}
    assert missing == 0


@pytest.mark.parametrize(('model_name', 'extra_height', 'limit_trip'), [
    (None, 0, False),
    ('puck.npz', 0, False),
    ('xy_selfplay_seed402_task047_step000196608.npz', 24, False),
    (None, 0, True),
])
def test_export_camera_video_with_clear_gap_and_segment_restart(
    tmp_path, pico_plan, capsys, monkeypatch, model_name, extra_height, limit_trip,
):
    cv2 = pytest.importorskip('cv2')
    pytest.importorskip('matplotlib')
    import numpy as np

    from tools.trajectory_video_overlay import PANEL_HEIGHT, align, read_index

    labels = []
    recovery_labels = []
    put_text = cv2.putText

    def record_text(image, text, position, *args):
        if text.startswith('Policy: '):
            labels.append((text, position))
        if text.startswith('Limit recovery'):
            recovery_labels.append(text)
        return put_text(image, text, position, *args)

    monkeypatch.setattr(cv2, 'putText', record_text)
    trace, _ = pico_plan
    camera = tmp_path / 'footage'
    camera.mkdir()
    metadata = dict(version=1, capture_id='sample-rink', width=320, height=240, fps=8)
    (camera / 'metadata.json').write_text(json.dumps(metadata))
    image = np.full((240, 320, 3), 40, dtype=np.uint8)
    success, jpeg = cv2.imencode('.jpg', image)
    assert success
    payload = jpeg.tobytes()
    stamps = [(1, 1, 10.), (1, 2, 10.125), (2, 1, 10.5), (2, 2, 10.625)]
    if limit_trip:
        stamps.insert(2, (1, 3, 10.25))  # Real footage after play resumes, before a new decision.
    with (camera / 'frames.mjpg').open('wb') as raw, (camera / 'frames.csv').open('w', newline='') as index:
        writer = csv.writer(index)
        writer.writerow(('segment', 'frame', 'monotonic_s', 'offset', 'nbytes'))
        for segment, frame, stamp in stamps:
            writer.writerow((segment, frame, stamp, raw.tell(), len(payload)))
            raw.write(payload)

    def segment(ident, offset):
        return dict(event='trajectory_video_segment', video_segment=ident,
                    pixel_to_table_mm=[[2, 0, offset], [0, 2, 0], [0, 0, 1]])

    packet = dict(id=7, cmd='MOVE', x_mm=220., y_mm=320., v_mm_ms=.123693, angle_rad=.244978, t_ms=504.)
    events = [
        dict(event='trajectory_video_started', capture_id='sample-rink'),
        dict(event='ready', model=f'/home/jetson/models/{model_name}' if model_name else None),
        segment(1, 0),
        decision(1, video_segment=1, video_frame=1),
        lifecycle('trajectory_dispatch', 1, monotonic_s=10.005, packet=packet),
        lifecycle('trajectory_reply', 1, reply=dict(id=7, status='ACCEPTED', t_ms=504., trajectory=trace)),
        lifecycle('trajectory_reply', 1, reply=dict(id=7, status='PREEMPTED')),
        decision(2, video_segment=1, video_frame=4, timing_skipped='contact_too_soon'),
        segment(2, -80),
        decision(3, video_segment=2, video_frame=1, timing_skipped='contact_too_soon'),
    ]
    if limit_trip:
        events.extend([
            dict(event='firmware_config', switches={'switches': [{'gpio': 13, 'name': 'top_right'}]}),
            dict(event='trajectory_limit_trip', video_segment=1, monotonic_s=10.05,
                 connection_generation=1, switch_mask=1 << 13, move_id=7,
                 mallet_x_mm=101, mallet_y_mm=249, mallet_age_ms=12),
            dict(event='trajectory_video_recovery', video_segment=1, monotonic_s=10.06, phase='motion'),
            dict(event='trajectory_video_recovery', video_segment=1, monotonic_s=10.17, phase='resumed'),
        ])
    else:
        events.append(dict(event='trial_complete', video_segment=1, video_frame=2))
    capture = make_capture(tmp_path, events)
    output = tmp_path / 'report'
    assert main([str(capture), '--output-dir', str(output), '--video-capture', str(camera),
                 '--video-speed', '0.25']) == 0
    assert '1 missing decision source frames' in capsys.readouterr().out
    video = cv2.VideoCapture(str(output / 'overlays.mp4'))
    assert video.isOpened()
    assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(2.)
    decoded = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        decoded.append(frame)
    video.release()
    assert len(decoded) == 6
    assert decoded[0].shape == (240 + PANEL_HEIGHT + extra_height, 320, 3)
    if model_name:
        # One label for each source frame and the shared gap image.
        assert len(labels) == 5
        assert {text for text, _ in labels} == {f'Policy: {model_name}'}
        assert {position[1] for _, position in labels} == {240 + 72 + extra_height}
    else:
        assert not labels
    # The first calibrated model marker is orange. Recalibration moves it 40 pixels right.
    assert decoded[0][149:171, 100:120, 2].max() > 160
    assert decoded[1][:240].max() < 55
    assert decoded[3][:240].max() < 10
    assert decoded[4][149:171, 140:160, 2].max() > 160
    assert decoded[4][149:171, 100:120, 2].max() < 55
    if limit_trip:
        assert recovery_labels == ['Limit recovery | top_right | MOVE 7']
        assert decoded[1][100, 100].mean() > 25  # The recovery frame still shows the rink.
        assert 25 < decoded[2][:240].max() < 55  # Resumed footage has no stale path.
        with (output / 'limit_trips.csv').open() as stream:
            trip, = csv.DictReader(stream)
        assert (trip['switch'], trip['move_id'], trip['decision_id']) == ('top_right', '7', '1')
        assert float(trip['target_y_mm']) == 320.
        assert float(trip['planned_peak_y_mm']) == pytest.approx(Plan.decode(trace).evaluate(99)[0][1])
        return
    with pytest.raises(ValueError, match='does not belong'):
        align(camera, events, compare(capture), read_index(camera), 'another-run')

    # An interrupted recorder can leave an incomplete index row or final JPEG.
    with (camera / 'frames.csv').open('a') as index:
        index.write('2,3,')
    assert len(read_index(camera)) == 4
    with (camera / 'frames.mjpg').open('r+b') as raw:
        raw.truncate(3 * len(payload) + 4)
    events.append(decision(4, video_segment=2, video_frame=2, timing_skipped='contact_too_soon'))
    capture = make_capture(tmp_path, events)
    interrupted = tmp_path / 'interrupted'
    assert main([str(capture), '--output-dir', str(interrupted), '--video-capture', str(camera)]) == 0
    assert '2 missing decision source frames' in capsys.readouterr().out
    assert (interrupted / 'overlays.mp4').is_file()


def test_peak_y_includes_an_interior_extremum():
    plan = Plan(0, 0, [(0., 2., 0., 1., 0., 3., 0., 0., 0., -1.),
                       (2., 1e30, 0., -1., 0., 0., 0., 0., 0., 0.)])
    assert plan.peak_y_mm() == pytest.approx(3.)
