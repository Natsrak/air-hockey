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
