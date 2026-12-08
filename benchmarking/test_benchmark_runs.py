"""Benchmark tests against the real serial transport, result folders and Python 3.6 rules.

The fake Pico below speaks the firmware's JSON lines through the real
transport.SerialGantry and movement.query code paths, so a call with a wrong
signature (like the old K4 send_move(measure_arrival=True)) fails here.
"""
import ast
import builtins
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import benchmark_io
from benchmark_io import REPO, finish_run, new_run_dir, open_csv, session_date, write_meta
import gantry_bench

import arrival_benchmark
import jetson_decision_timing
from k5_replay import predict_last_step
import move_decision_benchmark
import movement_benchmark
import transport


class FakePico:
    """Minimal firmware stand-in: SET_POS, MOVE (+ARRIVAL), STATE, STOP."""

    def __init__(self, faults_after=None):
        self.x = self.y = 0.
        self.source = 'none'
        self.homed = False
        self.t_ms = 1000
        self.clock_us = 5000000
        self.pending = []
        self.moves = 0
        self.faults = 0
        self.faults_after = faults_after
        self.commands = []

    def write(self, data):
        for line in data.decode().splitlines():
            self.handle(json.loads(line))
        return len(data)

    def flush(self):
        pass

    def readline(self):
        return self.pending.pop(0) if self.pending else b''

    def reply(self, **packet):
        self.pending.append((json.dumps(packet) + '\n').encode())

    def handle(self, packet):
        self.commands.append(packet)
        ident, cmd = packet.get('id'), packet['cmd']
        self.t_ms += 5
        if cmd == 'SET_POS':
            self.x, self.y, self.source, self.homed = packet['x_mm'], packet['y_mm'], 'manual_set_pos', True
            self.reply(id=ident, status='ACCEPTED')
        elif cmd == 'STATE':
            state = dict(id=ident, type='state', t_ms=self.t_ms, x_mm=self.x, y_mm=self.y, vx_mm_ms=0.,
                         vy_mm_ms=0., moving=False, homed=self.homed, position_source=self.source, homing=False,
                         recovery_failed=False, limit_recovery_phase='idle')
            if self.faults:
                state['faults'] = self.faults
            self.reply(**state)
        elif cmd == 'MOVE':
            assert set(packet) <= {'id', 'cmd', 'x_mm', 'y_mm', 't_ms', 'measure_arrival', 'trace_trajectory',
                                   'angle_rad', 'v_mm_ms', 'min_y_mm'}, packet
            self.moves += 1
            if self.faults_after is not None and self.moves > self.faults_after:
                self.faults = 1
            self.clock_us += 400000
            t_ms = packet.get('t_ms') or 0
            planned = self.clock_us + (t_ms * 1000 - 40 if t_ms else 300000)
            start, self.x, self.y = (self.x, self.y), packet['x_mm'], packet['y_mm']
            self.reply(id=ident, status='ACCEPTED', t_ms=300.0)
            if packet.get('measure_arrival'):
                # Last step 150 us after the firmware replay predicts it.
                last = predict_last_step(start, (self.x, self.y), self.clock_us, planned, t_ms)
                arrival = dict(id=ident, status='ARRIVAL', outcome='measured', rx_us=self.clock_us,
                               planned_arrival_us=planned, observed_arrival_us=last + 150, faults=self.faults)
                if t_ms:
                    arrival['requested_arrival_us'] = planned + 40
                self.reply(**arrival)
            self.reply(id=ident, status='DONE')
        elif cmd == 'STOP':
            self.reply(id=ident, status='ACCEPTED')
        else:
            raise AssertionError('unexpected command {}'.format(packet))


def real_client(pico):
    """A transport.SerialGantry whose serial port is the fake Pico (no 2 s open delay)."""
    client = transport.SerialGantry.__new__(transport.SerialGantry)
    client.ser = pico
    client.next_id = 100
    client.safety_recovery_active = client.limit_recovery_seen = False
    client.safety_verified = True
    client.last_safety_error = None
    client.safety_query_ids = True
    client.query_sequence = 1000000000
    client.query_timeout = .2
    client.score_feed = transport.ScoreFeed()
    return client


WORKSPACE = dict(xmin=54.864, xmax=608.076, ymin=55.245, ymax=639.445)
SETTINGS = dict(park_timeout_s=.5, stream_hz=20)


class TemporaryResults(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.root), True)
        self.env = patch.dict('os.environ', {'BENCH_SESSION': '2026-12-07'})
        self.env.start()
        self.addCleanup(self.env.stop)
        # mkdtemp is under /tmp on Linux, which the RAM-folder guard refuses; that guard
        # has its own test, so these tests turn it off.
        volatile = patch.object(benchmark_io, 'VOLATILE_ROOTS', ())
        volatile.start()
        self.addCleanup(volatile.stop)


class ResultFolders(TemporaryResults):
    def test_unset_clock_is_refused_unless_a_session_is_given(self):
        with patch.dict('os.environ', {}, clear=True), patch.object(benchmark_io, 'clock_is_set', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'resets to 2023'):
                session_date()
            self.assertEqual(session_date('2026-12-07'), '2026-12-07')
        with self.assertRaises(ValueError):
            session_date('12/07/2026')

    def test_runs_number_upward_with_latest_link_manifest_and_final(self):
        first = new_run_dir('k5', root=self.root)
        second = new_run_dir('k5', root=self.root)
        self.assertEqual([benchmark_io.run_number(p) for p in (first, second)], [1, 2])
        self.assertTrue(first.name.startswith('run-01'))
        self.assertEqual(first.parent, self.root / '2026-12-07' / 'k5')
        latest = first.parent / 'latest'
        if latest.is_symlink():  # symlinks may be unavailable on Windows test machines
            self.assertEqual(latest.resolve(), second.resolve())
        write_meta(first, spec='k5', session='2026-12-07')
        with open_csv('k5_arrival', ('a',), first) as writer:
            writer.writerow((1,))
        self.assertTrue((first / 'k5_arrival.csv').is_file())
        finish_run(first, dict(count=3), 'pass', 'p95 1.0 ms')
        benchmark_io.mark_final(first)
        manifest = (self.root / '2026-12-07' / 'MANIFEST.md').read_text()
        self.assertIn('| k5 | {} | pass |  | p95 1.0 ms'.format(first.name), manifest)
        self.assertIn('**FINAL**', manifest)
        meta = json.loads((first / 'meta.json').read_text())
        self.assertTrue(meta['final'])
        self.assertIn('file_md5', meta['code'])
        self.assertEqual(json.loads((first / 'summary.json').read_text())['status'], 'pass')

    def test_ram_backed_folders_are_refused(self):
        with patch.object(Path, 'resolve', lambda self, strict=False: Path('/dev/shm/benchmark-captures')),                 patch.object(benchmark_io, 'VOLATILE_ROOTS', ('/dev/shm', '/tmp', '/run')):
            with self.assertRaisesRegex(RuntimeError, 'RAM-backed'):
                benchmark_io.check_persistent(Path('~/benchmark-captures'))


class RealTransport(TemporaryResults):
    def test_k5_collects_both_phases_through_the_real_transport(self):
        pico = FakePico()
        client = real_client(pico)
        directory = new_run_dir('k5', root=self.root)
        write_meta(directory, spec='k5')
        with open_csv('k5_arrival', arrival_benchmark.COLUMNS, directory) as writer:
            run = arrival_benchmark.Run(client, SETTINGS, WORKSPACE, None, False, writer)
            faults = run.collect()
        result = run.result(faults)
        moves = 2 * arrival_benchmark.REPETITIONS * (len(gantry_bench.ROUTE) - 1)
        self.assertEqual(result['count'], moves)
        self.assertEqual(result['replay']['count'], moves)
        self.assertEqual(result['replay']['missing'], 0)
        self.assertEqual(result['phases']['automatic']['replay']['worst_late_us'], 150)
        self.assertEqual(result['phases']['scheduled']['replay']['worst_early_us'], 0)
        self.assertLess(result['phases']['automatic']['worst_early_us'], -150)  # literal: early by rounding
        self.assertEqual(result['phases']['scheduled']['max_abs_plan_minus_request_us'], 40)
        self.assertNotIn('max_abs_plan_minus_request_us', result['phases']['automatic'])
        self.assertEqual(result['step_timing_faults'], 0)
        self.assertEqual(arrival_benchmark.verdict(result, run.complete), 'pass')
        arrival_benchmark.write_replay(directory, run.moves)
        self.assertEqual(len((directory / 'k5_replay.csv').read_text().splitlines()), moves + 1)
        moves_sent = [c for c in pico.commands if c['cmd'] == 'MOVE']
        self.assertTrue(all(c['measure_arrival'] for c in moves_sent))
        self.assertEqual({c['t_ms'] for c in moves_sent}, {0, 1500})

    def test_k5_plan_request_and_fault_rules(self):
        k5 = arrival_benchmark
        late_request = k5.summary([100], 0, dict(scheduled=k5.phase_summary([100], [2500], [100])), [100])
        self.assertEqual(k5.verdict(late_request, True), 'fail')
        self.assertEqual(k5.verdict(k5.summary([100], 2, {}, [100]), True), 'fail')
        self.assertEqual(k5.verdict(k5.summary([100], 0, {}, [100]), False), 'invalid')
        self.assertEqual(k5.verdict(k5.summary([100], 0, {}, [100]), True), 'pass')

    def test_k5_official_rule_is_the_replay_and_literal_is_reported(self):
        k5 = arrival_benchmark
        early = k5.summary([-9900], 0, {}, [6])  # finished 9.9 ms before planned, 6 us after the replay
        self.assertEqual(k5.rule_statuses(early, True), dict(replay='pass', literal='fail'))
        late = k5.summary([100], 0, {}, [2100])
        self.assertEqual(k5.rule_statuses(late, True), dict(replay='fail', literal='pass'))
        unreplayed = k5.summary([100], 0, {}, [None])
        self.assertEqual(k5.verdict(unreplayed, True), 'fail')
        self.assertEqual(k5.verdict(k5.summary([100], 0, {}), True), 'fail')

    def test_k5_fault_invalidates_and_is_counted(self):
        pico = FakePico(faults_after=3)
        client = real_client(pico)
        directory = new_run_dir('k5', root=self.root)
        write_meta(directory, spec='k5')
        with open_csv('k5_arrival', arrival_benchmark.COLUMNS, directory) as writer:
            run = arrival_benchmark.Run(client, SETTINGS, WORKSPACE, None, False, writer)
            with self.assertRaisesRegex(RuntimeError, 'invalid'):
                run.collect()
        self.assertEqual(run.result(1)['step_timing_faults'], 1)

    def test_k4_set_pos_route_with_caliper_readings(self):
        pico = FakePico()
        client = real_client(pico)
        points = gantry_bench.square((200., 200.), WORKSPACE)
        gantry_bench.set_reference(client, points['A'], .5)
        directory = new_run_dir('k4', root=self.root)
        write_meta(directory, spec='k4')
        answers = iter(['10 12 9 9', '1.5 -2'] * 14)
        with patch.object(builtins, 'input', lambda prompt='': next(answers)):
            with open_csv('movement_square', movement_benchmark.COLUMNS, directory) as writer:
                rows, complete = movement_benchmark.run_route(client, SETTINGS, points, 'manual_set_pos', 2,
                                                              writer, arrival=True)
        self.assertTrue(complete)
        self.assertEqual(len(rows), 28)
        self.assertEqual((rows[0]['offset_x_mm'], rows[0]['offset_y_mm']), (1.0, 0.0))
        self.assertEqual((rows[1]['offset_x_mm'], rows[1]['offset_y_mm']), (1.5, -2.0))
        first = rows[0]
        self.assertEqual(first['arrival_error_us'], first['observed_arrival_us'] - first['planned_arrival_us'])
        self.assertLess(first['arrival_error_us'], 0)  # the fake's last step lands before the trajectory end
        result, status = movement_benchmark.summarize(rows, complete, 2)
        self.assertEqual(status, 'pass')
        self.assertEqual(set(result['spread_by_corner']), set('ABCD'))
        # The Mac analysis script reads the new CSV.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import analyze_movement
        moves, xs, ys = analyze_movement.read_offsets(directory / 'movement_square.csv')
        self.assertEqual(len(moves), 28)

    def test_k4_and_k5_only_call_real_transport_methods(self):
        """Every client.<method>(...) in the benchmarks must exist on the real SerialGantry."""
        here = Path(__file__).resolve().parent
        for name in ('movement_benchmark.py', 'arrival_benchmark.py', 'gantry_bench.py',
                     'move_decision_benchmark.py', 'trajectory_capture.py'):
            tree = ast.parse((here / name).read_text())
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'client'):
                    method = getattr(transport.SerialGantry, node.func.attr, None)
                    self.assertTrue(callable(method), '{} calls missing client.{}'.format(name, node.func.attr))
                    self.assertNotIn('measure_arrival', [k.arg for k in node.keywords],
                                     '{}: transport methods take no measure_arrival'.format(name))


class K3Batches(unittest.TestCase):
    def test_rejection_moves_hit_the_intended_planner_checks(self):
        config = dict(v_mm_ms=1.5, a_mm_ms2=.011, ax_mm_ms2=.011)
        x = (WORKSPACE['xmin'] + WORKSPACE['xmax']) / 2
        moves = move_decision_benchmark.rejection_moves(x, config, WORKSPACE)
        target, t_ms = moves['too_fast']
        self.assertLess(target, WORKSPACE['xmax'])
        self.assertGreater(1.5 * (target - x) / (t_ms / 1000), 1500)  # peak speed over vmax
        target, t_ms = moves['too_hard']
        distance, seconds = target - x, t_ms / 1000 - .005
        self.assertLess(1.5 * distance / seconds, 1500)  # speed check passes
        self.assertGreater(6 * distance / seconds ** 2, 11000 * 1.5)  # acceleration check fails
        summary = move_decision_benchmark.batch_summary([100, 3200, 300])
        self.assertEqual((summary['median_us'], summary['maximum_us'], summary['over_3000_us']), (300, 3200, 1))

    def test_k3b_p99_per_batch_is_the_pass_rule_and_strict_is_kept_beside_it(self):
        k3b = move_decision_benchmark
        one_slow = k3b.batch_summary([1400] * 99 + [3200])          # 1 of 100 over 3 ms
        two_slow = k3b.batch_summary([1400] * 98 + [3200, 3300])    # 2 of 100 over 3 ms
        self.assertEqual(one_slow['p99_us'], 1400)
        self.assertEqual(two_slow['p99_us'], 3200)
        rules = k3b.verdicts(dict(rest=one_slow, long=k3b.batch_summary([1400] * 100)))
        self.assertEqual((rules['p99']['status'], rules['strict']['status']), ('pass', 'fail'))
        rules = k3b.verdicts(dict(rest=two_slow))
        self.assertEqual((rules['p99']['status'], rules['strict']['status']), ('fail', 'fail'))
        self.assertEqual(k3b.verdicts({})['p99']['status'], 'invalid')
        fields, status = k3b.result(dict(rest=one_slow))
        self.assertEqual((status, fields['strict_status']), ('pass', 'fail'))
        self.assertIn('p99 rule pass, strict rule fail', k3b.headline(dict(rest=one_slow), fields['verdicts']))


class K3Jetson(unittest.TestCase):
    def test_receipt_to_move_and_rejection_rate_from_runner_log(self):
        events = [
            dict(event='decision', decision_id=1, monotonic_s=10.004, frame_age_ms=4.0),
            dict(event='trajectory_dispatch', decision_id=1, monotonic_s=10.006),
            dict(event='trajectory_reply', decision_id=1, reply=dict(status='ACCEPTED')),
            dict(event='decision', decision_id=2, monotonic_s=11.009, frame_age_ms=6.0),
            dict(event='trajectory_dispatch', decision_id=2, monotonic_s=11.012),
            dict(event='trajectory_reply', decision_id=2, reply=dict(status='ERROR', reason='too_hard')),
            dict(event='decision', decision_id=3, monotonic_s=12.0, frame_age_ms=3.0, timing_skipped='contact_too_soon'),
        ]
        rows, summary = jetson_decision_timing.analyze(events)
        self.assertEqual([round(r['receipt_to_move_ms'], 6) for r in rows], [6.0, 9.0])
        self.assertEqual(summary['over_limit'], 0)
        self.assertEqual(summary['within_limit_percent'], 100.)
        self.assertEqual(summary['legacy_one_frame']['over_limit'], 1)  # 9 ms > 8.33 ms
        self.assertEqual(summary['rejections_by_reason'], {'too_hard': 1})
        self.assertEqual(summary['rejection_rate_percent'], 50.)
        self.assertEqual(summary['not_dispatched_by_reason'], {'contact_too_soon': 1})

    def test_stage_breakdown_skips_and_50_ms_rule(self):
        def decision(ident, t, age, policy=None, **fields):
            return dict(event='decision', decision_id=ident, monotonic_s=t, frame_age_ms=age, inference_ms=.2,
                        queue_requested_monotonic_s=policy, **fields)
        events = [
            dict(event='ready', controller='rl', model='/m.npz', sha256='ab', downsample=2,
                 vision_settings=dict(camera=dict(format='YUYV', width=1280, height=720, fps=120))),
            decision(1, 10.018, 18., 10.0187, queued=True),   # 18 + 0.7 + 8.3 = 27 ms
            dict(event='trajectory_dispatch', decision_id=1, monotonic_s=10.027),
            dict(event='trajectory_reply', decision_id=1, reply=dict(status='ACCEPTED')),
            dict(event='trajectory_reply', decision_id=1, reply=dict(status='PREEMPTED')),
            decision(2, 10.038, 18., None, queued=False),
            dict(event='trajectory_skip', decision_id=2, reason='worker_busy'),
            decision(3, 10.058, 30., 10.059, queued=True),     # 30 + 1 + 21 = 52 ms, over 50
            dict(event='trajectory_dispatch', decision_id=3, monotonic_s=10.080),
            decision(4, 10.078, 18., 10.079, queued=True),
            dict(event='trajectory_skip', decision_id=4, reason='puck_tracking_lost'),
            decision(5, 10.098, 18., 10.099, queued=True),
        ]
        rows, summary = jetson_decision_timing.analyze(events)
        self.assertEqual(summary['dispatched'], 2)
        self.assertEqual(summary['not_dispatched'], 3)
        self.assertEqual(summary['not_dispatched_by_reason'],
                         {'worker_busy': 1, 'puck_tracking_lost': 1, 'queued_not_sent': 1})
        first = rows[0]
        self.assertAlmostEqual(first['receipt_to_detection_ms'], 18.)
        self.assertAlmostEqual(first['detection_to_policy_ms'], .7, places=6)
        self.assertAlmostEqual(first['policy_to_move_ms'], 8.3, places=6)
        self.assertAlmostEqual(first['receipt_to_move_ms'], 27., places=6)
        self.assertAlmostEqual(rows[1]['receipt_to_move_ms'], 52., places=6)
        self.assertEqual(summary['over_limit'], 1)
        self.assertEqual(summary['within_limit_percent'], 50.)
        self.assertEqual(summary['stages']['receipt_to_detection_ms']['maximum_ms'], 30.)
        self.assertEqual(summary['rejection_rate_percent'], 0.)  # PREEMPTED is not an answer to the MOVE
        self.assertEqual(summary['run']['camera_format'], 'YUYV')
        self.assertEqual(summary['run']['model_sha256'], 'ab')
        self.assertEqual(jetson_decision_timing.verdict(rows, summary, 60.), 'inconclusive')  # 53 ms of play
        self.assertEqual(jetson_decision_timing.verdict(rows, summary, 0.), 'fail')
        self.assertEqual(jetson_decision_timing.verdict([], summary, 0.), 'invalid')

    def test_p99_is_the_pass_rule_and_the_every_move_rule_is_kept_beside_it(self):
        # 1,434 MOVEs, one at 52.2 ms (Dec 7 evening run-11): p99 passes, the every-MOVE rule fails.
        events = []
        for ident in range(1434):
            t = 10. + ident * .0625
            age = 52.2 if ident == 700 else 30.
            events += [dict(event='decision', decision_id=ident, monotonic_s=t, frame_age_ms=age),
                       dict(event='trajectory_dispatch', decision_id=ident, monotonic_s=t)]
        rows, summary = jetson_decision_timing.analyze(events)
        rules = jetson_decision_timing.verdicts(rows, summary, 60.)
        self.assertEqual(summary['over_limit'], 1)
        self.assertAlmostEqual(summary['p99_ms'], 30.)
        self.assertEqual((rules['p99']['status'], rules['strict']['status'], rules['legacy_one_frame']['status']),
                         ('pass', 'fail', 'fail'))
        self.assertEqual(jetson_decision_timing.verdict(rows, summary, 60.), 'pass')
        self.assertIn('p99 rule pass, every-MOVE rule fail',
                      jetson_decision_timing.headline(dict(summary, verdicts=rules)))


# Files the Jetson (Python 3.6.9) or its touchscreen executes.
JETSON_FILES = sorted(
    [str(p.relative_to(REPO)) for p in (REPO / 'benchmarking').glob('*.py') if not p.name.startswith('test_')]
    + [str(p.relative_to(REPO)) for folder in ('refactor-vision', 'refactor-movement', 'refactor-homing',
                                                'refactor-intercept') for p in (REPO / 'refactor' / folder).glob('*.py')]
    + ['tools/compare_trajectories.py', 'tools/trajectory_video_overlay.py']
    + [str(p.relative_to(REPO)) for p in (REPO / 'touchscreen').glob('*.py') if not p.name.startswith('test_')])
NEWER_THAN_36 = (
    (r'\btime\.(monotonic_ns|perf_counter_ns|time_ns|process_time_ns)\b', 'time.*_ns needs 3.7'),
    (r'^\s*(from dataclasses|import dataclasses)', 'dataclasses needs 3.7'),
    (r'from __future__ import annotations', 'PEP 563 needs 3.7'),
    (r'\bcapture_output\s*=|\btext\s*=\s*True', 'subprocess text/capture_output need 3.7'),
    (r'\bmath\.(dist|prod|isqrt)\b', 'math.dist/prod/isqrt need 3.8'),
    (r'missing_ok\s*=', 'Path.unlink(missing_ok) needs 3.8'),
    (r'\bnullcontext\b', 'contextlib.nullcontext needs 3.7'),
    (r'\.fromisoformat\(', 'datetime.fromisoformat needs 3.7'),
    (r'\bremoveprefix\b|\bremovesuffix\b', 'str.removeprefix needs 3.9'),
    (r'\bbreakpoint\(', 'breakpoint() needs 3.7'),
    (r'\basyncio\.run\(', 'asyncio.run needs 3.7'),
)


class Python36(unittest.TestCase):
    def test_jetson_code_avoids_newer_library_features(self):
        problems = []
        for name in JETSON_FILES:
            for number, line in enumerate((REPO / name).read_text(encoding='utf-8').splitlines(), 1):
                code = line.split('#', 1)[0]
                for pattern, why in NEWER_THAN_36:
                    if re.search(pattern, code):
                        problems.append('{}:{}: {}'.format(name, number, why))
        self.assertEqual(problems, [])

    def test_jetson_code_parses_without_newer_syntax(self):
        # ast cannot target 3.6 directly; 3.7 grammar still rejects walrus, positional-only
        # parameters, parenthesized context managers, match and f-string '=' specifiers.
        for name in JETSON_FILES:
            source = (REPO / name).read_text(encoding='utf-8')
            try:
                if sys.version_info >= (3, 8):
                    ast.parse(source, name, feature_version=(3, 7))
                else:  # running on the Jetson's real 3.6/3.7 parser
                    ast.parse(source, name)
            except SyntaxError as error:
                self.fail('{} uses syntax newer than 3.7: {}'.format(name, error))
            self.assertNotRegex(source, r'\{[^{}\n]*=\}', '{}: f-string = needs 3.8'.format(name))

    def test_vermin_when_available(self):
        try:
            import vermin  # noqa: F401
        except ImportError:
            self.skipTest('vermin not installed (pip install vermin)')
        import subprocess
        result = subprocess.run([sys.executable, '-m', 'vermin', '-t=3.6-', '--violations', '--no-tips']
                                + [str(REPO / n) for n in JETSON_FILES],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stdout)


class CameraFormat(unittest.TestCase):
    def test_settings_default_to_yuyv_on_linux(self):
        sys.path.insert(0, str(REPO / 'refactor' / 'refactor-vision'))
        import vision
        settings_path = REPO / 'refactor' / 'refactor-vision' / 'settings.json'
        self.assertEqual(json.loads(settings_path.read_text())['camera']['format'], 'YUYV')
        with patch.object(vision.sys, 'platform', 'linux'):
            self.assertEqual(vision.load_settings(settings_path)['camera']['format'], 'YUYV')
            raw = json.loads(settings_path.read_text())
            del raw['camera']['format']
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'settings.json'
                path.write_text(json.dumps(raw))
                self.assertEqual(vision.load_settings(path)['camera']['format'], 'YUYV')
                self.assertEqual(vision.load_settings(path, camera_format='MJPG')['camera']['format'], 'MJPG')
        with patch.object(vision.sys, 'platform', 'darwin'):
            self.assertEqual(vision.load_settings(settings_path)['camera']['format'], 'MJPG')

    def test_launchers_do_not_force_a_camera_format(self):
        launcher = (REPO / 'refactor' / 'run_continuous.sh').read_text()
        self.assertNotRegex(launcher, r'--camera-format "\$default_camera_format"')
        recorder = (REPO / 'touchscreen' / 'record_timing.py').read_text()
        self.assertNotIn("'YUYV' if sys.platform", recorder)


if __name__ == '__main__':
    unittest.main()
