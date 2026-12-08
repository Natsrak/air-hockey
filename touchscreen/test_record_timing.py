"""K2 verdicts in the touchscreen timing recorder."""
import record_timing as rt


def k2(**fields):
    summary = dict(event='detection_timing_summary', complete=True, passed=False, processed=6399,
                   detected=6399, mean_ms=12.68, median_ms=12.44, p95_ms=16.63, p99_ms=17.92,
                   maximum_ms=22.56, over_20_ms=4, over_20_ms_percent=0.0625, superseded_frames=650)
    summary.update(fields)
    return summary


def test_p99_is_the_pass_rule_and_strict_is_kept_beside_it():
    result, status = rt.k2_summary(k2())
    assert status == 'pass'
    assert result['pass_rule'] == 'p99 <= 20 ms'
    assert {name: rule['status'] for name, rule in result['verdicts'].items()} == dict(
        p99='pass', p95='pass', strict='fail')
    assert result['strict_status'] == 'fail' and 'passed' not in result and 'event' not in result
    assert 'p99 rule pass, p95 rule pass, strict rule fail' in rt.k2_headline(result)
    assert 'P99 pass / P95 pass / strict fail' in rt.detection_result(result)


def test_p99_over_the_limit_fails_and_no_detections_fail_every_rule():
    assert rt.k2_summary(k2(p99_ms=20.5))[1] == 'fail'
    result, status = rt.k2_summary(k2(detected=0, p95_ms=None, p99_ms=None, over_20_ms=0))
    assert status == 'fail' and all(rule['status'] == 'fail' for rule in result['verdicts'].values())


def test_k1_and_k4_result_lines():
    k1 = dict(count=10, mean_radial_mm=3.54, max_radial_mm=7.63, max_std_mm=0.4, over_20_mm=0, minimum_positions=9)
    assert rt.position_result(k1) == ['10 positions', 'Radial mean 3.54 mm', 'Radial max 7.63 mm',
                                      'Max frame std 0.40 mm', '0 over 20 mm']
    assert rt.position_result(dict(k1, count=4))[-1] == 'Need 9+ for a verdict'
    assert rt.position_result(dict(count=0)) == ['No positions measured']
    k4 = dict(count=20, complete=False, radial=dict(mean_mm=2.1, max_abs_mm=5.61), over_20_mm=0)
    assert rt.position_result(k4) == ['20 stops (stopped early)', 'Radial mean 2.10 mm', 'Radial max 5.61 mm',
                                      '0 over 20 mm']


def test_k3_jetson_result_lines():
    summary = dict(dispatched=1434, seconds_spanned=89.5, median_ms=27.87, p99_ms=44.33, maximum_ms=52.21,
                   within_limit_percent=99.93, rejection_rate_percent=5.4,
                   verdicts=dict(p99=dict(status='pass'), strict=dict(status='fail')))
    assert rt.jetson_decision_result(summary) == ['P99 pass / strict fail', '1434 MOVEs in 90 s',
                                                  'Median 27.87 ms', 'P99 44.33 ms', 'Max 52.21 ms',
                                                  '99.9% within 50 ms', 'Pico rejections 5.4%']


def test_k3_pico_result_lines_lead_with_both_verdicts():
    summary = dict(batches=dict(rest=dict(maximum_us=1563), too_hard=dict(maximum_us=510)),
                   verdicts=dict(p99=dict(status='pass'), strict=dict(status='pass')))
    assert rt.move_result(summary) == ['P99 pass / strict pass', 'Rest 1.563 ms max', 'Too hard 0.510 ms max']
    assert rt.move_result(dict(batches=dict(rest=dict(maximum_us=1563)))) == ['Rest 1.563 ms max']
    assert rt.jetson_decision_result(dict(dispatched=0)) == ['No MOVEs sent']
