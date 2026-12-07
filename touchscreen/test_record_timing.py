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
