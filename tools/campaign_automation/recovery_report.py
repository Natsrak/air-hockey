"""Post-training diagnostic job, independent of campaign progression."""
import csv
import json
from pathlib import Path
import sys


def main():
    root, original, output = map(Path, sys.argv[1:4])
    output.mkdir(parents=True, exist_ok=True)
    from diagnose_recovery import diagnose
    report = []
    for task in sorted((root/'interception-confirm').glob('task_*')):
        result = json.loads((task/'attempt_0000/result.json').read_text())
        candidate = result['candidates'][0]
        diagnostic = diagnose(Path(candidate['checkpoint']))
        rows = list(csv.DictReader((Path(candidate['run_directory'])/'metrics.csv').open()))
        previous = json.loads((original/'interception-confirm/collected.json').read_text())
        old = next(x for x in previous['candidates'] if x['seed']==candidate['seed'])
        old_rows = list(csv.DictReader((Path(old['run_directory'])/'metrics.csv').open()))
        by_step = {r['environment_steps']:r for r in old_rows if r.get('success_rate')}
        paired = [dict(steps=r['environment_steps'], corrected=r, original=by_step[r['environment_steps']])
                  for r in rows if r.get('success_rate') and r['environment_steps'] in by_step]
        report.append(dict(seed=candidate['seed'], diagnostic=diagnostic, paired_development=paired))
        (output/'development_comparison.json').write_text(json.dumps(report,indent=2))
    (output/'summary.txt').write_text('\n'.join(
        f"Seed {x['seed']}: development success {x['diagnostic']['success_rate']:.1%}; "
        f"commands {x['diagnostic']['counts']}" for x in report)+'\n')


if __name__ == '__main__':
    main()
