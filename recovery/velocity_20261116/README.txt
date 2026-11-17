Velocity recovery investigation — 2026-11-16

Outcome
A numerical defect was reproduced and fixed in an isolated source copy.
Valid Hermite trajectories reaching exactly the motor-speed cap could be
rejected because 1.5 was evaluated as 1.5000000000000004. The fix uses a
1e-12 relative/absolute roundoff tolerance in the shared velocity checker.
Physical speed, acceleration, and workspace restrictions remain enforced.

The defect is NOT a sufficient explanation for the campaign failures.
After correction, v2 development success was 39%, 44%, 69%; timed velocity
was 34%, 35%, 41%. Most rejections remain: invalid braking endpoints or
infeasible trajectories. Rejections preserve the previously accepted plan.
The interception reward is sparse (contact +1, miss -1, timeout 0), with no
direct rejection penalty; poor-action local optima are a plausible learning
problem, not a proven implementation defect.

Production recovery stopped at the explicitly planned behavioral-defect gate.
No extension, retraining, return, or A/B/C/D jobs were submitted. No original
cluster campaign or local training source was edited. Existing running jobs
were left intact. Qualification thresholds remain unchanged.

Artifacts
- motion-limit-roundoff.patch: tested source fix and six regression cases.
- diagnosis.json: checkpoint hashes, all replay counts and examples, paired
  v2/timed baseline and corrected results, and diagnostic limitations.
- isolated-source.tar.gz: runnable isolated checkout with the fix, original
  checkpoint downloads, replay tool, smoke configurations and smoke results.
- diagnose_recovery.py: delegates to original command handling; independently
  checks counters and rejected-command state preservation. Run from the
  extracted checkout with its dependencies available. Example:
  python diagnose_recovery.py artifacts/xy_velocity_v2
  It writes diagnostic JSON next to the copied checkpoints, never to cluster
  campaign artifacts. Existing diagnostic JSON at that destination is replaced.

Verification
58 tests passed: 30 velocity/timed/roundoff, 16 extension/curriculum,
and 12 A/B/C/D scoring tests.
Fresh v2 and timed smoke training each reached 2,048 transitions and saved
checkpoints. These smoke runs verify execution, not learning improvement.
A/B/C/D dependency code was inspected: A/B require pool and test; C/D require
B bridge-train. No replacement dependency configuration is generated because
there is not yet a qualified recovery return pool.

Recommended next experiment (not submitted)
Use a fresh corrected-simulator campaign, rather than silently resuming a
frozen experiment under changed dynamics. Start with a bounded matched pilot:
three seeds (101/102/103), 200,000 transitions each, using the v2 winning
hyperparameters, for 600,000 fresh transitions total. Preserve the 1M-step
curriculum reference and original limits. Report development success,
rejections by cause, and accepted motion throughout training. This is an
early-learning diagnostic, not a qualification attempt or guaranteed fix.
Compare with the original runs at the same training progress. Do not expand
that budget automatically. If rejection collapse persists, design a separate
feasibility-aware action/reward experiment before committing full budgets.
The old checkpoints remain useful diagnostic baselines; their validation
results must not be relabeled as corrected-simulator qualification.

A/B/C/D handoff remains pending until a new parent qualifies, return training
qualifies a nonempty pool, and its held-out test completes. At that point
regenerate A/B/C/D configurations in a fresh directory using the recovered
root and actual configuration hash. Leave submission to the user.
