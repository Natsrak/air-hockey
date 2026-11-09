# Individual study commands

The full-suite runner also supports `--collision wall|paddle|corner`; use these individual commands when you want to control each stage yourself.

Run Mac commands from `/Users/jackkugler/ECE459`. The Jetson only records. Calibration, tracking, review and plotting run on the Mac. No command below starts another stage unless explicitly stated.

## 1. Deploy recorder only (after recorder changes)

```sh
python3 physicsStudy/sync_jetson.py deploy --key /private/tmp/physicsStudy_jetson_20261108
```

Paddle/corner analysis changes do not require redeployment: they stay on the Mac.

## 2. Record only on Jetson

From Mac Terminal:

```sh
ssh -i /private/tmp/physicsStudy_jetson_20261108 jetson@192.168.55.1 'cd ~/air-hockey-study && python3 physicsStudy/record_study.py --seconds 10 --air-state on --notes "stationary paddle trials"'
```

Allow about two seconds for startup. Keep all five blue calibration dots visible initially. The command prints `Saved: /home/jetson/air-hockey-study/physicsStudy/runs/FOLDER_NAME`. Copy only the last folder name. Ten seconds is currently suitable for available Jetson storage; do not assume longer captures fit. Change notes to describe the collision being tested.

## 3. Transfer only

```sh
python3 physicsStudy/sync_jetson.py fetch --key /private/tmp/physicsStudy_jetson_20261108
```

## 4. Set the recording folder; calibrate/track separately if desired

Replace the placeholder below with the actual folder printed after `Saved:`. Do not use the PNG/CSV result name here.

```sh
STUDY_RUN=PASTE_FOLDER_NAME_HERE
puckTracking/.venv/bin/python physicsStudy/process_study.py "physicsStudy/runs/jetson/$STUDY_RUN"
```

The command above combines calibration and position extraction offline. For finer control, do calibration alone, inspect its image, then extract positions using that saved calibration:

```sh
puckTracking/.venv/bin/python physicsStudy/process_study.py "physicsStudy/runs/jetson/$STUDY_RUN" --calibrate-only
open "physicsStudy/runs/jetson/$STUDY_RUN/calibration.preview.png"
puckTracking/.venv/bin/python physicsStudy/process_study.py "physicsStudy/runs/jetson/$STUDY_RUN" --calibration "physicsStudy/runs/jetson/$STUDY_RUN/calibration.json"
```

For a red paddle visible with the red puck, use the calibrated size filter:

```sh
puckTracking/.venv/bin/python physicsStudy/process_study.py "physicsStudy/runs/jetson/$STUDY_RUN" --puck-size-filter
```

This rejects contours whose estimated radius is outside 65–135% of the configured puck radius. It does not infer identity when multiple puck-sized objects remain. Merged contours at contact can be missing; the contact fit excludes the immediate impact interval. Verify the green puck overlay during review. Running processing again replaces derived positions, not original frames.

## 5. Review only (choose one command)

### Flat wall

```sh
puckTracking/.venv/bin/python physicsStudy/review_trials.py "physicsStudy/runs/jetson/$STUDY_RUN" --wall bottom --name my_bottom_test
```

Wall results now include normal restitution **e**, signed tangential ratio **k**, tangential velocity change and full-vector energy loss. The named PNG has separate normal/tangential panels. Near-zero incoming tangential speeds produce a blank/flagged k rather than an unstable ratio; see STUDIES.md for thresholds and uncertainty. No new command options are needed.

Choices: top, bottom, left, right. Space marks start/end; impact is detected automatically. `p` plays/pauses, `n`/`b` step frames, `u` undoes, and `q` saves and plots. Omit `--name` for the next automatic name.

### Stationary paddle — start here

```sh
puckTracking/.venv/bin/python physicsStudy/review_trials.py "physicsStudy/runs/jetson/$STUDY_RUN" --collision paddle --paddle-mode stationary --name my_paddle_test
```

Hold the paddle fixed through contact and both velocity windows. Press Space after puck release. On a frame in the trial, click the **physical paddle center** (not its mount/handle). Press Space after the rebound before pickup. The sharp velocity change finds impact automatically. If necessary, step to the impact and press `i` before marking the end. Click on the image, not the slider. A cyan cross confirms a sampled center.

The default paddle radius is the existing **49.5 mm provisional** value in `puckTracking/configs/dry_run.json`; use `--paddle-radius-mm YOUR_MEASURED_RADIUS` to override it. The existing puck default is 28 mm. Do not treat a handheld paddle as stationary if it recoils noticeably. Center marks on multiple frames that move more than 5 mm are rejected in stationary mode. One center mark cannot independently verify stationarity.

The contact normal follows paddle center → fitted puck center at contact. Paddle/puck separation must match the sum of radii within 25 mm. Results include before/after puck velocity vectors, relative normal velocities, restitution and puck translational energy change.

### Corner — velocity/energy change without an assumed restitution

```sh
puckTracking/.venv/bin/python physicsStudy/review_trials.py "physicsStudy/runs/jetson/$STUDY_RUN" --collision corner --corner top-left --name my_corner_test
```

Choices: top-left, top-right, bottom-left, bottom-right in the camera image. Mark the interval with Space. A sharp velocity change finds impact; `i` optionally overrides it. Contact must be within 120 mm in X and Y of the selected table corner (`--corner-margin-mm` changes this bound). Inspect that the corner and both trajectories are visible.

The CSV contains incoming/outgoing X/Y velocities, speed and translational energy change. The plot is outgoing **speed** versus incoming **speed**. **It is not a coefficient-of-restitution plot**, and restitution is left blank when the contact normal is unknown. Multiple contacts enclosed by a manually overridden impact can describe a combined event; do not interpret its result as a material coefficient. Automatic detection rejects intervals with multiple distinct velocity changes; narrow the interval or explicitly mark the representative impact with `i` for a combined-event study.

For a **known single contact** on a rounded corner, supply its measured inward normal in table X/Y coordinates using `--normal NX NY`. For example, `--normal 1 1` is appropriate only if the actual measured inward normal is 45 degrees toward positive X and positive Y. The vector is normalized by the tool. Do not guess the normal from the velocity change or use a bisector for unresolved double-wall contact. With a supplied normal the tool additionally computes normal restitution and plots normal speeds.

### Moving paddle — optional later

Use `--collision paddle --paddle-mode moving`. Click the physical paddle center on at least five frames in each 70 ms fit window (15–85 ms before and after impact). Marking consecutive frames is easiest with `n`. The tool fits paddle velocities, uses the centers at contact to determine the normal, and computes restitution from **relative** normal velocities. It does not use the existing mount proxy as a physical paddle measurement. Sparse, inconsistent or missing marks are rejected. Since impact can shift when the interval changes, inspect sample counts and errors in the result CSV.

## 6. Plot again only

```sh
/usr/local/bin/python3 physicsStudy/review_trials.py "physicsStudy/runs/jetson/$STUDY_RUN" --plot-only
```

This verified Mac plotting Python avoids the incompatible Anaconda Matplotlib installation. Interactive review also finds a working plotting interpreter automatically. Results go to `physicsStudy/results/NAME.png` and `.csv`. Saved collision settings and center/impact marks remain in the run's `trials.json`.

## 7. Prune only (after reviewing results)

```sh
python3 physicsStudy/sync_jetson.py prune --run "$STUDY_RUN" --key /private/tmp/physicsStudy_jetson_20261108
```

This removes that recording's raw video from Mac and Jetson after checking named results exist and review is complete. Numeric positions, timestamps, calibration and annotation/result data remain. Do not prune until center marks, contact selection and tracking have been checked: you cannot inspect images or detect objects again afterward.

## Tests only

```sh
puckTracking/.venv/bin/python -m unittest discover -s physicsStudy -p 'test_*.py' -v
puckTracking/.venv/bin/python -m unittest discover -s physicsStudy -p test_contact_analysis.py -v
```

Tests are synthetic/offline, not a claim that live paddle/corner measurements are physically validated. See STUDIES.md for the fitting mathematics and limitations.

## Git data policy

`runs/`, `results/` and raw video extensions are ignored. `examples/` contains only selected real top/bottom PNG/CSV pairs, eligible for Git. New paddle/corner examples should be added deliberately after physical validation; bulk data should not be committed. Existing unrelated workspace edits are untouched.

## Delete an entire trial set (different from video pruning)

```sh
python3 physicsStudy/delete_trial.py trial7_right --dry-run
python3 physicsStudy/delete_trial.py trial7_right
```

The first command previews without SSH or deletion. The second lists the exact recording folders and named files, then requires typing `trial7_right` to confirm. It deletes the entire recording folder on both Mac and Jetson, plus the matching generated PNG/CSV and any curated example copies of that same name. This includes positions, timestamps, calibration, metadata and review markers—not just video. Source code and other trials remain. Rejected, incomplete and failed sets can also be deleted. Nothing can be replayed or reanalyzed afterward.

Use the full set name, such as `trial7_right`, not just `trial7`. If automatic lookup is ambiguous/unavailable, add `--run EXACT_RECORDING_FOLDER_NAME`. Fetch first if you need name lookup for a recording still only on the Jetson. SSH uses the current temporary task key automatically when present; `--key PATH` / `--host USER@IP` can override it. `--yes` explicitly skips the final typed-name confirmation. If SSH fails, Mac files are retained so deletion can be retried.
