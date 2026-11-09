# Capture first, analyze later

For granular control, see [COMMANDS.md](COMMANDS.md): separate recording, transfer, processing, wall/paddle/corner review, plotting, and pruning commands.

The camera records full **1280×720 MJPEG at 120 FPS**. It saves the camera's compressed frames directly, without decoding, resizing, or puck detection during capture. Afterward, the Mac decodes the original images, applies calibration, extracts puck positions, and computes the wall/friction studies. Real-time paddle control is outside this workflow.

The Mac repository is the source of truth. Only the recorder and its puck-radius configuration are deployed to **`~/air-hockey-study`** on the Jetson. Calibration, tracking, trial review and plotting stay on the Mac. Jetson data is fetched into the Mac's **`physicsStudy/runs/jetson/`**, which is ignored by Git. Edit source on the Mac and deploy again; keep raw data separate from source. Scripts never connect to motors.

## One command for a complete wall, paddle or corner study

From **Mac Terminal**, run:

```sh
cd /Users/jackkugler/ECE459
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py
```

It asks for collision type (`wall`, `paddle`, `corner`), then the wall/corner when relevant, and proposes the next result name. Stationary paddle is the default paddle mode. Enter your own name or press Enter to accept. It deploys **only the recorder/config** to the Jetson, waits for you to press Enter when ready, starts a ten-second camera recording, fetches the saved folder automatically, processes full-resolution frames on the Mac, then opens the review GUI. No manual SSH session or recording timestamp is required.

In review: **Space** marks each trial start/end, `p` plays/pauses, `n`/`b` step one frame, `u` undoes, and `q` saves the named PNG/CSV and generates the plot. The plot opens on the Mac. The terminal then asks whether to delete that raw video from **both** machines. Positions, timestamps, calibration, markers and PNG/CSV are retained.

You can supply choices directly:

```sh
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --wall top --name trial2_top --seconds 10
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --wall bottom --name my_bottom_test --seconds 10
```

Full-suite examples for each collision type (all run from the Mac):

```sh
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --collision wall --wall top --name my_wall_test
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --collision paddle --paddle-mode stationary --name my_paddle_test
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --collision corner --corner top-left --name my_corner_test
```

Append `--prune` to any example for video cleanup after completed review/export, or omit it to be asked. Paddle mode automatically enables the calibrated puck-size filter. In review, click the physical paddle center during each stationary-paddle trial. Space brackets the trial; impact is detected automatically and `i` can override it. Corner mode defaults to velocity/energy change, not a unique restitution coefficient; `--normal NX NY` is only for an independently known single-contact normal. Moving-paddle options are available but require the additional center samples described in COMMANDS.md. No new camera capture is started until you press Enter at the readiness prompt.

Names must be unused unless resuming their original set. Omit `--name` to propose the next automatic number. Use `--air-state off` or `unknown` if the air is not on; the runner defaults to `on`. The one-command runner also supports paddle and corner studies through `--collision`; individual commands remain in COMMANDS.md.

For cleanup without a final yes/no prompt, add **`--prune`**. This is an explicit instruction to delete raw video after a completed review and saved results. If there are no accepted trials or a trial start is still pending, the runner keeps video even with this flag. Use `--keep-video` to skip the cleanup question and retain video.

```sh
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --wall top --name trial2_top --prune
```

To resume an existing unpruned recording without recording again:

```sh
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py --run RECORDING_TIMESTAMP
```

`--key PATH`, `--host USER@IP`, and `--plot-python PATH` override connection/plotting defaults. The runner uses this session's temporary key when present; otherwise normal SSH configuration. Keep the Jetson powered with its USB data cable connected. If a stage fails, later stages and automatic cleanup do not proceed. Already saved data is retained. To preview the workflow without SSH/capture/GUI, add `--dry-run`.

The individual commands below remain available for troubleshooting or rerunning a single stage.

## 1. SSH from the Mac, then record on the Jetson

Keep the Jetson powered and connect its USB data port to the Mac. Open **Terminal on the Mac** and run:

```sh
ssh -i /private/tmp/physicsStudy_jetson_20261108 jetson@192.168.55.1
```

After the prompt changes to the Jetson shell, run:

```sh
cd ~/air-hockey-study
python3 physicsStudy/record_study.py --seconds 10 --air-state on --notes 'Repeated top-wall trials'
```

Allow about two seconds for camera startup, then slide the puck. Ten seconds is the current working duration: the Jetson has limited free disk space, and recording uses about 31 MB/s. A 30-second request was rejected by the free-space check. The recording command prints its result and a line such as:

```text
Saved: /home/jetson/air-hockey-study/physicsStudy/runs/20230302T135012_893632Z
```

Copy the last folder name, **`20230302T135012_893632Z`**, for the Mac commands below. Type `exit` to leave SSH and return to the Mac shell. Run Mac processing commands from `/Users/jackkugler/ECE459`, not from the SSH session.

Alternatively, start capture directly from the Mac without entering an interactive Jetson shell:

```sh
ssh -i /private/tmp/physicsStudy_jetson_20261108 jetson@192.168.55.1 'cd ~/air-hockey-study && python3 physicsStudy/record_study.py --seconds 10 --air-state on --notes "Repeated top-wall trials"'
```

The key is temporary. If SSH reports that the identity file is inaccessible, restore/configure SSH access rather than changing the camera scripts.

Defaults: `/dev/video0`, 1280×720, 120 FPS, native MJPEG. A three-second live test saved 360 frames at 120.02 FPS with no failed reads. Longer sessions and different scene complexity still need throughput checks. The recorder verifies raw JPEG packets, checks estimated free disk space, and reports actual saved FPS and interval statistics. It never fabricates timestamps from nominal FPS or discards frames to maintain a playback rate.

Each recording gets one folder containing:

- `frames.mjpg`: concatenated original camera JPEG packets, without re-encoding.
- `frames.csv`: each read attempt's start/end time, success, byte offset and packet length.
- `metadata.json`: mode, measured frame delivery, air setting, notes and puck radius.
- `first_frame.png`: a preview decoded after capture ends.

Index timestamps are monotonic **host arrival times, not sensor exposure times**. Use the actual timestamps for velocities, not nominal 1/120-second spacing. Host/driver buffering can still bias timing. The Jetson currently reports a 2023 wall-clock date; that affects folder names, not relative frame times. Correct its system clock before relying on calendar dates.

The default puck radius is **28 mm**, reused from `puckTracking/configs/dry_run.json` as requested; it remains provisional. Override using `--puck-radius-mm` when measured.

## 2. Fetch and extract positions on the Mac

From the ECE459 repository root:

```sh
python3 physicsStudy/sync_jetson.py fetch --key /private/tmp/physicsStudy_jetson_20261108
puckTracking/.venv/bin/python physicsStudy/process_study.py physicsStudy/runs/jetson/RECORDING_TIMESTAMP
```

### What replaces RECORDING_TIMESTAMP?

`RECORDING_TIMESTAMP` means the **exact folder name printed after `Saved:`**, not today's date, a frame timestamp, or your chosen PNG/CSV name. In the example above it is `20230302T135012_893632Z`. Future recordings print a different folder name; copy that new name each time. The Jetson's incorrect calendar explains the 2023 prefix.

For that example recording, the full Mac commands would be:

```sh
cd /Users/jackkugler/ECE459
python3 physicsStudy/sync_jetson.py fetch --key /private/tmp/physicsStudy_jetson_20261108
puckTracking/.venv/bin/python physicsStudy/process_study.py physicsStudy/runs/jetson/20230302T135012_893632Z
puckTracking/.venv/bin/python physicsStudy/review_trials.py physicsStudy/runs/jetson/20230302T135012_893632Z --wall top --name trial1_top
```

**This particular recording has already been processed and its video deleted after review**, so it cannot be replayed or re-detected. Use the same command pattern with the folder name from your **next** capture. To see locally fetched folders:

```sh
ls physicsStudy/runs/jetson
```

The recording folder and result name are separate: `20230302T135012_893632Z` identifies the captured data; `trial1_top` names the exported PNG/CSV set. For a new recording, use `--name trial2_top` or omit `--name` for automatic numbering. Existing results from another set cannot be overwritten.

You can still regenerate the existing first plot without video:

```sh
python3 physicsStudy/review_trials.py physicsStudy/runs/jetson/20230302T135012_893632Z --plot-only
```

Offline processing automatically calibrates from the first decodable frame using the existing `puckTracking/auto_calibrate.py` detector and measured wall offsets. It saves `calibration.json`, `calibration.preview.png`, and `positions.csv`. Every input row retains its original capture timestamp. Missing or undecodable frames and ambiguous puck detections break tracks rather than silently bridging them. Raw frames remain available for reprocessing.

Clear all five large blue dots for the initial frame. The study uses minimum blue saturation 80 to reject observed pale glare; the shared detector retains its original default. Independent center consistency error must be at most 5 mm. Inspect the saved labels, axes and magenta inner-wall boundary before interpreting results. This check is not a physical accuracy guarantee. Lens distortion and puck-height parallax remain uncorrected.

To reuse a calibration for unchanged mounting and mode, add `--calibration PATH`. Source, requested mode, and actual image dimensions are checked. A moved camera at the same index cannot be detected automatically. Calibration runs on the Mac from the recorded frames, using the same image geometry as the trials.

The current calibration reports some table corners outside the image. Adjust mounting for full-table studies, or restrict trials to fully visible wall regions. Verify known physical positions near the center and walls. Camera field of view and sufficient table coverage are distinct requirements.

Keep only the studied red puck visible in the playing surface. Remove spare pucks and park/remove the red paddle. Multiple accepted red contours are labeled ambiguous; there is no automatic identity guess. Existing HSV and contour settings come from `puckTracking/configs/diagnostics.json`.

## 3. Mark wall trials and plot on the Mac

```sh
puckTracking/.venv/bin/python physicsStudy/review_trials.py physicsStudy/runs/jetson/RECORDING_TIMESTAMP --wall top
```

The review window starts paused with the puck outlined in green, a short tracking trail, capture time, detection status and local fitted X velocity. Click the window to give it keyboard focus.

- Drag the frame slider to seek. `p` plays/pauses at quarter speed by default (`--speed` changes this). `n` advances one frame; `b` goes back one frame.
- Press **Space** after your hand has released the puck to mark a trial start. Press **Space** again after the rebound, before your hand touches it, to mark its end.
- `u` cancels a pending start or removes the last trial. `q` saves, closes the video and generates the graph.

Each interval must contain one clean bounce at the selected wall. The default is the **top long wall (X-min)**. In the current calibration X increases downward across the table: incoming `vx < 0`, outgoing `vx > 0`. A bounce at a different wall than selected, corner contacts, missing fit data or multiple bounces are rejected with a reason. Undo and remark a wider/cleaner interval if needed. Start after hand release and end before the next pickup. Local velocity shown during playback is only a short-window estimate; final contact velocities come from separate before/after fits.

Markers are autosaved to `trials.json` and restored when reopening. The named CSV in `physicsStudy/results/` retains each marked range, result/rejection, incoming/outgoing velocity vectors, restitution, translation energy loss, sample counts and fit residuals. New intervals cannot overlap previous ones. Rejected trials remain documented but are excluded from the plot.

On exit the tool saves one named PNG/CSV pair in **`physicsStudy/results/`**. The first set is **`trial1_top.png` / `trial1_top.csv`**; it contains ten individually marked bounces. A filename names a recording/review set; each CSV row is a bounce within that set. The default next set is `trial2_top`; numbering increases globally across wall labels. A saved set keeps its name when reopened. An explicit `--name my_wall_test` overrides automatic naming; an unrelated existing output cannot be overwritten.

The plot shows outgoing normal speed against incoming normal speed in m/s. For the top wall this is **+vx versus -vx**. Each point is a bounce; the equality line represents e=1. With two or more points, the displayed fit is constrained through the origin: slope `sum(incoming*outgoing) / sum(incoming**2)`. Each CSV row also retains its own `e = outgoing/incoming`, full velocity components and translational energy loss. The fit is descriptive, not a complete uncertainty estimate.

Plotting launches an automatically verified NumPy/Matplotlib interpreter after the OpenCV review window closes. Use `--plot-python PATH` if needed. Regenerate a plot without opening video using:

```sh
python3 physicsStudy/review_trials.py physicsStudy/runs/jetson/RECORDING_TIMESTAMP --plot-only --name trial1_top
```

For the broader automatic friction/trajectory report, `python3 physicsStudy/study_analysis.py RECORDING_DIRECTORY` remains available. It writes an `analysis/` subfolder independently of the manually selected wall trials.

For repeated wall trials, launch at a visible wall, keeping hands and paddle clear through impact and both velocity windows. No restart is needed between launches. Each isolated near-wall reversal can become a separate trial. Default fits use 70 ms on either side and a 15 ms guard around the candidate split; at least five samples per side are required. Allow roughly 0.2 s between contacts. Avoid corners, goal openings and moving boundaries. `--window-ms` controls fit duration for sensitivity checks.

For a stationary wall, normal restitution is `e = |v_normal_out / v_normal_in|`. Translational energy loss fraction is `1 - speed_out² / speed_in²`; the full speed is used, not just its normal component. Absolute loss in joules requires measured puck mass. Spin, vibration and sound are not measured. Negative loss calls for review. Compare walls and incidence angles separately using the saved wall identity and velocity vectors.

For friction, release the puck into an uninterrupted interior slide for at least 0.35 s. Repeat at different speeds and in opposite directions while keeping air state consistent. A quadratic position fit gives deceleration opposing motion and `effective_mu = deceleration / 9.80665`. This is an effective Coulomb-model parameter: drag, slope, spin and airflow can contribute. Inspect speed dependence and fit flags. Tracks break at missing detections, sharp turns, wall zones and arrival gaps over 50 ms; hands or straight-line disturbances can still evade these checks.

Fit standard errors exclude calibration error, timestamp jitter, correlated noise, distortion and model bias. Paddle/corner review is available through the separate modes described below and in COMMANDS.md.

## Velocity calculation: exact method and timing

1. **Positions and time:** Each recorded frame is decoded and detected at full 1280×720 resolution on the Mac. The homography maps the puck center from pixels into table millimeters; the estimator converts this to meters. Time is the original Jetson host-arrival time from `frames.csv`, not review playback time or frame number divided by 120.
2. **Manual boundaries:** Space marks a start after hand release and an end before the next hand contact. Only positions inside those boundaries are eligible. Missing/ambiguous detections, segment changes and gaps over 50 ms break tracks. No fit bridges such a break.
3. **Candidate split:** Within a marked interval, the estimator scans candidate split times `tc`. Incoming positions are taken from `[tc-85 ms, tc-15 ms]`; outgoing positions from `[tc+15 ms, tc+85 ms]`. Each window is therefore **70 ms long**, with a nominal 30 ms gap around the candidate split. `--window-ms` changes the 70 ms width; the 15 ms guard is currently fixed.
4. **Velocity fit:** On each side, unweighted ordinary least squares fits `x(t) = x0 + vx*(t-tmean)` and `y(t) = y0 + vy*(t-tmean)`. The slopes are the incoming/outgoing velocity vectors. This uses multiple positions, not the difference between two frames. At 120 FPS, 70 ms normally includes **8 or 9 positions** depending on sample timing and interval endpoints. At least five are required. In `trial1_top`, every accepted bounce used **9 incoming and 9 outgoing positions**.
5. **Contact estimate/checks:** The incoming/outgoing lines are intersected in the wall-normal coordinate to estimate impact time. That time must lie between the last incoming and first outgoing position. The intersection must be within 25 mm of the expected puck-center contact coordinate (wall position offset by puck radius). The normal velocity must reverse, its magnitude must exceed 0.15 m/s on each side, both 2D position-fit RMS errors must be at most 3 mm, and contact must be away from corners. A marked interval must yield exactly one accepted wall event.
6. **Restitution:** For the top wall, `e = vx_out / (-vx_in)`. For other stationary flat walls, use outgoing/incoming normal speed, as in the table below. The plotted through-origin slope combines the accepted bounce measurements.

These are **average velocities over short windows before and after contact**, not exact instantaneous velocities at the collision. The candidate split is not a separately observed contact frame: its 15 ms guard is not guaranteed to be 15 ms from the final fitted impact time. The estimator does not currently compensate for friction/deceleration between the fit windows and contact. Changing `--window-ms` is a useful sensitivity check.

For example, bounce 1 in `trial1_top` has fitted impact time **0.590682 s**. Its incoming fit uses **0.491432–0.558091 s**, and its outgoing fit uses **0.591424–0.658084 s**, nine positions on each side. This example shows why the velocities should be described as finite-window estimates rather than two frames immediately adjacent to contact. CSV columns `candidate_split_s`, `incoming_start_s`, `incoming_end_s`, `outgoing_start_s`, `outgoing_end_s`, sample counts and RMS errors make the fits traceable to `positions.csv`.

Energy loss is computed from the **full** fitted speed: `1 - (vx_out²+vy_out²)/(vx_in²+vy_in²)`. It measures loss of puck translational energy between the two fits. It is not a direct measurement of energy absorbed solely by the wall: spin, sound, deformation, table/air effects and fit timing can contribute. For purely normal motion the loss fraction reduces to `1-e²`.

## Tangential wall coefficient k

Wall studies now estimate **both** the normal coefficient `e` and signed tangential velocity ratio **`k = vt_out / vt_in`**, using the same before/after position fits. Top/bottom walls use Y as tangential; left/right walls use X. X and Y slopes are fitted independently: equal incoming/outgoing angles and `k=e` are **not** imposed.

- `k = 1`: tangential center velocity is unchanged.
- `0 < k < 1`: tangential speed decreases without reversing.
- `k < 0`: tangential velocity reverses.
- `k > 1`: tangential center velocity increases; inspect spin/contact behavior and measurement quality rather than automatically rejecting it.

This is a **translational tangential-response ratio**, not a Coulomb friction coefficient or a universal material constant. Contact-point slip also depends on puck spin, which is not measured. Its sign convention is explicitly `out/in` with no leading minus sign.

The ratio is suppressed if `abs(vt_in)` is below `max(0.05 m/s, 3*SE(vt_in))`. The fixed floor and three-fit-SE condition avoid dividing by a near-zero/poorly resolved incoming component. This is a heuristic conditioning check, not a full uncertainty bound. A bounce remains eligible for normal restitution and full-vector energy measurements even when k is suppressed. Tangential incoming/outgoing velocities and `tangential_velocity_change_m_s` are retained regardless.

The CSV adds `tangential_axis`, `incoming_tangential_m_s`, `outgoing_tangential_m_s`, `tangential_coefficient`, `tangential_coefficient_fit_se`, `tangential_min_incoming_m_s`, and `tangential_coefficient_status`, alongside the existing tangential velocity change. A blank k with `incoming_tangential_too_small` is deliberate, not zero. For new fits the approximate propagated standard error is:

`SE(k)^2 = SE(vt_out)^2/vt_in^2 + vt_out^2*SE(vt_in)^2/vt_in^4`

This assumes independent before/after fit errors. Calibration, timestamps, correlated segmentation errors, spin and model bias remain outside this fit-only uncertainty.

Named wall PNGs now have **two panels**: outgoing normal speed versus incoming normal speed, and **signed outgoing tangential velocity versus signed incoming tangential velocity**. The k=1 reference line indicates no tangential change. Only usable k measurements enter the tangential panel and its fit through the origin, `k_fit = sum(vt_in*vt_out)/sum(vt_in^2)`. This slope is a descriptive fit, not the arithmetic mean of per-bounce ratios. Near-head-on omitted counts are displayed; make deliberately oblique launches when testing tangential response.

Existing saved sets can be upgraded without video by rerunning `review_trials.py RUN --plot-only`. Their stored vectors provide k, but if original tangential fit standard errors were not saved, `tangential_coefficient_fit_se` stays blank and status is `ok_fit_se_unavailable` for otherwise usable ratios. Only the 0.05 m/s floor can be applied in that case; uncertainty is not invented. Reopening an unpruned video refits from positions and yields the new fit-SE fields. Historical curated `examples/` are not automatically overwritten.

The full translational energy calculation is unchanged: `loss = 1 - (vn_out^2+vt_out^2)/(vn_in^2+vt_in^2)`. Where both ratios are defined, this equals `1 - (e^2*vn_in^2+k^2*vt_in^2)/(vn_in^2+vt_in^2)`. Neither `1-e^2` alone nor `1-k^2` alone generally gives the total translational loss.

## Other walls, paddle and corners

The same Mac review command supports all four flat walls:

| Image wall | Option | Incoming coordinate | Outgoing coordinate |
| --- | --- | --- | --- |
| Top long wall | `--wall top` | `-vx` | `+vx` |
| Bottom long wall | `--wall bottom` | `+vx` | `-vx` |
| Left end wall | `--wall left` | `-vy` | `+vy` |
| Right end wall | `--wall right` | `+vy` | `-vy` |

For example:

```sh
puckTracking/.venv/bin/python physicsStudy/review_trials.py physicsStudy/runs/jetson/NEW_RECORDING --wall bottom --name trial2_bottom
```

Record one wall per set. Mark intervals around one bounce as before; avoid goals and verify that the entire collision region is visible. The current image does not contain every extrapolated table corner, so verify/reposition before studying an end wall. A different `--wall` cannot silently relabel saved top-wall results.

**Stationary paddle:** Use `review_trials.py RUN --collision paddle --paddle-mode stationary`. Mark start/end with Space and click the physical paddle center on a frame inside the trial. Impact is detected from a sharp change in velocity; `i` is an optional override. The line of centers at impact gives the contact normal. The fitted puck center separation must match the sum of the puck/paddle radii within 25 mm. Multiple center marks must remain within 5 mm of their mean in stationary mode. A single click relies on the operator keeping the paddle fixed. The default paddle radius is the provisional 49.5 mm value from puckTracking; supply a measured `--paddle-radius-mm` when available. Click the physical paddle center, never the mount proxy. Height/parallax and click uncertainty remain measurement limitations.

**Moving paddle (optional):** The same tool with `--paddle-mode moving` requires center marks on at least five frames in each 70 ms fit window, separated from impact by 15 ms. It fits physical paddle-center velocity before and after contact, interpolates/extrapolates both paths to contact, and uses `e = -[(v_puck,out-u_paddle,out) dot n] / [(v_puck,in-u_paddle,in) dot n]`. For an ideal circular paddle, rotation about its center contributes tangential contact velocity but no normal component; general paddle geometries/rotation require additional contact-point kinematics. Puck translational energy may increase; that is not total system energy loss. These annotations are manual measurements, not automatically inferred physical paddle poses.

**Corners:** Use `--collision corner --corner top-left` (or another named corner). Incoming/outgoing vectors and translational energy change are available from a velocity-change impact estimate. The default model treats the marked interval as a corner event and plots speed out versus speed in, leaving material restitution undefined. A single rounded-wall contact can additionally use `--normal NX NY` when its inward normal is known independently. Unresolved double-wall impacts do not have a unique flat-wall restitution coefficient. If contacts are separated in time, mark/analyze each separately. A supplied normal must describe the actual contact, not merely a corner bisector or the observed velocity jump.

For paddle/corner modes the impact finder scans fits and requires a velocity-vector change of at least **0.2 m/s**, incoming speed at least **0.15 m/s**, before/after path intersection within the gap between fits, and a meeting error no more than **10 mm**. Distinct candidate impact-time clusters separated by more than twice the window-plus-guard are rejected as multiple events. Use `i` to correct an event only after inspecting the frames. After impact selection, final 70 ms velocity fits are placed **15–85 ms before/after the selected impact frame**, must each have at least five uninterrupted samples, RMS position error at most 3 mm, and contact trajectories meeting within 25 mm. This frame-selected method is distinct from the original flat-wall scan described above; automatic time is quantized to the nearest captured frame. No detection alone proves an interaction was a collision rather than hand interference.

For red paddle/puck recordings, `process_study.py RUN --puck-size-filter` uses calibrated radius to remove paddle-sized contours. Merged/ambiguous contours still remain missing, and the reviewer must check the overlay. Paddle/corner modes permit a detection gap at contact inside the excluded guard, while requiring continuous tracking within each fitting window. All results remain finite-window estimates with calibration, timestamp, segmentation and geometry uncertainty.

Restitution uses relative normal velocities; for a fixed wall this reduces to the normal puck-speed ratio. References: [Jönköping University, impact and restitution](https://mechanics.ju.se/Kinetics/ImpulseMomentum.html), [Mechanics Map, surface collisions](https://eng.libretexts.org/Bookshelves/Mechanical_Engineering/Mechanics_Map_%28Moore_2nd_Edition%29/11%3A_Impulse_and_Momentum_in_Particles/11.04%3A_Surface_Collisions_and_the_Coefficient_of_Restitution).

## Remove reviewed video to reclaim storage

After reviewing, naming and exporting results:

```sh
python3 physicsStudy/sync_jetson.py prune --run RECORDING_TIMESTAMP --key /private/tmp/physicsStudy_jetson_20261108
```

This verifies that named PNG/CSV results and positions exist and there is no pending trial start. It deletes **only that recording's `frames.mjpg` on the Jetson and Mac**. Numerical positions, frame timestamps, calibration, metadata, snapshots and trial markers remain. Video playback and re-detection from images are unavailable afterward; fits and plots can still be regenerated from retained positions/markers. Cleanup is explicit, not automatic on `q`.

The video for the completed `trial1_top` set has been removed from both machines. About 314 MB was freed on each. Other recordings are untouched. Result images/CSVs are generated data in ignored `results/`; source remains Git-ready. Fetch uses `--ignore-existing` so a later download does not overwrite Mac-processed metadata with the original Jetson metadata; fetch only after capture completes.

## Running the study and automated test suite

Physical workflow: record on Jetson → fetch on Mac → `process_study.py` → `review_trials.py` with Space boundaries → inspect named PNG/CSV → explicit `prune` when satisfied. Commands for each step are above.

From the **ECE459 root on the Mac**, run the automated suite with the existing OpenCV environment:

```sh
puckTracking/.venv/bin/python -m unittest discover -s physicsStudy -p 'test_*.py' -v
```

Run just the signed-wall and naming tests:

```sh
puckTracking/.venv/bin/python -m unittest discover -s physicsStudy -p test_review_trials.py -v
```

These tests use synthetic ground-truth motion and saved fixtures, never open the physical camera and never move motors. They check velocity signs, known restitution and energy, all four walls, invalid/incomplete intervals, corner rejection, missing-frame boundaries, names/collision protection, calibration/glare, and preservation of capture timestamps during offline processing. A reference-image test may skip when that Mac-only image is absent. Passing software tests does not establish camera calibration accuracy or a physical restitution value.

For optional synthetic plots and source deployment:

```sh
python3 physicsStudy/demo_study.py
python3 physicsStudy/study_analysis.py physicsStudy/runs/synthetic_demo
python3 physicsStudy/sync_jetson.py deploy --key /private/tmp/physicsStudy_jetson_20261108
```

Only recorder/config files are deployed. The temporary task key can be replaced by normal SSH configuration. Synthetic plots are not physical table measurements.

## Repository data policy

`physicsStudy/.gitignore` excludes generated `runs/`, `results/` and raw video files. The small `examples/` folder retains one reviewed top-wall and one bottom-wall PNG/CSV pair. These selected examples are eligible for Git; no trial files have been automatically committed. No physically validated paddle/corner examples have yet been collected.

## Delete an entire trial set (different from video pruning)

```sh
python3 physicsStudy/delete_trial.py trial7_right --dry-run
python3 physicsStudy/delete_trial.py trial7_right
```

The first command previews without SSH or deletion. The second lists the exact recording folders and named files, then requires typing `trial7_right` to confirm. It deletes the entire recording folder on both Mac and Jetson, plus the matching generated PNG/CSV and any curated example copies of that same name. This includes positions, timestamps, calibration, metadata and review markers—not just video. Source code and other trials remain. Rejected, incomplete and failed sets can also be deleted. Nothing can be replayed or reanalyzed afterward.

Use the full set name, such as `trial7_right`, not just `trial7`. If automatic lookup is ambiguous/unavailable, add `--run EXACT_RECORDING_FOLDER_NAME`. Fetch first if you need name lookup for a recording still only on the Jetson. SSH uses the current temporary task key automatically when present; `--key PATH` / `--host USER@IP` can override it. `--yes` explicitly skips the final typed-name confirmation. If SSH fails, Mac files are retained so deletion can be retried.
