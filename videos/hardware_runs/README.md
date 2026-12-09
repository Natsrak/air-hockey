# Trajectory planner videos

The overlays show the model target, the target sent to the Pico, and the
Pico's scheduled approach and braking path on the rink footage. The model
filename appears alongside the path legend at the bottom of the video.

- `trajectory-overlay-first.mp4` used `xy_i05_seed202.npz`.
- `trajectory-overlay-OJPmT5.mp4` used `xy_selfplay_seed402_task047_step000196608.npz`.

## Watch in QuickTime Player

From the repository root.

macOS:

```sh
open -a "QuickTime Player" videos/hardware_runs/trajectory-overlay-first.mp4
```

Windows (PowerShell), in the default video player:

```powershell
Start-Process videos/hardware_runs/trajectory-overlay-first.mp4
```

You can also open this folder in Finder and double-click the MP4. Press Space
to play or pause, and drag the playhead to inspect an overlay. The current
video was exported at quarter speed, so QuickTime's normal playback already
shows the run in slow motion.

## Record a 10-second run on the Jetson

The launcher accepts an exported RL model through the `MODEL` environment
variable. List the models on the Jetson and set `model` to the one you want.
Use an absolute path if the model is outside `~/models`. On the Jetson (Linux):

```bash
ls -1 "$HOME"/models/*.npz
model="$HOME/models/xy_i05_seed202.npz"  # Replace the filename for another model.
```

Stop any other RL session, clear the gantry travel, and turn on motor power.
Run these commands in the same Jetson terminal. The `READY` line shows the
selected model. Wait for it, then feed the puck.

```bash
cd ~/refactor
mkdir -p "$HOME/benchmark-captures"
capture_dir=$(mktemp -d "$HOME/benchmark-captures/trajectory-capture.XXXXXX")
echo "Capture folder: $capture_dir"

CONTROLLER=rl MODEL="$model" bash run_continuous.sh \
  --trigger-mode continuous --clamp-to-workspace --seconds 10 \
  --trace-trajectories --log "$capture_dir/trajectory.jsonl" \
  --record-video "$capture_dir/rink-video"
```

The `ready` event in `trajectory.jsonl` records the model's absolute path and
SHA-256 for each run. Tracking uses the full-rate 120 fps YUY2 camera feed.
The video recorder selects up to 60 frames per second and compresses those
frames to JPEG in a separate writer. The overlay exporter also reads older
MJPEG captures.

## Copy the run to your Mac

From `src/` on your laptop, replace `trajectory-capture.ABC123`
with the folder name printed by the Jetson.

macOS:

```sh
run_name=trajectory-capture.ABC123
mkdir -p build/trajectory-captures
scp -r "jetson@192.168.55.1:benchmark-captures/$run_name" build/trajectory-captures/
```

Windows (PowerShell):

```powershell
$run_name = "trajectory-capture.ABC123"
New-Item -ItemType Directory -Force build/trajectory-captures | Out-Null
scp -r "jetson@192.168.55.1:benchmark-captures/$run_name" build/trajectory-captures/
```

## Export the overlay MP4 into this folder

Before your first export, install OpenCV and Matplotlib in the repo's Python
environment. This also fixes `No module named 'cv2'`. Same on macOS and Windows:

```sh
python -m pip install opencv-python-headless matplotlib
```

Keep using the same terminal, in `src/`, so `run_name` is still set.

macOS:

```sh
capture="build/trajectory-captures/$run_name"
report="$capture/report"
video="../videos/hardware_runs/trajectory-overlay-${run_name#trajectory-capture.}.mp4"

python tools/compare_trajectories.py "$capture/trajectory.jsonl" --video-capture "$capture/rink-video" --output-dir "$report" --video-speed 0.25 &&
cp "$report/overlays.mp4" "$video" &&
open -a "QuickTime Player" "$video"
```

Windows (PowerShell):

```powershell
$capture = "build/trajectory-captures/$run_name"
$report = "$capture/report"
$video = "../videos/hardware_runs/trajectory-overlay-$($run_name -replace '^trajectory-capture\.', '').mp4"

python tools/compare_trajectories.py "$capture/trajectory.jsonl" --video-capture "$capture/rink-video" --output-dir "$report" --video-speed 0.25
if ($LASTEXITCODE -eq 0) { Copy-Item "$report/overlays.mp4" $video; Start-Process $video }
```

The CSV and plots stay in the run's report folder. Omit `--video-speed 0.25`
to export at real-time speed.

## Record from the touchscreen and import on the Mac

On the Jetson touchscreen, tap **Benchmarks → Trajectory planning**, select
an exported RL model, then tap **Record 30 s**. Play once the countdown starts.
**Stop robot** ends the run early. The capture is saved to
`~/benchmark-captures/`. At 720p in YUY2 mode, the recorder checks for about
425 MB of free space before a 30-second run. The actual file size varies by
scene. The touchscreen and the latest
refactor runner must both be deployed. The recorder can also be run directly
on the Jetson (Linux):

```sh
python3 ~/touchscreen/record_benchmark.py \
  --launcher ~/refactor/run_continuous.sh --model ~/models/xy_i05_seed202.npz
```

From `src/` on the Mac, import the latest completed capture and open the
trajectory overlay in QuickTime. The importer uses OpenCV and MuJoCo in
the local Python environment. The command is the same on Windows; `--open`
uses the macOS `open` command.

```sh
python tools/import_benchmark.py --open --video-speed 1
```

Use `--video-speed 0.5` for half speed, or omit the option for the default
quarter-speed export. Use **More Controls → Playback Speed** in QuickTime to
adjust playback after opening the video. That control is relative to the
exported speed, so export at `1` to start from real time.
[Apple QuickTime Player guide](https://support.apple.com/en-ca/guide/quicktime-player/qtp6cee0761b/mac)

Use `--host user@hostname` for another Jetson, `--capture trajectory-capture.ID`
for a specific run, or `--local PATH` for an original capture already copied
to the Mac. When setting a custom touchscreen `--benchmark-root`, also pass
the corresponding `--remote-root` to the importer. Completed captures can be
removed manually from the Jetson after verifying the local copy.

Inside the local capture, `benchmark-report/review.json` lists candidate IDs,
MP4 playback times, tracking issues, and the reason a shot is awaiting review
or could not be reconstructed. Review the clip in QuickTime. To confirm that
a shot scored or dismiss it, save `benchmark-report/labels.json` next to the
review, for example:

```json
{"1:3411": "goal", "1:3799": "reject"}
```

Rerun the importer for that capture to update the report and `episodes.jsonl`.
When a capture records a limit switch trip, `benchmark-report/limit_trips.csv`
lists the switch, reported move ID, last measured mallet position and its age,
commanded target, and planned peak Y when available. The QuickTime export
labels the recovery and keeps its footage when the camera stays connected.
A confirmed goal still needs enough footage and telemetry to pass the physics
comparison. Hardware and tracking faults are listed as diagnostics.

### Replay and train

Copy `src/decision_making/rl/configs/match_2d_recorded.json` to a working config
and replace its example `recorded_episodes` path with one or more nonempty
episode files. Run these from `src/` (same on macOS and Windows):

```sh
python -m decision_making.rl.recorded_shots path/to/working-config.json
python -m decision_making.rl.train_ppo --config path/to/working-config.json
```

The replay holds the robot's initial motion and reports the result. PPO
controls the mallet immediately and reports `goal_conceded_rate`. For a
held-out evaluation, use `--evaluation-config path/to/held-out-config.json`
with whole capture sessions excluded from training. Set
`training.evaluation_episodes` to at least the number of shots you want it
to cover. The policy observes the normal match features. The recorded shot
sets the initial puck and robot state. The physics engine advances the shot
and resolves contacts.

To fine-tune a compatible existing policy, use the
[actor transfer command](../../src/decision_making/rl/README.md) with its training
`.pt` checkpoint and the recorded-shot config. Match the policy's network,
action mode, control period, workspace, and motion limits. The Jetson
`.npz` is an inference export and does not contain the training checkpoint.
