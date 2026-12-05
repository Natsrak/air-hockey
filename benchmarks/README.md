# Trajectory planner videos

The overlays show the model target, the target sent to the Pico, and the
Pico's scheduled approach and braking path on the rink footage. The model
filename appears alongside the path legend at the bottom of the video.

- `trajectory-overlay-first.mp4` used `xy_i05_seed202.npz`.
- `trajectory-overlay-OJPmT5.mp4` used `xy_selfplay_seed402_task047_step000196608.npz`.

## Watch in QuickTime Player

From the repository root on your Mac, run:

```bash
open -a "QuickTime Player" benchmarks/trajectory-overlay-first.mp4
```

You can also open this folder in Finder and double-click the MP4. Press Space
to play or pause, and drag the playhead to inspect an overlay. The current
video was exported at quarter speed, so QuickTime's normal playback already
shows the run in slow motion.

## Record a 10-second run on the Jetson

The launcher accepts an exported RL model through the `MODEL` environment
variable. List the models on the Jetson and set `model` to the one you want.
Use an absolute path if the model is outside `~/models`.

```bash
ls -1 "$HOME"/models/*.npz
model="$HOME/models/xy_i05_seed202.npz"  # Replace the filename for another model.
```

Stop any other RL session, clear the gantry travel, and turn on motor power.
Run these commands in the same Jetson terminal. The `READY` line shows the
selected model. Wait for it, then feed the puck.

```bash
cd ~/refactor
capture_dir=$(mktemp -d /dev/shm/trajectory-capture.XXXXXX)
echo "Capture folder: $capture_dir"

CONTROLLER=rl MODEL="$model" bash run_continuous.sh \
  --trigger-mode continuous --clamp-to-workspace --seconds 10 \
  --trace-trajectories --log "$capture_dir/trajectory.jsonl" \
  --record-video "$capture_dir/rink-video"
```

The `ready` event in `trajectory.jsonl` records the model's absolute path and
SHA-256 for each run.

## Copy the run to your Mac

From the repository root on your Mac, replace `trajectory-capture.ABC123`
with the folder name printed by the Jetson. Copy the run before rebooting
the Jetson because `/dev/shm` is cleared on reboot.

```bash
run_name=trajectory-capture.ABC123
mkdir -p build/trajectory-captures
scp -r "jetson@192.168.55.1:/dev/shm/$run_name" build/trajectory-captures/
```

## Export the overlay MP4 into this folder

Before your first export, install OpenCV and Matplotlib in the repo's Python
environment. This also fixes `No module named 'cv2'`.

```bash
.venv/bin/python -m pip install opencv-python-headless matplotlib
```

Keep using the same Mac terminal so `run_name` is still set.

```bash
capture="build/trajectory-captures/$run_name"
report="$capture/report"
video="benchmarks/trajectory-overlay-${run_name#trajectory-capture.}.mp4"

.venv/bin/python tools/compare_trajectories.py "$capture/trajectory.jsonl" \
  --video-capture "$capture/rink-video" --output-dir "$report" --video-speed 0.25 &&
cp "$report/overlays.mp4" "$video" &&
open -a "QuickTime Player" "$video"
```

The CSV and plots stay in the run's report folder. Omit `--video-speed 0.25`
to export at real-time speed.
