# Current checkpoint: contact-goal packet for gantry/

**Before motors:** run `python puckTracking/test_serial_controller.py` to exercise the team's actual serial client through a fake USB connection. No physical port or pySerial package is needed. See [SERIAL_TESTS.md](SERIAL_TESTS.md): the first test now arrives at rest, which matches the shared client. A scoped RestGantry wrapper adds hardcoded SET_POS initialization and state confirmation; the configured paddle center is X=0.34805 m, Y=0.3429 m; physically place the paddle there before initialization.

**All trajectory planning belongs to `gantry/trajectory.cpp`.** `puckTracking` only detects the puck, converts to millimeters, offsets to the paddle-center contact position, transforms the heading, and prepares the JSON goal packet. It no longer imports the separate Python `trajectory_planning` package or generates staging/follow-through paths.

Run `python puckTracking/tracking.py --dry-run` from the ECE459 root. Select the paddle, then press **p** to prepare one contact request from a fresh frame; **r** resets. The fake controller records a single MOVE arriving at rest. A scoped initialization wrapper reuses the shared serial client in meters; it has only been tested with fake USB. No serial connection, real trajectory calculation, or motor movement occurs. See [DRY_RUN.md](DRY_RUN.md).

Normal HSV preview: `python puckTracking/tracking.py`. Puck/paddle filters, camera settings, and calibration are unchanged.

---

# Current work: HSV paddle mount and millimeter calibration

**Latest preview:** clean, narrow puck HSV mask plus the restored click-sampled paddle tracker. Click the exposed paddle surface. Cyan identifies the paddle proxy; rejected orange contour outlines are hidden unless `--show-rejected` is passed.

**Current rink orientation: robot defends LEFT and scores RIGHT.** O-zone dots are on the right; D-zone dots are on the left. Origin remains upper-left, X down the width, Y right along length. Earlier experiment notes below may use the old reversed zone labels.

Run `python puckTracking/tracking.py` from the ECE459 root. Click the exposed paddle surface once to identify the paddle assembly. Run `python puckTracking/calibrate.py` separately to select zone dots and the upper-left table origin, preview axes, and export one-time millimeter calibration. See [TRACKING_CALIBRATION.md](TRACKING_CALIBRATION.md) for the six-click order and limitations. No motor commands are sent. The mount is a visual proxy, not a physical paddle-center measurement.

---

# Current milestone: Part 1A diagnostic preview

For the Mac camera baseline (no calibration or motors), run:

```sh
python puckTracking/diagnostics.py
```

Run from the ECE459 root with the project's Python environment activated. The preview shows **every red contour**, baseline accept/reject reasons, dimensions, observed FPS, timing, and read failures. `s` saves a snapshot, `r` records up to 10 seconds, and `q` quits. A baseline pass is not confirmed puck identity; paddle separation is the next part.

See [DIAGNOSTICS.md](DIAGNOSTICS.md) for JSON settings, recordings, tests, and the first live observation checklist. This is the maintained entry point for the current staged work; the deployment and earlier experiment notes below are retained for reference.

---

# Current calibration and Jetson workflow

Start the Nano tracker manually. USB output to a Raspberry Pi Pico is described in [pico/README.md](pico/README.md); automatic boot startup is deferred.

Use **[nano/README.md](nano/README.md)** for the maintained deployment workflow: manual one-time calibration, exported coordinate axes, headless USB puck tracking, and automatic Ubuntu 18.04 startup. Only `nano/` needs to move to the Jetson. Existing root scripts are retained as experiments; they are not deployment dependencies.

On this Mac, start calibration with:

```sh
.venv/bin/python nano/calibrate_rink.py --output nano/calibration.json
```

For the most reliable cross-platform result, capture a frame on the Nano and calibrate that unchanged image on the Mac, as described in the deployment guide. The export is generated only after you select and accept the five landmarks. No automatic blue-dot detection is required.

---

The notes below describe earlier experiments and their interfaces.

# Red puck tracking

Use `puck_tracker.py` for camera troubleshooting and table coordinates. The original HSV experiments remain available. It keeps hsv_puck3's red thresholds and circularity filter, leaves the camera's default mode unchanged, retries startup, and reopens after consecutive failed reads. Every owned capture is released on exit. Retries cannot repair missing permissions, an unplugged camera, insufficient USB power, or unsupported camera modes.

## 1. Establish reliable capture

Use the existing environment:

```sh
.venv/bin/python puck_tracker.py --source 0 diagnose --cycles 10 --frames 60
```

Close other camera programs first. On macOS, allow camera access for the application launching Python in System Settings > Privacy & Security > Camera, then rerun. A denied or pending authorization prevents this check from testing the hardware. Camera index 0 is not guaranteed to identify the ArduCam; visually confirm the view:

```sh
.venv/bin/python puck_tracker.py --source 0 track
```

Press q to release the camera. If this is the wrong camera, repeat with `--source 1`. `camera_list.py` can probe indices but may include the built-in camera. Switch only to a source you have visually verified.

The diagnostic reports each attempt, negotiated mode, valid-frame failures, and cycle totals. Startup retries count toward a passing cycle. To test first-attempt startup reliability:

```sh
.venv/bin/python puck_tracker.py --source 0 --attempts 1 diagnose --cycles 20 --frames 60
```

Start with default resolution/FPS. Only after those pass, request a supported mode, for example:

```sh
.venv/bin/python puck_tracker.py --source 0 --width 640 --height 480 --fps 30 diagnose
```

Inspect the actual reported mode; camera drivers may ignore requests. If permissions are allowed and repeated opens still fail, compare the second camera with the same tests, then compare a direct USB port and another cable. Record which combinations fail. A camera that opens but drops frames points to a different failure than one that never opens. Requested 100 FPS is not proof the camera supports or delivers it.

OpenCV driver calls can block: the warmup interval limits retries between returned reads, but cannot interrupt a blocked native open/read. If a process hangs, stop it before starting another camera program.

## 2. Calibrate table coordinates

Measure the playing surface between the four visible inner corners. Keep the camera firmly mounted. Run the following with your actual dimensions (the values here are examples):

```sh
.venv/bin/python puck_tracker.py --source 0 calibrate --width-cm 100 --length-cm 200
```

The tool freezes a frame. Click these four points in perimeter order:

1. Origin: `(0, 0)`.
2. Adjacent corner in the positive X direction: `(width, 0)`.
3. Opposite corner: `(width, length)`.
4. Remaining corner: `(0, length)`.

Press Enter to save `table_calibration.json`, r to reset, or q to cancel. Width is the measured distance from click 1 to click 2; length is from click 2 to click 3. The display may be resized; OpenCV maps clicks to image coordinates.

```sh
.venv/bin/python puck_tracker.py --source 0 track --calibration table_calibration.json
```

Puck coordinates appear in the preview, terminal (twice per second), and a uniquely named CSV under `logs/`. CSV records every processed frame; missing detections have blank coordinates. Detection is restricted to the selected table polygon. Without calibration, only pixel positions are produced. Existing CSV files are never overwritten. Stop with q or Ctrl+C.

Four-corner calibration corrects perspective on a flat plane, not lens distortion. Wide-angle/fisheye distortion and puck height can cause centimeter errors, especially near edges. The existing `fisheye_tool.py` can estimate lens distortion, but its correction is **not integrated into this tracker**. Check known physical puck positions at the center and edges before using coordinates for robot control. Recalibrate after moving/replacing the camera or changing resolution, cropping, zoom, or focus settings that alter the image geometry. The tracker rejects a different source string or image size, but cannot recognize a replacement camera at the same index or a shifted mount.

## Jetson Nano

The new entry point selects V4L2 on Linux and AVFoundation on macOS. For a USB camera, prefer a stable Linux device name when available:

```sh
python3 puck_tracker.py --source /dev/v4l/by-id/YOUR_CAMERA_VIDEO_DEVICE diagnose
python3 puck_tracker.py --source /dev/v4l/by-id/YOUR_CAMERA_VIDEO_DEVICE track --calibration table_calibration.json --headless
```

Recreate table calibration on the Jetson using the same source and camera mode. Use a Jetson-compatible OpenCV build with GUI support for corner selection, or calibrate in a desktop session. CSI cameras require a camera-model-specific GStreamer pipeline and an OpenCV build with GStreamer support; pass the pipeline as `--source` and set `--backend gstreamer`. The exact camera model and USB versus CSI connection must be established before choosing that pipeline. Do not assume the macOS virtual environment or its OpenCV wheel can be copied to Jetson.

## Offline verification

```sh
.venv/bin/python -m unittest test_puck_tracker -v
```

Tests cover synthetic red-puck detection, table exclusion, perspective-coordinate conversion, and release/retry after a failed camera open. These do not establish hardware reliability or physical measurement accuracy.

## Five-dot rink calibration and live tracking

Run:

```sh
.venv/bin/python rink_tracker.py --source 0
```

This separate program reuses camera recovery and red-puck detection from `puck_tracker.py`. It uses your zone-dot center spacing: **38.735 cm across**, **92.075 cm along**. The robot goal must appear at image right. **X increases down the camera image; Y increases left, away from the robot goal.** The actual center blue dot defines `(0, 0)`.

1. Remove the puck. The program searches for filled blue circles, uses the largest as the center, and prefers dots enclosed by black circles, with larger dots ranked ahead of smaller ones within each group. Black surrounds are a preference rather than a requirement. It proposes labels when five rink landmarks are available. `D-top` and `D-bottom` are the upper/lower dots at image right, near the robot. `O-top` and `O-bottom` are at image left. `Center` is the center rink dot. Verify all labels visually before saving.
2. If extra blue objects prevent automatic selection, click the five blue-dot centers in this order: **D-top, D-bottom, O-top, O-bottom, Center**. These clicks choose local search regions; detected blue-pixel centroids supply the calibration coordinates. Press **r** to restart an incorrect selection. If a dot is obscured, its manually clicked center is allowed as a labeled best guess.
3. Press **Enter** when `best estimate ready: True`. There is no frame-hold requirement: each dot uses the median of its detections from the last three seconds, so the dots need not be visible simultaneously. One observation per dot is sufficient. If a dot has no recent detection, a manually clicked center may supply a labeled guess. The program writes `rink_calibration.json` and immediately enables puck tracking in centimeters.
4. Place the puck on the rink. Green outlines mark the puck; cyan outlines label blue dots. The side panel shows raw pixel and adjusted centimeter coordinates for the puck and every visible dot. Orange search circles and `MISSING / OBSCURED / ambiguous` identify landmarks that cannot currently be measured; `ESTIMATED` labels indicate a recent or manually supplied location rather than a current detection. The blue mask window helps diagnose lighting or color thresholds.
5. Press **q** to release the camera and exit.

Calibration uses a perspective transformation from the four zone dots. It then subtracts the transformed position of the center blue dot so that its measured center is exactly zero. The panel reports the center's offset from the inferred rectangle midpoint before that adjustment. An offset over 3 cm rejects calibration; smaller offsets can indicate marking asymmetry, detection error, or lens distortion. This is a consistency check, not an accuracy guarantee. Physical distances must be checked independently.

The algorithm assumes the four zone dots form a rectangle; the equal side measurements alone do not prove right angles. Verify that assumption against the markings, or check the diagonals if needed. Coordinates beyond the four-dot rectangle are extrapolated. This program does not know the complete playing-surface boundary and detects red objects across the frame. Keep unrelated red objects out of view. Lens distortion correction is not integrated.

Occluded dots do not change a saved calibration. The program cannot distinguish an obstruction from a color threshold failure, so reports both possibilities. Once accepted, the transform is locked; landmark motion or occlusion does not alter it. Press r to recalibrate if the camera moves. A camera reconnect or changed frame size also requires recalibration. A moved camera with all landmarks hidden cannot be detected reliably: keep the mount fixed. Saved calibration automatically loads on the next launch if source and resolution match. Pass --recalibrate to start fresh.

Default blue HSV range is H=90–135, S>=80, V>=35 (OpenCV hue scale 0–179). To adjust detection, for example:

```sh
.venv/bin/python rink_tracker.py --blue-low 85 --blue-high 140 --blue-saturation 60
```

`--min-dot-area` sets the minimum blue contour area in pixels (default 5). Increase it if small blue noise is detected. Use `--source 1` for a visually verified alternate camera. `--width`, `--height`, `--fps`, and `--backend` are available as in the original tracker.

Offline verification:

```sh
.venv/bin/python -m unittest test_puck_tracker test_rink_tracker -v
```

Blue landmarks must now pass filled-circle shape checks as well as the blue color threshold: circularity >= 0.65, short/long bounding-box ratio >= 0.65, enclosing-disk coverage >= 0.72, and blue interior coverage >= 85%. These reject blue lines, squares, irregular patches, rings, and heavily obscured dots. Modest perspective ovalness is allowed; strongly foreshortened dots may be reported missing. The panel counts accepted **Blue circles**, rather than arbitrary blue patches.

The semicircular blue goal creases must fail the full-circle shape checks. Offline tests include a filled semicircle, rings, rectangles, and a half-obscured circle. Best-estimate calibration still requires plausible five-dot geometry; the JSON records sample counts or manual guesses for each landmark.

Zone selection uses relative blue-dot area and surrounding dark circular contours (brightness <= 85 in the OpenCV HSV value channel). Both outlined black rings and filled black circles can qualify. The center dot does not require a black surround, since its surround is gray. Verify the proposed identities: perspective, shadows, or a large unrelated blue circle can still confuse these heuristics. The display reports both all blue circles and selected rink dots.


### One-time calibration with three visible zone dots

Press **3** before locking calibration. The program prompts for zone dots in this order: **D-top** (right upper), **D-bottom** (right lower), **O-top** (left upper), **O-bottom** (left lower). Click each visible dot, and press **s** instead of clicking the one hidden dot. Once three dots are clicked, the fourth zone position and rink center are inferred using a parallelogram approximation. Press **Enter** to lock and save. If the fourth dot is last in the order, it is inferred immediately after the third click.

This mode labels the result **LOCKED - APPROXIMATE**. Three zone points determine an affine scale and orientation, but cannot recover full perspective. The inferred center is the rectangle midpoint, rather than a measured center blue dot. Check positions with a ruler. Five-dot calibration is preferable when available. Both modes keep coordinates fixed after acceptance, even when landmarks become hidden. Keep the camera mounted; press **r** to start over. A camera reconnect or resolution change still invalidates calibration.

Use `.venv/bin/python rink_tracker.py --source 0 --recalibrate` to ignore a previous saved calibration. The ordinary launch reuses it.
