# Part 1A — Mac camera baseline and HSV diagnostics

This is the maintained **uncalibrated** entry point for the staged vision work. It uses the existing camera retry/reconnect code and the shared red detector and morphology. It does not import serial or motor control, select a confirmed puck, calibrate, identify a marker, or change camera mode by default.

From the ECE459 repository root, with your Python environment activated:

```sh
python -m pip install -r puckTracking/requirements.txt
python puckTracking/diagnostics.py
```

If that is not the table camera, quit before trying:

```sh
python puckTracking/diagnostics.py --source 1
```

Do not run another camera program at the same time. If macOS denies camera access, allow the application launching Python under System Settings → Privacy & Security → Camera, then rerun.

## What the three windows mean

- **HSV live:** the entire image, scaled only for display. Every red contour remaining after morphology has a numbered outline and center. Green means it passes the existing minimum-area/circularity checks; orange means rejected.
- **HSV red mask:** white regions pass the configured red color test after noise removal. Black means excluded.
- **HSV measurements:** each numbered contour's center in pixels, area in square pixels, enclosing-circle radius in pixels, circularity, and rejection reasons. `n` and `p` move between pages if there are more than 12 contours. Candidate IDs are assigned by area each frame; they are not persistent object tracks.

A green contour is only a **baseline candidate**, not a confirmed puck. A round red paddle can also pass. If several contours pass, the preview explicitly says **AMBIGUOUS** and does not choose one. Size-based paddle rejection is the next part, 1B. Contours filtered away by morphology do not appear; every remaining contour is measured.

The statistics include actual frame dimensions, observed frame-receipt FPS over approximately two seconds, read time, HSV/contour processing time, failed runtime reads, failed startup/warmup reads, open attempts, and reconnects. The first FPS value is zero until a second frame arrives.

**Timing limits:** observed FPS is loop-limited and includes the effect of display, logging, and optional recording; it is not a verified sensor exposure rate. Read time can include waiting for a frame and retries. Processing time includes HSV conversion, masks, morphology, and contour measurements; it excludes preview rendering and saving. No sensor/USB buffer age or physical latency is inferred. No asynchronous/latest-frame capture is introduced until part 1D.

## Settings and controls

Default settings: `configs/diagnostics.json`, resolved relative to the script regardless of your terminal directory. Edit the JSON between runs; interactive HSV adjustment is part 1B.

- `camera.width`, `height`, and `fps` are `null`: no mode-setting calls are made. Set them only when intentionally testing a camera mode. `backend: auto` chooses AVFoundation on Mac. `source` defaults to `0`.
- `hsv.ranges` contains the two red hue bands, with OpenCV H=0–179 and S/V=0–255. Baseline minimum area is 300 px² and minimum circularity is 0.65. The elliptical morphology kernel is 5×5. These use the shared detector defaults; the maintained red hue bands are now 0–4 and 175–179 to reduce orange-print detections.
- `preview` limits display dimensions without cropping/changing the captured frame; it also sets measurement rows per page.
- `recording.max_seconds` defaults to 10 seconds per clip. Recording FPS is a playback rate estimated from recent delivery, falling back to 15 when no estimate exists.
- `output_directory` must resolve inside `puckTracking`; default `logs/diagnostics`. Each run creates a unique UTC session folder with the effective settings and per-frame measurements. Generated sessions are ignored by Git.

Keyboard controls:

| Key | Action |
|---|---|
| `s` | Save original full-resolution PNG, annotated PNG, mask PNG, and measurement JSON for the current frame |
| `r` | Start a raw MJPG AVI recording; press again to stop, or let it stop automatically after 10 seconds |
| `n` / `p` | Next/previous candidate measurement page |
| `q` / Escape | Stop and release the camera and recording files |

Every recording has a frame-by-frame JSONL timeline and a metadata JSON file. **Use the timeline for actual frame intervals.** AVI playback is fixed-rate; it cannot represent irregular capture timing accurately. The raw recording has no annotations so it can be reused for future detector comparisons. Do not resize saved raw frames before future calibration. A camera resolution change stops the current recording rather than writing incompatible frames. A recording failure is reported without stopping the preview; snapshots remain available.

A bounded metrics-only run is available when no display is needed:

```sh
python puckTracking/diagnostics.py --headless --seconds 15
```

All frames in these sessions are uncalibrated; distances remain pixels. Metrics and recordings may slow the loop and should be compared explicitly in later benchmarks. This part does not export motor coordinates.

## First live observation session

Before a live session, confirm the intended table camera is attached. We will run only this diagnostic preview:

1. Show the empty table. Confirm **both ends and both sides** remain visible and note dimensions/FPS.
2. Place only the puck in the center and near each end. Save snapshots with `s`.
3. Show only the red paddle at a few gantry positions. Save snapshots.
4. Show puck and paddle together, separated and then close together. Record a short clip with `r`.
5. Observe the mask under normal lighting and any darker/brighter areas. Save representative failure cases.
6. Quit with `q`, then relaunch twice to check repeated camera startup.

Please identify which displayed contour is the puck/paddle and whether either boundary is missing. We will use the session artifacts to choose size ranges in part 1B. The application itself does not move the gantry.

## Offline checks

From `puckTracking`:

```sh
python -m unittest test_diagnostics test_nano test_puck_tracker test_rink_tracker test_pico_link -v
```

Part 1A tests cover two red hue bands, all-contour metrics/rejection reasons, multiple qualifying objects, unchanged default camera mode, failed-read/reconnect counters, candidate pagination, snapshot contents, real video encode/decode with timelines, duration/size limits, and preview-control cleanup using a fake camera. Existing tests check that legacy trackers still work. These do not prove physical camera reliability or puck/paddle discrimination.

## Checkpoint

Part 1A is complete when startup is repeatable at the existing full-table mode and the preview/artifacts provide useful puck-versus-paddle measurements. Review the live results before starting part 1B. No planning or firmware files need to change for this checkpoint.
