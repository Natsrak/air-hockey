# Stage 1 · Vision

Copy this folder to the Jetson. It requires Python 3, NumPy, OpenCV with V4L2 support, and access to the configured camera. Run from inside the copied folder.

On the Jetson (Linux):

```sh
python3 vision.py
```

`settings.json` holds the camera mode, downsampling, rink measurements, landmark acceptance thresholds, calibration convergence, and puck HSV thresholds. Calibration uses full-resolution frames. Tracking uses the latest MJPEG packet and reports a puck position when exactly one accepted contour projects inside the eligible region.

Opponent paddle tracking is off by default, so the camera loop skips the green detector. Pass `--opponent-tracking` to the camera-only check or live launcher to enable terminal diagnostics. The optional `opponent_paddle` section sets the green HSV range, contour filters, and sample interval. It can also opt in with `"enabled": true`. Pass `--no-opponent-tracking` to override that setting. When enabled, the reporter prints `OPPONENT PADDLE · x=… mm · y=… mm` for a single eligible detection, along with changes in detection status.

On the Jetson, `run_continuous.sh` and the touchscreen K2 wrapper default to `YUYV` (YUY2). The standalone vision check uses its JSON camera settings. Use `--camera-format MJPG` or `--camera-format YUYV` to select a format explicitly. The camera must negotiate the requested resolution and frame rate. Trajectory recording saves up to 60 frames per second from the full-rate stream. See the [K2 comparison](../../../docs/work_summaries/Dec6_yuy2-k2-results.md) for the measured latency and counter definitions.

If a hand partly covers the paddle, one green fragment near the last measured paddle footprint can support a short hold of the last center. The terminal labels it `estimated (partial view)`. Estimates expire after `occlusion_hold_s` (1.5 seconds by default) and never extend that timer. A fully hidden paddle receives no estimate.

Use the `test` section for tracking duration, 1D filtering, and the optional JSONL output path. Relative JSON log paths resolve beside the settings file. `--seconds`, `--log`, `--one-dimensional`, and `--two-dimensional` override those settings for a run. The default 1D cutoff is 100 mm beyond the measured defensive dot line. For legacy parity, set the margin so the cutoff equals the model's `defense_y` value in millimeters plus 100 mm.

Check the negotiated mode and calibration center error, then compare several known stationary positions and a moving pass. The optional JSONL gives one sample per processed packet with receive timestamp, age at the end of processing, decode duration and strategy, contour count, and eligible count. Compare positions against baseline camera measurements before velocity filtering or coasting. The terminal samples tracking once per second. Choose a fresh path each run.

## Failure behavior

| Section | Failure and current behavior | Recovery decision |
| --- | --- | --- |
| Startup and settings | Missing/unreadable JSON, parse errors, invalid field values, inconsistent rink dimensions, or an unusable log path produce a stage-specific exit. Missing OpenCV or NumPy produces an import error. | Correct startup inputs and rerun. |
| Camera | An unavailable or busy device, mode mismatch, or rejected native packet setting fails startup. A failed read, malformed JPEG, a packet wait longer than the configured timeout (two seconds by default), wrong decoded dimensions, or a stale packet ends the check. The camera worker propagates errors to the caller. | Discuss bounded retry for a transient read or stall. Reopening the device or changing image geometry requires a new full-resolution calibration. |
| Calibration | Missing or unstable landmarks, invalid geometry, and singular fits reset the stability count. The final report includes rejection count and last reason. Failure to converge before the deadline ends the check. OpenCV processing errors propagate. | Correct visibility, camera alignment, or measurements before retrying. Avoid accepting a previously computed transform after a capture change. |
| Tracking | No eligible contour or multiple eligible contours yield an empty observation. Decode errors, projection exceptions, OpenCV errors, or frame age above the configured limit (120 ms by default) end the check. | Discuss whether to reject individual invalid projections with a counter. Stale vision requires a motion pause in the integrated runner. |
| Diagnostics and shutdown | Output or log I/O errors end the check. Ctrl+C exits with status 130. The capture worker is joined for up to two seconds. A native read still blocked at that point can only be cleaned up at process exit with this backend. | Decide whether logging failure can degrade to terminal diagnostics. A native library abort cannot be handled by Python exceptions. |

This diagnostic exits on capture faults. Use the complete pipeline to exercise automatic camera recovery.
