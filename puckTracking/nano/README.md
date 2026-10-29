# Nano deployment: calibrate once, then track

**Current workflow: start manually.** For optional USB position output to a Raspberry Pi Pico, see [../pico/README.md](../pico/README.md). Copy the `pico_link.py` sender with this folder; upload the separate Pico receiver sketch first. The boot-service section below is deferred and need not be followed.

This folder is the deployment package. Copy only `nano/` to the Jetson. The older HSV, blue-dot experiments, virtual environment and logs are not required. They remain in the parent folder for reference.

The intended target is a USB camera on Ubuntu 18.04. The scripts use Python 3.6-compatible syntax and support both OpenCV 3 and 4/5 contour-return conventions. Actual camera modes, FPS, accuracy and boot startup must be tested on your Nano.

## Files

- `calibrate_rink.py`: manual five-point calibration and axis preview; no blue-dot detection.
- `capture_frame.py`: save a full-resolution camera frame for offline calibration.
- `geometry.py`: build, validate and apply the exported transform; draw coordinate axes.
- `vision.py`: camera startup retries, reconnection and existing red-puck HSV detector.
- `track_puck.py`: load the export once, track the puck, publish pixel and centimeter coordinates. Headless by default, optional preview.
- `runtime.json`: camera source/mode, calibration path and output rate.
- `airhockey.service`: boot startup template.

`calibration.json` and `calibration.preview.png` are created when you complete calibration. They are not supplied with guessed coordinates. The older parent `rink_calibration.json` is an approximate three-dot calibration in a different format; do not rename or reuse it as the new export.

## 1. Install and identify the USB camera on Ubuntu 18.04

Assume the deployment path is `/home/YOUR_USER/airHockey/nano`. Adjust all paths if you choose another folder. From a terminal on the Nano:

```sh
sudo apt update
sudo apt install python3-opencv python3-numpy v4l-utils
python3 -c 'import cv2, numpy; print(cv2.__version__, numpy.__version__)'
v4l2-ctl --list-devices
ls -l /dev/v4l/by-id/
```

Use the Nano's system Python (`/usr/bin/python3`). Do not copy the Mac `.venv` or install a current desktop OpenCV wheel over the Jetson environment. If these libraries already work in the JetPack installation, keep that installation.

Use the camera's stable `/dev/v4l/by-id/...` capture-device path if available. Some cameras expose several device nodes; choose one that delivers images. Otherwise begin with `/dev/video0`. Confirm supported modes, for example:

```sh
v4l2-ctl --device /dev/video0 --list-formats-ext
```

Set `camera.source` in `runtime.json` to the verified path and `camera.backend` to `v4l2`. Set FPS only to a supported, tested value. Width and height default to the calibration's image size. This does not automatically choose MJPEG versus raw USB formats; if a desired high-FPS mode fails, first verify a default/low-FPS mode. Close all other camera processes before testing.

If access is denied, check `ls -l /dev/video0` and `groups`. If your user is not in `video`, run `sudo usermod -aG video YOUR_USER`, then log out and back in. The boot service explicitly includes the video group.

## 2. Calibrate once

Keep the camera fixed and the robot goal at image RIGHT. Use all five measured landmark centers for the final calibration:

1. D-top: defensive/right upper zone dot.
2. D-bottom: defensive/right lower zone dot.
3. O-top: offensive/left upper zone dot.
4. O-bottom: offensive/left lower zone dot.
5. Center: actual center-rink blue dot.

Default dimensions are your measurements: 38.735 cm across the two zone dots and 92.075 cm between zones. The four zone dots are assumed to form a rectangle. The four zone points determine a perspective transform; the actual center dot shifts its origin to `(0, 0)`. +X points toward the bottom of the camera image; +Y points toward the left, away from the robot goal. The axis preview shows arrows of 10 cm each. The reported center consistency offset measures how far the selected center lies from the rectangle midpoint before the origin adjustment.

### Option A: calibrate on the Nano with a monitor

```sh
cd ~/airHockey/nano
python3 calibrate_rink.py --source /dev/video0 --backend v4l2 --output calibration.json
```

Use any tested `--width`, `--height`, `--fps` settings consistently. Press SPACE to freeze a clear image, then click the five centers in order. `u` undoes a click, `r` clears them, and SPACE returns to live capture. Hover the cursor over known positions to preview pixel and centimeter coordinates. Enter saves the JSON and an annotated preview, then exits. `q` cancels.

### Option B: capture on the Nano, click on the Mac

This ensures that calibration uses the Nano's actual image geometry, without requiring a Nano desktop:

```sh
cd ~/airHockey/nano
python3 capture_frame.py --source /dev/video0 --backend v4l2 --output rink_frame.png
```

Copy that unchanged PNG to the Mac using USB storage or `scp`. In the Mac project folder:

```sh
.venv/bin/python nano/calibrate_rink.py --image rink_frame.png --output nano/calibration.json
```

Click the five landmarks and press Enter. Copy `calibration.json` back to the Nano deployment folder. Do not resize, rotate, crop or undistort the snapshot. Take the snapshot with the same camera mode you will use for tracking.

Calibration from a Mac live camera is also supported, but matching resolution alone does not establish that two drivers provide the same field of view. Verify the overlay and known physical positions on the Nano. Recalibrate after any mount, focus/zoom, crop, lens correction or image geometry change. Lens distortion and puck height remain sources of measurement error; this tool does not undistort images.

## 3. Start tracking manually

After copying the export, edit `runtime.json` and run on the Nano:

```sh
cd ~/airHockey/nano
python3 track_puck.py --config runtime.json --preview
```

The preview shows fixed coordinate axes and a green puck outline with pixel and cm coordinates. No blue landmarks are detected during tracking. Press q to stop. Check known puck positions at the center and near the edges with a ruler. Coordinates outside the zone-dot rectangle are extrapolated; unrelated red objects elsewhere in the frame can still be detected. Keep those objects out of view.

For a headless 30-second test:

```sh
python3 track_puck.py --config runtime.json --seconds 30
```

`latest_puck.json` is atomically replaced at up to `output_hz` (default 10). Terminal JSON is limited to once a second. Missing detections have `detected: false` and null coordinates. Shutdown writes `status: stopped`. Consumers must require `status: tracking`, `detected: true`, and a recent `timestamp_utc`; a killed or blocked process may leave a stale record. No motor control is included.

The camera source can differ from the Mac; the image dimensions must match the export. A dimension mismatch stops tracking rather than silently changing calibration. Camera retries/reconnects preserve the transform. Camera APIs can block inside native calls; retries are not a guarantee against driver hangs.

## 4. Optional future boot startup (not needed now)

Edit `airhockey.service` on the Nano: replace every `NANO_USER` with your Ubuntu username, and adjust the paths if necessary. The service runs without a desktop or login, restarts after a failure, and uses `/run/airhockey/latest_puck.json` for the live output. `/run` is temporary memory-backed storage, so tracking does not repeatedly rewrite the SD card. It is recreated at service start.

After the manual test passes:

```sh
sudo cp airhockey.service /etc/systemd/system/airhockey.service
sudo systemctl daemon-reload
sudo systemctl enable --now airhockey.service
systemctl status airhockey.service
journalctl -u airhockey.service -n 30 --no-pager
cat /run/airhockey/latest_puck.json
```

If the USB camera is not ready yet at boot, the program's startup attempts and service restart delay allow further attempts. The service does not require networking. Reboot once to verify it starts unattended:

```sh
sudo reboot
```

After reconnecting, check `systemctl status airhockey.service` and `journalctl -u airhockey.service -b --no-pager`.

Stop the service before manually opening the camera or recalibrating:

```sh
sudo systemctl stop airhockey.service
```

After replacing the calibration/config:

```sh
sudo systemctl restart airhockey.service
```

Disable boot startup when needed:

```sh
sudo systemctl disable --now airhockey.service
```

The service template follows the [systemd service documentation](https://www.freedesktop.org/software/systemd/man/247/systemd.service.html). It is prepared here, not installed or tested on your Nano. A normal stop is not automatically restarted; process failures are retried after five seconds. Termination requests release the camera when native reads return; systemd forcibly stops an unresponsive process after ten seconds.
