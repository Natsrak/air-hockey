# Downsampling experiments and earlier trigger

Camera acquisition remains full-field 1280×720 native MJPEG at 120 FPS. Calibration still decodes and calibrates the full 1280×720 image. Tracking requests reduced-resolution JPEG decoding when available. JetPack OpenCV on this Nano ignores that flag, so the tested implementation falls back to full decode followed by area downsampling:

| --downsample | Tracking image |
|---|---|
| 1 | 1280×720 |
| 2 (default) | 640×360 |
| 4 | 320×180 |
| 8 | 160×90 (experimental; puck detail may be insufficient) |

The complete field of view is preserved. Pixel coordinates are mapped back through the full-resolution calibration, including pixel-center offsets. Minimum puck contour area scales with image area, and the morphology kernel scales with resolution. Circularity thresholds are retained. Changes in contour shape or very small pucks can still affect detection accuracy.

The velocity trigger now lies at Y=877.570 mm: 203.2 mm farther from the defensive goal than center Y=674.370 mm. The interception line remains Y=207.645 mm. This provides about 203 ms extra travel time at 1,000 mm/s puck speed. Start each trial on the opponent side of the new trigger, rather than just past the center line. Preview draws the trigger in yellow and the interception workspace line in purple.

Run continuous tracking on the Jetson:

```sh
cd ~/air-hockey-intercept
bash puckIntercept/run_continuous.sh --downsample 2
```

Try --downsample 1 or 4 for comparison, restarting the script between changes. The trigger offset is configurable with --trigger-offset-mm (default 203.2; use 0 for the old center-line position). Current speed is 1,500 mm/s, motor/X acceleration is 11,000 mm/s², and Y acceleration is 7,000 mm/s².

Run a camera-only benchmark with all five dots visible and no other camera process running:

```sh
python3 puckIntercept/benchmark_downsampling.py --config puckIntercept/jetson_camera.json --seconds-per-mode 5
```

It opens no serial connection and sends no motor commands. It compares full/half/quarter processing and optionally checks landmark geometry from an identical packet, and writes benchmark_downsampling.json. Measurements include native capture rate, processed frame rate, median decode/HSV time and median/p95 host observation age. A same-packet landmark comparison checks coordinate preservation; it is not a moving-puck accuracy test. Observation age starts at host packet receipt and excludes sensor exposure and USB transport latency.

Interception JSON now includes downsample, decode_ms, detection_ms, trigger_y_mm, and the existing observation_age_ms, making per-shot latency visible. A smaller image cannot remove exposure/USB latency or controller-query time.

## Measured on this Jetson

Five-second sequential runs, with native capture approximately 120 FPS throughout:

| Tracking image | Processed FPS | Median decode + resize | Median HSV | Median host observation age | p95 age | Same-packet landmark difference |
|---|---:|---:|---:|---:|---:|---:|
| 1280×720 | 24.3 | 19.5 ms | 20.5 ms | 45.5 ms | 50.0 ms | reference |
| 640×360 | 33.9 | 24.5 ms | 4.8 ms | 33.7 ms | 37.1 ms | 0.44 mm |
| 320×180 | 37.3 | 24.9 ms | 1.8 ms | 31.1 ms | 34.7 ms | 1.28 mm |

Half resolution is the default compromise: approximately 26% lower median host observation age than full resolution. Quarter resolution only saves about 2.6 ms more, with less shape detail and a larger landmark discrepancy. These short runs are exploratory; they do not validate moving-puck accuracy or sensor exposure latency. Raw JSON is saved in the local Jetson mirror under fetched/puckIntercept/benchmark_downsampling.json. The first fresh-calibration benchmark attempt timed out; the final timing benchmark does not require successful five-frame calibration. The actual runner still requires its normal full-resolution stable calibration before powered interception.

Camera-only validation before the second trigger shift succeeded: stable full-resolution automatic calibration, then 640×360 tracking with trigger Y=775.970 mm reached READY. No serial port was opened during that check. The subsequent Y=877.570 mm trigger and 7,000 mm/s² acceleration are deployed for the next run; the new trigger has local regression coverage but has not yet been exercised in a powered trial.
