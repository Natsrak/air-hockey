# Camera characterization — November 8, 2026

Camera identified by macOS USB inventory as **Arducam Global Shutter 2.3MP**, vendor 0x04b4, product 0x0610. Capture environment: OpenCV 5.0.0, macOS AVFoundation. Manufacturer mode list supplied by user includes MJPG 1080p120 and YUYV 1080p60. Actual USB transport format and negotiated bus speed remain unverified.

## Controlled sequence (12:33–12:36 Eastern)

The initial VGA request failed with ten startup read failures over a ten-second startup window. Camera remained visible in USB inventory. User then unplugged, waited, and reconnected to the same port.

| Run folder (UTC) | Requested mode | Duration | Result |
| --- | --- | --- | --- |
| 20261108T173441_934408Z | 640×480, 100 FPS | 5 s | 99.959 FPS; no failed reads |
| 20261108T173456_415195Z | 640×480, 100 FPS | 5 s | 100.009 FPS; no failed reads |
| 20261108T173513_901007Z | 640×480, 100 FPS | 5 s | 100.011 FPS; no failed reads |
| 20261108T173525_823054Z | 640×480, 100 FPS | 5 s | 99.975 FPS; no failed reads |
| 20261108T173536_191502Z | 640×480, 100 FPS | 20 s | 99.999 FPS; no failed reads; one gap >1.5×median |
| 20261108T173605_772010Z | 640×480, 100 FPS | 5 s | 99.959 FPS; no failed reads |
| 20261108T173618_998236Z | 1920×1080, 60 FPS | startup failed | No valid frames; ten startup read failures |
| 20261108T173640_474570Z | 640×480, 100 FPS | startup failed | No valid frames; ten startup read failures |

Each run used one open attempt, ten-second startup allowance, two-second settling, no preview, and a fresh Python process. Capture release completed each time. Inter-run spacing was not controlled; this does not establish immediate reopening reliability. Run reports and per-read timing are under `runs/` (gitignored).

This sequence supports a mode-change-triggered stuck state: VGA worked repeatedly until the 1080p60 request, after which VGA also failed. It does not prove the underlying cause or exclude intermittent VGA-only failures reported earlier by the user. Do not treat the selected FPS property as delivered FPS.

## Next investigation

After USB reset, retain VGA100 as the measured baseline. Inspect native AVFoundation device formats and frame-rate ranges, USB link speed, and format selection before further high-resolution requests. The current OpenCV helper sets width, height, then FPS on an already-open capture; it does not explicitly select MJPG versus YUYV. A native capture comparison can help separate OpenCV behavior from device/driver behavior. Do not reset system camera permissions or terminate camera services as a routine workaround.

## Coverage and native formats (12:39–12:42 Eastern)

A user request for 680×480 at 100 FPS negotiated to 640×480. The live preview ran and the unmodified image is saved at `runs/20261108T173900_798826Z/frame.png`. With preview enabled, delivery was 46.55 FPS (602 frames); previous no-preview VGA100 tests reached 100 FPS. Do not equate the preview rate with the camera's no-preview baseline. The right table end is outside this VGA image. Automatic coverage failed with `All landmarks must be inside the image`; no valid footprint was produced.

Added `list_camera_formats.swift` to enumerate native formats without starting capture. Native macOS enumeration confirms this device offers:

- 640×480: yuvs and 420v, up to 100 FPS.
- 1280×720: yuvs and 420v, up to 120 FPS.
- 1920×1080: yuvs up to 60 FPS, 420v up to 120 FPS.
- 1920×1200: yuvs up to 60 FPS, 420v up to 100 FPS.

These are AVFoundation media subtypes; do not equate them directly to the camera's USB wire format. Angular FOV metadata API is unavailable on macOS in the installed SDK; establish coverage by image comparison and known physical landmarks.

Added experimental `native_camera_test.swift` to select a native format and record presentation timestamps. Initial attempts applying the format before session start were overridden to 1080p15 at startup. Applying format 7 (1920×1200, 420v) and 100 FPS after session start retained that active format and 0.01-second frame duration, but delivered zero frames over the subsequent ten-second measurement. No full-FOV high-FPS mode has yet been validated. Native reports/frames are in `runs/native_1920x1200_100_01`, `_02`, `_03`; the first two contain 1080p15 fallback images, the third contains no image.

Next: USB reset, then native 1920×1200 at a lower supported FPS to establish the maximum-format coverage first, followed by increasing rates. Do not rely on active format metadata without verifying actual delivered images and timing.

## Proportional-resolution test (12:44–12:47 Eastern)

User identified the earlier 1080p framing as suitable and requested proportionally smaller dimensions. 1280×720 is a listed 16:9 mode, but equal aspect ratio alone does not establish equal optical coverage.

After a user USB reset, OpenCV 1280×720 at 120 FPS returned ten startup failures and no image (`20261108T174415_190627Z`). A subsequent native attempt with explicit output dimensions terminated with exit 137 before writing a report; cause undetermined. A later OpenCV 720p30 attempt also returned no startup frames (`20261108T174514_038926Z`).

After another USB reset, a native session started directly with the 720p preset and selected yuvs at the advertised approximately 30 FPS frame duration. Active format was correctly reported as 1280×720, but zero frames arrived during the five-second measurement (`native_1280x720_30_02`). Changing to 420v output and format also returned zero frames (`native_1280x720_30_420v_01`); this last test was not preceded by another USB reset.

The IOUSB registry lists `USBSpeed=4`, `Device Speed=3`, and `bcdUSB=784` (0x0310); these indicate a USB 3 link rather than clear evidence of a USB 2 fallback. This does not establish sustained throughput or cable integrity.

No delivered 720p image exists from these tests, and no conclusion about its actual FOV is possible. Resizing a delivered 1080p image preserves its captured coverage but does not increase sensor capture FPS. Native Swift tools remain experimental; no validated high-resolution capture fix has been established.

## Confirmed model and platform support

User confirmed **Arducam B0610** and supplied its specification screenshot. It lists a 1920×1200 sensor active area, nominal lens FOV 110° diagonal / 98° horizontal / 75° vertical, USB 3.2 Gen 1, and **Windows, Linux** under supported operating systems. macOS is not listed. These lens figures are manufacturer specifications, not per-mode FOV measurements.

The supplied USB3 mode list is MJPG 1920×1200@100, 1920×1080@120, 1280×720@120, 640×480@100; YUYV 1920×1200@60, 1920×1080@60, 1280×720@120, 640×480@100. A listed mode is not proof of delivery on macOS.

Arducam's USB3 UVC quick-start documentation provides Windows and Linux paths, consistent with that platform list:
https://docs.arducam.com/UVC-Camera/USB3-UVC-Camera-Kit/Quick-Start-Guide/
https://docs.arducam.com/UVC-Camera/USB3-UVC-Camera-Kit/Quick-Start-Guide-for-Linux/
https://docs.arducam.com/UVC-Camera/Appilcation-Note/OpenCV-Python-GStreamer-on-linux/

Platform compatibility is now a stronger hypothesis, not a proven root cause. The next discriminating test is capture on a supported Linux or Windows host with explicit MJPG/YUYV selection. Begin by enumerating formats, use an advertised mode, measure actual frame timing, and inspect a saved frame for coverage. The project includes Jetson Nano code, but access to a connected Linux host has not been established. Avoid more unsupported macOS resolution/FPS cycling until there is a specific new hypothesis.

For table coverage, 1280×720 remains a useful candidate if its image matches 1080p framing. For maximum sensor coverage, 1920×1200 is the full active-array candidate. Same aspect ratio alone does not prove equal FOV; lower camera modes can crop, bin, or scale. Resizing after capture preserves captured geometry but does not improve capture FPS.

## Jetson capture results — SSH access established

Jetson: `jetson-desktop`, aarch64, Ubuntu 18.04.6; system OpenCV 4.1.1 and NumPy 1.13.3. Camera is `/dev/video0`, VID/PID 04b4:0610, attached to `uvcvideo` at **5000M** per `lsusb -t`. USB networking is accessible at 192.168.55.1 using the authorized task SSH key. The key's public half was installed by the user; the private key remains in the Mac's temporary directory.

`linux_camera_probe.py` was transferred to `/tmp/physicsStudy_20261108/` and requests FOURCC before resolution/FPS. Captures have no GUI or tracking workload. Results:

| Mode | Duration | Frames | Actual FPS | Failed reads |
| --- | --- | --- | --- | --- |
| 1280×720 MJPG120 | 8 s | 365 | 45.533 | 0 |
| 1280×720 YUYV120 | 8 s | 961 | 120.008 | 0 |
| 1920×1080 YUYV60 | 8 s | 481 | 60.035 | 0 |
| 1280×720 YUYV120 after 1080p | 20 s | 2401 | 120.007 | 0 |

The longer 720p run had median/p95/max intervals of 8.330 / 8.783 / 22.956 ms. Thus average camera delivery is validated at 120 FPS, but individual intervals still vary. Tracker throughput and sensor exposure timing remain unverified. MJPEG decoding overhead is a plausible bottleneck for the slower decoded-MJPEG path; that cause was not profiled directly.

Local retrieved reports/images: `runs/jetson_720p120_01`, `runs/jetson_720p120_yuyv_01`, `runs/jetson_1080p60_yuyv_01`. The longer run remains on the Jetson under `/tmp/physicsStudy_20261108/720p120_yuyv_02`.

720p YUYV and 1080p YUYV images were compared after resizing the latter to 1280×720. ORB matching and RANSAC produced 1,250 inlier matches, with an estimated affine transform approximately [[0.999964, -0.000061, 0.0609], [0.000061, 0.999964, -0.0639]]. This strongly supports matching framing between these two tested modes. It does not prove full active-sensor FOV or guarantee every table corner is visible. Clear the laptop/cables and verify all four inner playing-surface corners before accepting calibration. Automatic five-dot detection failed on the obstructed frames.

Preferred next baseline: **Linux V4L2, 1280×720, YUYV, 120 FPS**. Calibration and study recording still need live validation with an unobstructed scene and isolated puck. A subsequent request to transfer the study package was declined at the permission prompt; that package was not transferred.

## Capture-first workflow (current study approach)

Real-time detection is no longer a recording requirement. `record_study.py` now disables V4L2 RGB conversion and writes native MJPEG packets with a byte-offset/timestamp index. This avoids both JPEG decoding and HSV detection during capture. `process_study.py` decodes and detects at full image resolution later on the Mac, preserving the capture timestamps.

Live verification: `runs/jetson/20230302T133320_564062Z` contains 360 saved 1280×720 frames at **120.016 FPS**, zero failed reads, 8.370 ms p95 and 8.541 ms maximum arrival interval over three seconds. Offline extraction detected the puck in all 360 frames. Analysis correctly found no bounce/free-slide trials in this stationary smoke test. Native MJPEG recording succeeds at high FPS even though the earlier *decoded* MJPEG probe was slower. No resizing/downsampling was deployed.

Automatic calibration on the Jetson succeeded after the study workflow raised minimum blue saturation to 80 to separate a dot from pale blue glare. Independent center consistency error was 0.379 mm. The original shared detector default remains unchanged. Some extrapolated table corners remain outside the view; full-table coverage and independent physical distance validation are still required. The Jetson's system calendar is incorrectly set to 2023; folder dates reflect that, while relative frame timing uses a monotonic timer.

Maintained sources are deployed from the Mac to `/home/jetson/air-hockey-study`. Data is fetched to the single ignored `physicsStudy/runs/jetson/` tree. The maintained manifest is in `sync_jetson.py`; do not edit a separate Jetson source copy. See STUDIES.md for the capture → fetch → offline extraction → analysis workflow.
