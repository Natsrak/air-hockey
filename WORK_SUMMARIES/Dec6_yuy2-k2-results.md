# Jetson K2 camera format comparison

With YUY2, mean puck detection latency fell from **32.74 ms to 12.84 ms** (61%) and P95 fell from **38.73 ms to 17.41 ms** (55%). The tracker processed about three times as many frames. Only one YUY2 detection exceeded 20 ms, at 21.80 ms.

| Camera format | Mean | P95 | Max | Frames processed | Superseded | No puck fix | Detections over 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MJPEG (`MJPG`) | 32.74 ms | 38.73 ms | 42.17 ms | 849 | 2,015 | 0 | 849 |
| YUY2 (`YUYV`) | 12.84 ms | 17.41 ms | 21.80 ms | 2,575 | 257 | 19 (0.74%) | 1 |

## Test setup

The Arducam B0610 negotiated 1280×720 at 120 fps in both formats on the Jetson over a 5 Gbit/s USB link. The camera-only K2 test used a stationary puck, 2× downsampling, and five seconds of warm-up. The run order was MJPEG, YUY2, YUY2, MJPEG, with 12 measured seconds per run. The table pools the samples from both runs for each format.

K2 times each successful detection from frame receipt in software through the puck position result. That includes JPEG decoding or YUY2-to-BGR conversion, resizing, and detection. Camera exposure, transfer before software receipt, and gantry motion are outside this measurement. The moving-puck test was outside this comparison.

## Frame counters

- **Superseded** counts frames the camera delivered that the tracker passed over in favor of a newer frame. This is expected when the tracker takes longer to finish processing than the camera takes to deliver another frame.
- **No puck fix** counts processed frames where the detector found no unique eligible puck position. Those frames count toward processing totals. Latency percentiles use successful detections.

The raw comparison logs are on the Jetson in `/tmp/ece459-k2-format.8NyWaQ/runs/`.

## Check after deployment

A separate 12-second stationary-puck run using the installed K2 wrapper, with no format override, negotiated YUY2 at 720p and 120 fps. It reported 12.56 ms mean, 16.78 ms P95, 120 superseded frames, and 2 frames without a puck fix. One detection reached 20.16 ms, just over K2's 20 ms target.
