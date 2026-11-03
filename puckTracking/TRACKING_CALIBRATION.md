# HSV paddle identification and one-time calibration

Current behavior: keep the clean puck mask narrow, and use the original click-sampled HSV tracker for the paddle. The attempted hard red-only paddle masks fragmented the exposed surface during live tests and are no longer used by the maintained preview. Calibration and camera mode are unchanged. All work remains inside `puckTracking`; no motor commands are sent.

## 1. Select the visible paddle surface

From the ECE459 root:

```sh
python puckTracking/tracking.py
```

Click the exposed colored paddle surface once. The selector samples the local hue and follows a nearby similarly sized color region, using hue tolerance 10, saturation >=45 and brightness >=20. It is independent of the strict puck mask, which remains H=0–4 or 175–179, S>=130 and V>=30. This restores the approach that worked before narrowing. Nearby similarly colored objects can still cause loss/ambiguity; identity must be checked visually.

- **Cyan outline + PADDLE PROXY:** selected paddle surface.
- **Green outline:** object passing the puck baseline, not a guaranteed puck identity.
- Orange outlines denote rejected puck contours, not paddle tracking. They are hidden by default. Pass `--show-rejected` for that diagnostic view.
- `m`: show/hide the selected paddle's sampled-color mask.
- `x`: clear the selection; `q`: quit.

The visible surface centroid remains a proxy, not the true paddle center. Do not use it as calibrated physical paddle position; the mount/surface height and partial occlusion have not been compensated. No motion commands or recordings are made.

## 2. Calibrate table coordinates once

Quit tracking before opening calibration:

```sh
python puckTracking/calibrate.py
```

**Rink orientation: the robot defends LEFT and scores RIGHT.** Physical click order stays right pair, then left pair.

Press SPACE to freeze a clear full-table image. Select these six points in order:

1. Offensive/right upper zone blue dot.
2. Offensive/right lower zone blue dot.
3. Defensive/left upper zone blue dot.
4. Defensive/left lower zone blue dot.
5. Center-rink blue dot.
6. **Upper-left playing-surface origin** in the camera image. For a rounded corner, select the implied intersection of the straight inner side/end boundaries, not the middle of the curved rail.

For the first five points, click near the dot and the program attempts a local blue-center refinement with broad brightness/saturation limits. No black-surround requirement or multi-frame hold is imposed. The panel says whether it used a detected center or a manual fallback. If the refinement is incorrect, press `u` to undo and **SHIFT-click** to force the exact manual point. `r` clears all points; SPACE returns to live capture and clears them. `q` cancels without saving.

Scale comes from the measured zone spacing: **387.35 mm across width, 920.75 mm along length**. The four dots are assumed to form a rectangle. The corner click supplies the origin offset; the center dot is an independent consistency check and does not redefine the origin. Rounded-corner clicking and lens distortion are potential errors: inspect the axes and check known physical distances afterward. The tool reports center consistency but does not enforce an accuracy target.

The preview draws **+X down across width** and **+Y right along length**, each arrow 100 mm long. Hover to inspect coordinates. Press ENTER to export:

- `configs/table_calibration.json`: schema version 2, explicit millimeters and corner-based axes.
- `configs/table_calibration.raw.png`: original calibration frame.
- `configs/table_calibration.preview.png`: accepted annotated view.

Ordinary tracking automatically loads this export when present:

```sh
python puckTracking/tracking.py
```

The puck-candidate label then includes X/Y in **mm** and fixed axes are shown. Blue dots are not redetected. A changed image size stops tracking and requests recalibration. Matching size does not prove unchanged field of view: keep the camera mount, camera mode, crop, zoom, and lens settings fixed. The export is for the table plane only. The mount remains an uncalibrated proxy, even when puck coordinates are calibrated.

The older centered centimeter files are deliberately not silently accepted. Legacy scripts remain available and unchanged.

For offline calibration from an unchanged full-resolution image:

```sh
python puckTracking/calibrate.py --image PATH_TO_IMAGE
```

Outputs must remain inside `puckTracking`. Camera/source/retry settings come from `configs/diagnostics.json`.

## Offline verification

From `puckTracking`:

```sh
python -m unittest test_calibration_paddle test_diagnostics test_nano test_puck_tracker test_rink_tracker test_pico_link -v
```

New checks cover millimeter scale, upper-left origin and axis direction, six-click export, old-format rejection, dark/pale blue local detection, manual fallback, selected mount movement, other orange objects, red-puck separation, ambiguity and loss. Physical mounting, dot selection, and actual paddle tracking still need live observation.

The saved calibration was relabeled after confirming the robot defends left and scores right. Point coordinates and the pixel-to-mm matrix are unchanged; no axis reflection or new calibration is needed for a role-label correction. The export includes `rink_orientation`. Earlier legacy scripts/documentation used the opposite zone labels; use the current entry points described here.
