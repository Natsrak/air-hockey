# Automatic five-dot calibration

Run `puckTracking/.venv/bin/python puckTracking/auto_calibrate.py` from ECE459. Camera only; no serial connection. SPACE freezes and detects five blue circular disks. Inspect all five labels and the magenta inferred playing-surface boundary. ENTER saves the standard table_calibration.json and raw/annotated images. r returns to live view, q cancels without saving.

Defaults use zone-dot spacing 390.144 mm across and 933.450 mm along, with side offset 135.128 mm and end offset 207.645 mm. These imply table dimensions 660.4 by 1348.74 mm and center (330.2,674.37). Measurements assume symmetric dots and refer to inner playing-surface boundaries. Four dots fit the perspective mapping; center is an independent consistency check. No corner click. X down, Y right, origin upper-left. No lens or puck-height corrections.

Detection ranks large filled blue circles, rejects low disk coverage/poor circularity, then tests rectangle layouts and a large central dot. It does not guarantee identification under every lighting condition; verify labels before saving. Layout selection uses approximate centrality, so center residual is a limited consistency check, not an independent accuracy guarantee. If detection fails use click-assisted calibrate.py (its original defaults are older; pass updated spacing explicitly). Synthetic tests do not establish camera accuracy.

Physical dimensions, absolute landmark coordinates, original inch measurements, and coordinate conventions are stored in configs/rink_measurements.json. auto_calibrate.py reads it by default; --measurements selects a different file. Explicit spacing/offset command-line arguments override the corresponding settings. The older click-assisted script is unchanged and does not read this new file.
