#!/usr/bin/env bash
# Offline setup: retain JetPack's installed NumPy and OpenCV.
set -euo pipefail
if [[ "$(uname -s)" != Linux ]]; then
    echo 'Run setup on the Jetson Linux host.' >&2
    exit 1
fi
PUCK_DEPLOY_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 - "$PUCK_DEPLOY_ROOT" <<'PY'
import pathlib, shutil, site, sys
root = pathlib.Path(sys.argv[1])
target = pathlib.Path(site.getusersitepackages())
target.mkdir(parents=True, exist_ok=True)
source = root/'vendor/serial'
for path in source.rglob('*.py'):
    destination = target/'serial'/path.relative_to(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(path), str(destination))
shutil.copy2(str(root/'vendor/pyserial-LICENSE.txt'), str(target/'pyserial-LICENSE.txt'))
print('Installed offline pySerial in', target)
PY
python3 -c 'import cv2, numpy, serial; print("OpenCV", cv2.__version__, "NumPy", numpy.__version__, "pySerial", serial.__version__)'
for tool in rsync udisksctl; do
    command -v "$tool" >/dev/null || { echo "Missing $tool: install the corresponding system package." >&2; exit 1; }
done
sudo -n install -m 644 "$PUCK_DEPLOY_ROOT/puckIntercept/99-pico-gantry.rules" /etc/udev/rules.d/99-pico-gantry.rules
sudo -n udevadm control --reload-rules
echo 'Installed Pico-specific ModemManager exclusion; it applies on the next Pico USB reconnect.'
for group in dialout video; do
    if ! id -nG "$(id -un)" | tr ' ' '\n' | grep -qx "$group"; then
        sudo -n usermod -aG "$group" "$(id -un)"
        echo "Added $group group: open a new SSH connection before using hardware."
    fi
done
