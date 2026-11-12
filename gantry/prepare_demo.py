"""Stage the text demo with canonical gantry motion, IRQ and homing sources."""
from pathlib import Path
import shutil

SOURCES = ['config.h','trajectory.h','trajectory.cpp','motion.h','motion.cpp',
           'homing.h','homing.cpp','homing_config_generated.h','limit_safety.h','text_demo.h']


def prepare(destination, root=None, gantry_root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    destination = Path(destination)
    gantry_root=Path(gantry_root) if gantry_root is not None else root/'gantry'
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root/'corexy_pico/corexy_pico.ino',destination/'corexy_pico.ino')
    for name in SOURCES:
        shutil.copy2(gantry_root/name,destination/name)
    shutil.copy2(gantry_root/'gantry.ino',destination/'gantry_firmware.h')
