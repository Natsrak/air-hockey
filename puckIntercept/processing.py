"""Preserve table coordinates and physical detector thresholds under reduced JPEG decode."""
import numpy as np


def tracking_matrix(matrix, divisor):
    if divisor not in (1, 2, 4, 8):
        raise ValueError('Divisor must be 1, 2, 4 or 8')
    # Reduced-image pixel centers map back to the source pixel centers.
    offset = (divisor-1)/2
    return np.asarray(matrix) @ np.array([[divisor, 0, offset], [0, divisor, offset], [0, 0, 1]])


def detector_settings(settings, divisor):
    result = dict(settings)
    result['min_area_px2'] = settings['min_area_px2']/(divisor*divisor)
    size = max(1, int(round(settings['kernel_size']/divisor)))
    result['kernel_size'] = size if size % 2 else size+1
    return result


def trigger_y(center_y, offset_mm, table_length):
    y = center_y+offset_mm
    if not np.isfinite(y) or not center_y <= y < table_length:
        raise ValueError('Trigger must be at center or toward opponent, inside table')
    return y
