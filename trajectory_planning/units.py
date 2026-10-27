# Vibe coded from chat
METERS_TO_MM = 1000.0
SECONDS_TO_MS = 1000.0


def m_to_mm(value: float) -> float:
    return value * METERS_TO_MM


def mm_to_m(value: float) -> float:
    return value / METERS_TO_MM


def s_to_ms(value: float) -> float:
    return value * SECONDS_TO_MS


def ms_to_s(value: float) -> float:
    return value / SECONDS_TO_MS


def mps_to_mm_per_ms(value: float) -> float:
    # 1 m/s is numerically equal to 1 mm/ms.
    return value


def mps2_to_mm_per_ms2(value: float) -> float:
    return value * 0.001
