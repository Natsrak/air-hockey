# Vibe coded with Chat
import numpy as np
from numpy.typing import NDArray

Vector2 = NDArray[np.float64]


def point(x: float, y: float) -> Vector2:
    """Create a 2D point in table coordinates."""
    return np.array([x, y], dtype=np.float64)


def normalize(v: Vector2) -> Vector2:
    """Return a unit vector in the same direction."""
    magnitude = np.linalg.norm(v)

    if magnitude < 1e-9:
        raise ValueError("Cannot normalize a zero-length vector")

    return v / magnitude


def distance(a: Vector2, b: Vector2) -> float:
    """Euclidean distance between two points."""
    return float(np.linalg.norm(b - a))


def angle_from_vector(v: Vector2) -> float:
    """Angle from +x toward +y, in radians."""
    return float(np.arctan2(v[1], v[0]))
