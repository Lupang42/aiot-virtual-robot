"""Projection, eight-way angular hysteresis, and bounded grid motion."""

from __future__ import annotations

from math import atan2, degrees, hypot, isfinite, sqrt

from .gesture_recognition import GestureFrame


SECTORS = ("RIGHT", "DOWN_RIGHT", "DOWN", "DOWN_LEFT", "LEFT", "UP_LEFT", "UP", "UP_RIGHT")
DIAGONAL = 1 / sqrt(2)
UNITS = ((1, 0), (DIAGONAL, DIAGONAL), (0, 1), (-DIAGONAL, DIAGONAL),
         (-1, 0), (-DIAGONAL, -DIAGONAL), (0, -1), (DIAGONAL, -DIAGONAL))
Point = tuple[float, float]


def projected_angle(
    frame: GestureFrame, width: int, height: int, min_palm_ratio: float, min_plane_fraction: float,
) -> float | None:
    if len(frame.landmarks) != 21 or width <= 0 or height <= 0:
        return None
    wrist, mcp, palm, tip, pinky = (frame.landmarks[i] for i in (0, 5, 9, 8, 17))
    if not all(isfinite(v) for point in (wrist, mcp, palm, tip, pinky) for v in (point.x, point.y, point.z)):
        return None
    if not all(0 <= point.x <= 1 and 0 <= point.y <= 1 for point in (mcp, tip)):
        return None
    dx, dy, dz = (tip.x - mcp.x) * width, (tip.y - mcp.y) * height, (tip.z - mcp.z) * width
    flat = hypot(dx, dy)
    scale = max(hypot((palm.x - wrist.x) * width, (palm.y - wrist.y) * height),
                hypot((pinky.x - mcp.x) * width, (pinky.y - mcp.y) * height))
    if scale <= 1e-8 or flat <= 1e-8 or flat < scale * min_palm_ratio:
        return None
    if flat / hypot(flat, dz) < min_plane_fraction:
        return None
    return degrees(atan2(dy, dx))


class DirectionSectors:
    def __init__(self, hysteresis_deg: float = 7.0) -> None:
        if not 0 <= hysteresis_deg < 22.5:
            raise ValueError("Direction hysteresis must be in [0, 22.5) degrees.")
        self.hysteresis_deg = hysteresis_deg
        self.current: int | None = None

    def update(self, angle: float | None) -> int | None:
        if angle is None or not isfinite(angle):
            self.current = None
        elif self.current is None or abs((angle - self.current * 45 + 180) % 360 - 180) > 22.5 + self.hysteresis_deg:
            self.current = int((angle + 22.5) % 360 // 45)
        return self.current


def advance(position: Point, vector: Point, distance: float, bounds: Point) -> Point:
    """Stop the entire movement vector at the first wall, including diagonal runs."""
    if distance <= 0:
        return position
    for current, component, extent in zip(position, vector, bounds):
        if component > 0:
            distance = min(distance, (extent - current) / component)
        elif component < 0:
            distance = min(distance, -current / component)
    x, y = position
    return (min(bounds[0], max(0.0, x + vector[0] * distance)),
            min(bounds[1], max(0.0, y + vector[1] * distance)))
