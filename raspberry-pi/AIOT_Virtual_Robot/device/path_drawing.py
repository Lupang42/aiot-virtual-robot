"""Screen-to-workshop mapping and segmented, speed-limited path following."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist

from .direction_control import Point
from .gesture_recognition import Landmark


def camera_to_workshop(tip: Landmark, size: tuple[int, int], bounds: Point) -> Point:
    width, height = size
    scale = min(bounds[0] / width, bounds[1] / height)
    span_x, span_y = width * scale, height * scale
    return ((bounds[0] - span_x) / 2 + tip.x * span_x,
            (bounds[1] - span_y) / 2 + tip.y * span_y)


@dataclass(frozen=True)
class PathSample:
    raw: Point
    filtered: Point


class PathDrawing:
    def __init__(self, smoothing: float, spacing: float, join_radius: float, jump_limit: float) -> None:
        self.smoothing = smoothing
        self.spacing = spacing
        self.join_radius = join_radius
        self.jump_limit = jump_limit
        self.segments: list[list[PathSample]] = []
        self.interrupt()

    def interrupt(self) -> None:
        self._raw: Point | None = None
        self._filtered: Point | None = None
        self.following = False
        self._cursor = 0

    def clear(self) -> None:
        self.segments.clear()
        self.interrupt()

    def step(self, point: Point, position: Point, distance_budget: float) -> tuple[PathSample, Point]:
        if self._raw is not None and dist(self._raw, point) > self.jump_limit:
            self.interrupt()
        if self._raw is None:
            self.segments.append([])
            self._filtered = point

        # Reacquiring away from the robot records a disconnected segment. The user can join at the robot.
        if not self.following and dist(position, point) <= self.join_radius:
            if self.segments[-1]:
                self.segments.append([])
            self._filtered = point
            self.following = True
            self._cursor = 0

        self._raw = point
        self._filtered = tuple(a + self.smoothing * (b - a) for a, b in zip(self._filtered, point))
        sample = PathSample(point, self._filtered)
        segment = self.segments[-1]
        if not segment or dist(segment[-1].filtered, sample.filtered) >= self.spacing:
            segment.append(sample)

        while self.following and self._cursor < len(segment) and distance_budget > 0:
            target = segment[self._cursor].filtered
            remaining = dist(position, target)
            if remaining <= distance_budget:
                position = target
                distance_budget -= remaining
                self._cursor += 1
            else:
                fraction = distance_budget / remaining
                position = tuple(a + (b - a) * fraction for a, b in zip(position, target))
                break
        return sample, position
