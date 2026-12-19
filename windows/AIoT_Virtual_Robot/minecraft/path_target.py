"""Relative, automatically acquired index-finger target for the Minecraft floor."""

from __future__ import annotations

from math import dist, hypot, sqrt

from device.direction_control import Point
from device.gesture_recognition import Landmark
from device.path_drawing import camera_to_workshop


class PathTarget:
    HOLD_MS = 250
    LOSS_HOLD_MS = 150
    GAIN = .87
    DEAD_ZONE = .035
    TIP_DEAD_ZONE = .12
    FINE_TIP_DEAD_ZONE = .05
    MIN_SAMPLE_STEP = .018
    IMMEDIATE_REVERSAL = .58
    IMMEDIATE_REVERSAL_FROM_REST = .88
    CATCH_UP = 24.0
    ACCELERATION = 260.0
    BRAKING = 330.0

    def __init__(self, extent: float, margin: float) -> None:
        self.extent, self.margin = extent, margin
        self.reset()

    def reset(self) -> None:
        self._tip: Point | None = None
        self._sample: Point | None = None
        self._goal: Point | None = None
        self.point: Point | None = None
        self._seen = 0
        self._speed = 0.0
        self._lost = False
        self._sample_step: Point = (0.0, 0.0)
        self._stroke_direction: Point | None = None
        self._velocity: Point = (0.0, 0.0)
        self._resume_at_tip = False

    def retain(self, timestamp: int, hold_ms: int = HOLD_MS) -> bool:
        hold = self.LOSS_HOLD_MS if self._lost else hold_ms
        return self._tip is not None and 0 <= timestamp - self._seen <= hold

    def note_loss(self, timestamp: int) -> bool:
        self._lost = True
        self._sample_step = (0.0, 0.0)
        return self.retain(timestamp)

    def update(self, tip: Landmark, size: tuple[int, int], position: Point, timestamp: int,
               hold_ms: int = HOLD_MS) -> Point:
        sample = camera_to_workshop(tip, size, (self.extent, self.extent))
        if self._resume_at_tip or not self.retain(timestamp, hold_ms) or dist(self._sample, sample) > self.extent * .18:
            self.reset()
            self._tip = self._sample = sample
            self._seen = timestamp
            self._goal = self.point = position
            return position

        finger_delta = tuple(after - before for before, after in zip(self._tip, sample))
        displacement = hypot(*finger_delta)
        sample_step = tuple(after - before for before, after in zip(self._sample, sample))
        step_length = hypot(*sample_step)
        previous_length = hypot(*self._sample_step)
        steady = (
            min(step_length, previous_length) >= self.MIN_SAMPLE_STEP
            and sum(a * b for a, b in zip(sample_step, self._sample_step)) >= .8 * step_length * previous_length
            and sum(a * b for a, b in zip(sample_step, finger_delta)) >= .65 * step_length * displacement
        )
        reverse = self._stroke_direction is not None and sum(
            a * b for a, b in zip(finger_delta, self._stroke_direction)
        ) <= -.65 * displacement
        dead_zone = self.FINE_TIP_DEAD_ZONE if steady else self.TIP_DEAD_ZONE
        travel = max(0.0, displacement - dead_zone)
        # Require a clearer one-frame reversal after the finger has come to rest.
        active = previous_length >= self.TIP_DEAD_ZONE and step_length >= self.MIN_SAMPLE_STEP
        reverse_threshold = self.IMMEDIATE_REVERSAL if active else self.IMMEDIATE_REVERSAL_FROM_REST
        if reverse and not steady and displacement < reverse_threshold:
            travel = 0.0
        self._sample_step = sample_step
        if travel:
            direction = tuple(v / displacement for v in finger_delta)
            dx, dy = (v * travel for v in direction)
            self._stroke_direction = direction
            self._tip = self._tip[0] + dx, self._tip[1] + dy
            # Apply accepted motion to the clipped goal so it can leave a wall without accumulated overshoot.
            self._goal = tuple(min(self.extent - self.margin, max(self.margin, goal + change * self.GAIN))
                               for goal, change in zip(self._goal, (dx, dy)))
        smoothing = min(.96, .68 + travel / (self.extent * .035))
        next_point = tuple(value + (goal - value) * smoothing for value, goal in zip(self.point, self._goal))
        interval = (timestamp - self._seen) / 1000
        if interval > 0:
            self._speed = dist(self.point, next_point) / interval
        self.point = next_point
        self._sample, self._seen = sample, timestamp
        self._lost = False
        return self.point

    def stop_at_obstacle(self, position: Point) -> None:
        # Clear unreachable travel without unlinking the finger from the robot.
        self._goal = self.point = position
        self._speed = 0.0
        self._velocity = (0.0, 0.0)

    def suspend(self, position: Point) -> None:
        if self.point is not None:
            self.stop_at_obstacle(position)
            self._resume_at_tip = True

    def interpolate(self, position: Point, elapsed: float, max_speed: float) -> Point:
        if self.point is None or elapsed <= 0:
            return position
        distance = dist(position, self.point)
        if distance <= self.DEAD_ZONE:
            self._velocity = (0.0, 0.0)
            return position
        dx, dz = ((end - start) / distance for start, end in zip(position, self.point))
        # A new goal can brake a stroke but cannot move the robot along an old heading.
        speed = max(0., self._velocity[0] * dx + self._velocity[1] * dz)
        desired = min(max_speed, distance * self.CATCH_UP, sqrt(2 * self.BRAKING * distance))
        speed = max(speed - self.BRAKING * elapsed, min(desired, speed + self.ACCELERATION * elapsed))
        travel = min(distance, speed * elapsed)
        self._velocity = (dx * speed, dz * speed) if travel < distance else (0.0, 0.0)
        return self.point if travel == distance else (position[0] + dx * travel, position[1] + dz * travel)

    def next_position(self, position: Point, elapsed: float, max_speed: float) -> Point:
        if self.point is None or elapsed <= 0:
            return position
        distance = dist(position, self.point)
        if distance <= self.DEAD_ZONE:
            return position
        speed = min(max_speed, self._speed + self.CATCH_UP * (distance - self.DEAD_ZONE))
        fraction = min(1.0, speed * elapsed / distance)
        return tuple(a + (b - a) * fraction for a, b in zip(position, self.point))
