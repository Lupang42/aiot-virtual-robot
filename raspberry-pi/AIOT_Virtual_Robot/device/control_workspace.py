"""Reusable robot state and the two movement controllers, without GUI or camera I/O."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import dist, hypot, isfinite

from .direction_control import SECTORS, UNITS, DirectionSectors, Point, advance, projected_angle
from .finger_pose import FingerPose, FingerSettings, finger_pose, geometry_command
from .gesture_recognition import GestureFrame
from .move_stabilization import BASELINE_SETTINGS, MoveStabilizer
from .path_drawing import PathDrawing, PathSample, camera_to_workshop


class InputMode(str, Enum):
    PATH = "PATH"
    DIRECTION = "DIRECTION"


@dataclass(frozen=True)
class WorkshopSettings:
    columns: int = 20
    rows: int = 20
    speed: float = 5.0
    path_speed: float = 22.0
    max_gap_s: float = 0.25
    angle_hysteresis_deg: float = 7.0
    min_palm_ratio: float = 0.30
    min_plane_fraction: float = 0.45
    path_smoothing: float = 0.65
    path_spacing: float = 0.12
    path_join_radius: float = 0.85
    path_jump_ratio: float = 0.24

    def __post_init__(self) -> None:
        if not (
            4 <= self.columns <= 60 and 4 <= self.rows <= 60
            and all(isfinite(n) and n > 0 for n in (
                self.speed, self.path_speed, self.max_gap_s, self.path_spacing, self.path_join_radius,
            )) and 0 < self.min_palm_ratio <= 1 and 0 < self.min_plane_fraction <= 1
            and 0 < self.path_smoothing <= 1 and 0 < self.path_jump_ratio <= 1
            and 0 <= self.angle_hysteresis_deg < 22.5
        ):
            raise ValueError("Invalid workshop bounds, speeds, or movement thresholds.")


@dataclass(frozen=True)
class ControlFrame:
    mode: InputMode
    pose: FingerPose
    baseline_command: str | None
    final_command: str | None
    angle: float | None
    sector: str | None
    sample: PathSample | None
    position: Point
    moving: bool
    heading: Point | None
    reason: str


class Workshop:
    def __init__(self, settings: WorkshopSettings = WorkshopSettings(), finger: FingerSettings = FingerSettings()) -> None:
        self.settings = settings
        self.finger = finger
        self.bounds = settings.columns, settings.rows
        self.start = settings.columns / 2, settings.rows / 2
        self.pickup = settings.columns * 0.66, settings.rows * 0.39
        self.target = settings.columns * 0.76, settings.rows * 0.61
        self.target_radius = min(self.bounds) * 0.06
        self.mode = InputMode.PATH
        self.path = PathDrawing(settings.path_smoothing, settings.path_spacing, settings.path_join_radius,
                                hypot(*self.bounds) * settings.path_jump_ratio)
        self.direction = DirectionSectors(settings.angle_hysteresis_deg)
        self.baseline = MoveStabilizer(BASELINE_SETTINGS)
        self._last_ms: int | None = None
        self.trails: list[list[Point]] = []
        self.reset()

    def set_mode(self, mode: InputMode) -> None:
        if mode != self.mode:
            self.mode = mode
            self.reset()

    def reset(self) -> None:
        self.position = self.start
        self.clear_paths()

    def clear_paths(self) -> None:
        self.trails.clear()
        self.path.clear()
        self.direction.update(None)
        self.baseline.reset()
        self._active = False
        self._trail_active = False

    def update(self, frame: GestureFrame, size: tuple[int, int]) -> ControlFrame:
        elapsed = (frame.timestamp_ms - self._last_ms) / 1000 if self._last_ms is not None else 0.0
        start_frame = self._last_ms is None
        ordered = start_frame or elapsed > 0
        if ordered:
            self._last_ms = frame.timestamp_ms
        if not ordered or elapsed > self.settings.max_gap_s:
            self.path.interrupt()
            self.direction.update(None)
            self.baseline.reset()
            self._active = False
            self._trail_active = False

        baseline = self.baseline.update(frame).command if ordered else None
        pose = finger_pose(frame, *size, self.finger) if ordered else FingerPose()
        decision = geometry_command(frame, pose, self.finger)
        command = decision.command
        angle = projected_angle(frame, *size, self.settings.min_palm_ratio, self.settings.min_plane_fraction) if decision.coordinate else None
        sector = self.direction.update(angle)
        previous = self.position
        dt = elapsed if self._active and ordered and elapsed <= self.settings.max_gap_s else 0.0
        sample = None
        active = False
        reason = "Ready" if frame.hand_detected else "Hand not detected"
        if decision.coordinate is None:
            self.path.interrupt()
            if frame.hand_detected:
                if not pose.valid:
                    reason = "Invalid landmarks"
                elif command:
                    reason = command
                else:
                    reason = "Model gesture blocked" if pose.pointing else "Extend index only"
        elif self.mode == InputMode.PATH:
            raw = camera_to_workshop(decision.coordinate, size, self.bounds)
            sample, self.position = self.path.step(raw, self.position, dt * self.settings.path_speed)
            active = self.path.following
            reason = "Following path" if active else "Align cursor with robot to join"
        elif sector is None:
            command = None
            reason = "No reliable screen direction"
        else:
            active = True
            self.position = advance(self.position, UNITS[sector], dt * self.settings.speed, self.bounds)
            blocked = self.position == previous and advance(previous, UNITS[sector], 0.001, self.bounds) == previous
            reason = "At boundary" if blocked else "Direction active"

        actual_distance = dist(previous, self.position)
        moving = actual_distance > 1e-8
        heading = None
        if moving:
            heading = tuple((b - a) / actual_distance for a, b in zip(previous, self.position))
            if not self._trail_active:
                self.trails.append([previous])
            self.trails[-1].append(self.position)
        self._trail_active = moving or (active and self._trail_active)
        self._active = active
        return ControlFrame(self.mode, pose, baseline, command, angle,
                            SECTORS[sector] if sector is not None else None, sample,
                            self.position, moving, heading, reason)
