"""Logical robot and cargo state, independently callable by a future input client."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, dist, hypot, isfinite, radians, sin, sqrt
from statistics import median
from threading import Event
from time import monotonic, perf_counter

from .client import ServerError
from .conveyors import Conveyors
from .humanoid_robot import Humanoid
from .workspace import Cell, Point, Workspace


DIAGONAL = 1 / sqrt(2)
PICK_DISTANCE = 2.85
PICK_FORWARD_COS = cos(radians(35))
TRACK_TURN_DISTANCE = .55
TRACK_TURN_DEGREES = 12
TRACK_SHARP_TURN_DISTANCE = .95
TRACK_SHARP_TURN_DEGREES = 75
DIRECTIONS = {"UP": (0, -1), "UP_RIGHT": (DIAGONAL, -DIAGONAL), "RIGHT": (1, 0),
              "DOWN_RIGHT": (DIAGONAL, DIAGONAL), "DOWN": (0, 1),
              "DOWN_LEFT": (-DIAGONAL, DIAGONAL), "LEFT": (-1, 0), "UP_LEFT": (-DIAGONAL, -DIAGONAL)}


class CargoActionUnavailable(ValueError):
    """The requested cargo action cannot be applied to the current scene."""


def unit(vector: Point) -> Point:
    length = hypot(*vector)
    if not isfinite(length) or length == 0:
        raise ValueError("Movement needs a nonzero finite vector.")
    return vector[0] / length, vector[1] / length


def heading(yaw: float) -> Point:
    angle = radians(yaw)
    return -sin(angle), cos(angle)


def distance_to_segment(point: Point, start: Point, end: Point) -> float:
    dx, dz = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dz * dz
    if not length_squared:
        return dist(point, start)
    t = max(0, min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dz) / length_squared))
    return dist(point, (start[0] + dx * t, start[1] + dz * t))


@dataclass(frozen=True)
class RobotState:
    position: Point
    yaw: float = 180
    cargo: str = "ground"
    status: str = "idle"
    cargo_position: Point | None = None
    cargo_yaw: float = 0.0


class RobotController:
    def __init__(self, workshop: Workspace, robot: Humanoid) -> None:
        self.workshop, self.robot = workshop, robot
        self.s = workshop.settings
        self.belts = Conveyors(robot, workshop.lanes) if workshop.lanes else None
        self.state = RobotState(self.s.start)
        self.spawned = False
        self._stop = Event()
        self.path_visible = True
        self.path: list[Point] = []
        self._cells: set[Cell] = set()
        self._turn_anchor: Point | None = None
        self.render_times_ms: list[float] = []

    def get_state(self) -> RobotState:
        return self.state

    def measurements(self) -> dict:
        return {"renders": len(self.render_times_ms),
                "median_render_ms": median(self.render_times_ms) if self.render_times_ms else None,
                "max_render_ms": max(self.render_times_ms, default=None), "path_points": len(self.path)}

    def _check(self) -> None:
        if not self.workshop.ready or not self.spawned:
            raise ValueError("Create the workspace and spawn the robot first.")

    def _apply(self, action, *args) -> None:
        try:
            action(*args)
        except ServerError:
            self._stop.set()
            self.spawned = False
            raise

    def spawn(self) -> None:
        if not self.workshop.ready:
            raise ValueError("Create the workspace first.")
        self.reset()

    def reset(self) -> None:
        self.restore(RobotState(self.s.start, cargo_position=self.s.pickup if not self.belts else None))

    def restore(self, initial: RobotState) -> None:
        if not self.workshop.ready:
            raise ValueError("Create the workspace first.")
        self.stop()
        self.reset_tracking_heading()
        self.clear_path()
        initial = replace(initial, status={"ground": "idle", "carrying": "carrying", "placed": "complete"}[initial.cargo])
        self._apply(self.robot.spawn, initial.position, initial.yaw)
        cargo_point = (initial.position if initial.cargo == "carrying" else initial.cargo_position
                       or (self.s.pickup if initial.cargo == "ground" else self.s.drop))
        if self.belts:
            self._apply(self.robot.clear_cargo, initial.status)
            self._apply(self.belts.reset)
        else:
            self._apply(self.robot.cargo, cargo_point, initial.yaw if initial.cargo == "carrying" else initial.cargo_yaw,
                        initial.cargo, initial.status)
        self.state = initial
        self.spawned = True
        self.path = [initial.position]

    def stop(self) -> None:
        self._stop.set()

    def stop_stream(self) -> None:
        self.stop()
        if self.spawned and self.robot.walking:
            status = "carrying" if self.state.cargo == "carrying" else "idle"
            self._apply(self.robot.settle, status)
            self.state = replace(self.state, status=status)

    def floor_cargo_position(self) -> Point | None:
        if self.state.cargo == "carrying":
            return None
        if self.belts and self.state.cargo == "ground":
            return self.belts.input_position
        return self.state.cargo_position or (self.s.pickup if self.state.cargo == "ground" else self.s.drop)

    @property
    def cargo_clearance(self) -> float:
        return 2.35 * self.s.robot_scale

    def _step(self, point: Point, vector: Point, quick: bool = False, *, yaw: float | None = None,
              pass_cargo: bool = False) -> None:
        if not self.s.contains(point):
            raise ValueError("Target would put part of the robot outside the workspace.")
        cargo_point = None if pass_cargo else self.floor_cargo_position()
        if cargo_point is not None and distance_to_segment(cargo_point, self.state.position, point) < self.cargo_clearance:
            raise ValueError("Movement would overlap the cargo; approach from a nearby position.")

        if yaw is None:
            yaw = degrees(atan2(-vector[0], vector[1]))
        status = "carrying" if self.state.cargo == "carrying" else "moving"
        start = perf_counter()
        self._apply(self.robot.pose, point, yaw, status if self.state.status != status else None, None, quick)
        self.render_times_ms.append((perf_counter() - start) * 1000)
        self.state = replace(self.state, position=point, yaw=yaw, status=status)
        if not self.path or self.path[-1] != point:
            self.path.append(point)

    def move_direction(self, direction: str | Point, speed: float, delta_time: float) -> RobotState:
        self._check()
        if not (isfinite(speed) and speed >= 0 and isfinite(delta_time) and delta_time >= 0):
            raise ValueError("Speed and elapsed time must be nonnegative and finite.")
        if self._stop.is_set() or speed == 0 or delta_time == 0:
            return self.state
        vector = unit(DIRECTIONS[direction.upper()] if isinstance(direction, str) else direction)
        distance = speed * min(delta_time, 0.25)
        for current, component in zip(self.state.position, vector):
            if component > 0:
                distance = min(distance, (self.s.size - self.s.margin - current) / component)
            elif component < 0:
                distance = min(distance, (self.s.margin - current) / component)
        if distance > 1e-8:
            point = tuple(a + b * distance for a, b in zip(self.state.position, vector))
            point = tuple(min(self.s.size - self.s.margin, max(self.s.margin, v)) for v in point)
            self._step(point, vector)
        return self.state

    def begin_motion(self) -> None:
        """Explicitly arm streaming input after reset or STOP."""
        self._check()
        self._stop.clear()

    def go(self, direction: str, distance: float, *, arm: bool = True) -> RobotState:
        if not isfinite(distance) or distance <= 0:
            raise ValueError("Distance must be positive and finite.")
        vector = DIRECTIONS[direction.upper()]
        margin = self.s.margin
        end = tuple(min(self.s.size - margin, max(margin, a + b * distance)) for a, b in zip(self.state.position, vector))
        # Clip the path at the first boundary so diagonal motion cannot slide along a wall.
        ratios = [abs((b - a) / v) for a, b, v in zip(self.state.position, end, vector) if v]
        point = tuple(a + v * min(ratios) for a, v in zip(self.state.position, vector))
        point = tuple(min(self.s.size - margin, max(margin, v)) for v in point)
        return self.move_to(point, arm=arm)

    def move_to(self, point: Point, *, arm: bool = True) -> RobotState:
        return self.follow_path([point], arm=arm)

    def follow_path(self, points: list[Point], *, arm: bool = True) -> RobotState:
        self._check()
        if not all(self.s.contains(point) for point in points):
            raise ValueError("One or more waypoints would exceed workspace bounds.")
        if arm:
            self.begin_motion()
        try:
            interval = 1 / self.s.render_hz
            last = monotonic()
            for target in points:
                while dist(self.state.position, target) > 1e-7:
                    if self._stop.wait(max(0, interval - (monotonic() - last))):
                        return self.state
                    now = monotonic()
                    old = self.state.position
                    difference = target[0] - old[0], target[1] - old[1]
                    remaining = dist(old, target)
                    vector = unit(difference)
                    distance = self.s.speed * min(now - last, .25)
                    last = now
                    point = target if distance >= remaining else tuple(a + b * distance for a, b in zip(old, vector))
                    self._step(point, vector)
        finally:
            self.stop_stream()
        return self.state

    def pick(self, *, legacy_recording: bool = False) -> RobotState:
        self._check()
        from_input = self.belts is not None and self.state.cargo == "ground"
        if from_input and not self.belts.input_ready:
            raise CargoActionUnavailable("Wait for the box to stop on the orange input belt.")
        cargo_point = self.floor_cargo_position()
        if cargo_point is None:
            raise CargoActionUnavailable("Already carrying the box.")
        dx, dz = (box - robot for box, robot in zip(cargo_point, self.state.position))
        distance = hypot(dx, dz)
        reach = self.s.pick_radius if legacy_recording else min(self.s.pick_radius, PICK_DISTANCE * self.s.robot_scale)
        if distance > reach:
            raise CargoActionUnavailable("Box is out of pickup range. Move closer.")
        forward_x, forward_z = heading(self.state.yaw)
        if not legacy_recording and (distance < 1e-8 or dx * forward_x + dz * forward_z < distance * PICK_FORWARD_COS):
            raise CargoActionUnavailable("Face the nearby box to pick it up.")
        self.stop()
        self._apply(self.robot.cargo, self.state.position, self.state.yaw, "carrying", "pick")
        if from_input:
            self._apply(self.belts.take_input)
        self.state = replace(self.state, cargo="carrying", status="pick", cargo_position=None)
        return self.state

    def place(self) -> RobotState:
        self._check()
        if self.state.cargo != "carrying":
            raise CargoActionUnavailable("The robot is not carrying cargo.")
        x, z = self.state.position
        forward_x, forward_z = heading(self.state.yaw)
        reach = 2.40 * self.s.robot_scale
        landing = x + forward_x * reach, z + forward_z * reach
        on_belt = self.belts is not None and self.belts.output.accepts(landing)
        if not on_belt and min(dist(self.state.position, self.s.drop), dist(landing, self.s.drop)) > self.s.drop_radius:
            raise CargoActionUnavailable("Move toward the output belt." if self.belts else "Move into the green drop station.")
        if not self.s.contains(landing):
            raise CargoActionUnavailable("Box would land outside the workspace.")
        if on_belt and self.belts.output_position is not None:
            raise CargoActionUnavailable("Output belt busy. Wait for the box to clear.")
        self.stop()
        if on_belt:
            self._apply(self.belts.load_output, landing, self.state.yaw)
            self.state = replace(self.state, cargo="ground", status="complete", cargo_position=None)
            return self.state
        self._apply(self.robot.cargo, landing, self.state.yaw, "placed", "place")
        self.state = replace(self.state, cargo="placed", status="complete", cargo_position=landing, cargo_yaw=self.state.yaw)
        return self.state

    def replay_point(self, point: Point, *, quick: bool = False, yaw: float | None = None,
                     pass_cargo: bool = False) -> None:
        self._check()
        vector = tuple(b - a for a, b in zip(self.state.position, point))
        if hypot(*vector) > 1e-8:
            self._step(point, unit(vector), quick=quick, yaw=yaw, pass_cargo=pass_cargo)
        elif yaw is not None and yaw != self.state.yaw:
            self.replay_facing(yaw)

    def replay_facing(self, yaw: float) -> None:
        if self.state.yaw != yaw:
            self._apply(self.robot.pose, self.state.position, yaw, None, None, True)
            self.state = replace(self.state, yaw=yaw)
        self.stop_stream()

    def reset_tracking_heading(self) -> None:
        self._turn_anchor = None

    def track_point(self, point: Point) -> None:
        self._check()
        start = self.state.position
        travel = dist(start, point)
        if travel <= 1e-8:
            return
        length = travel
        direction = unit(tuple(b - a for a, b in zip(start, point)))
        box = self.floor_cargo_position()
        if box is not None:
            # A fast finger stroke that crosses the box may still approach up to its contact point.
            radius = self.cargo_clearance + .01
            delta = tuple(b - a for a, b in zip(start, box))
            along = sum(a * b for a, b in zip(delta, direction))
            side_sq = max(0.0, sum(v * v for v in delta) - along * along)
            if side_sq < radius * radius and along > 0:
                length = min(length, along - sqrt(radius * radius - side_sq))
        anchor = self._turn_anchor or start
        target = point if length == travel else tuple(a + b * max(0.0, length) for a, b in zip(start, direction))
        yaw = self.state.yaw
        into_box = length < travel and travel >= .9 * self.s.robot_scale
        dx, dz = direction if into_box else (target[0] - anchor[0], target[1] - anchor[1])
        desired = degrees(atan2(-dx, dz))
        angle_change = abs((desired - yaw + 180) % 360 - 180)
        turn_distance = TRACK_SHARP_TURN_DISTANCE if angle_change >= TRACK_SHARP_TURN_DEGREES else TRACK_TURN_DISTANCE
        update_heading = into_box or hypot(dx, dz) >= turn_distance * self.s.robot_scale
        if update_heading and angle_change >= TRACK_TURN_DEGREES:
            yaw = desired
        if length > 1e-8:
            self._step(target, direction, quick=True, yaw=yaw)
        elif yaw != self.state.yaw:
            self.replay_facing(yaw)
        self._turn_anchor = target if update_heading else anchor

    def clear_path(self) -> None:
        self.set_replay_path(())
        self.path = [self.state.position]

    def set_replay_path(self, points: tuple[Point, ...]) -> None:
        cells = self.workshop.replay_cells(points)
        if self.path_visible and cells != self._cells:
            self._apply(self.workshop.replace_path, self._cells - cells, cells - self._cells)
        self._cells = cells

    def show_path(self, visible: bool) -> None:
        if visible != self.path_visible:
            self._apply(self.workshop.change_path, self._cells, visible)
            self.path_visible = visible
