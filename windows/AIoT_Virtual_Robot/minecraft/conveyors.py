"""Move visible crates on the two owned belts, independently of the camera."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import monotonic

from .client import ServerError, entity_count
from .humanoid_robot import CRATE, Humanoid
from .workspace import ConveyorLane, Point, entity_coords


BELT_SPEED = 5.0
BELT_INTERVAL = .15


class Conveyors:
    def __init__(self, robot: Humanoid, lanes: tuple[ConveyorLane, ConveyorLane]) -> None:
        self.robot, self.workshop = robot, robot.workspace
        self.feed, self.output = lanes
        self.input_tag = self.workshop.settings.tag + "_belt_input"
        self.output_tag = self.workshop.settings.tag + "_belt_output"
        self.input_position: Point | None = None
        self.output_position: Point | None = None
        self.delivered = 0
        self.error: ServerError | None = None
        self._lock = Lock()

    @property
    def input_ready(self) -> bool:
        return self.input_position == self.feed.station

    def _selector(self, tag: str) -> str:
        return self.robot.crate_selector(tag)

    def _spawn(self, point: Point, yaw: float, tag: str) -> None:
        selector = self._selector(tag)
        lines = self.workshop.run([f"kill {selector}", *self.robot.crate_shapes(point, yaw, tag, tag + "_root"),
                                   f"execute if entity {selector}"])
        if entity_count(lines) != len(CRATE):
            raise ServerError("Conveyor crate could not be verified.")

    def _start_feed(self) -> None:
        self._spawn(self.feed.end, 90, self.input_tag)
        self.input_position = self.feed.end

    def reset(self) -> None:
        with self._lock:
            self.workshop.run([f"kill {self._selector(self.output_tag)}"])
            self.output_position = None
            self.delivered = 0
            self._start_feed()
            self.error = None

    def take_input(self) -> None:
        with self._lock:
            self.workshop.run([f"kill {self._selector(self.input_tag)}"])
            self.input_position = None

    def load_output(self, point: Point, yaw: float) -> None:
        with self._lock:
            if self.output_position is not None:
                raise ValueError("Output belt busy. Wait for the box to clear.")
            self._spawn(point, yaw, self.output_tag)
            self.output_position = point
            self.robot.clear_cargo("place")
            self._start_feed()

    def advance(self, elapsed: float) -> None:
        with self._lock:
            distance = BELT_SPEED * min(max(elapsed, 0), .3)
            feed, output = self.input_position, self.output_position
            commands = []
            if feed is not None and not self.input_ready:
                feed = max(self.feed.station[0], feed[0] - distance), feed[1]
                commands.append(self._move(self.input_tag, feed))
            if output is not None:
                if output[0] >= self.output.end[0]:
                    commands.append(f"kill {self._selector(self.output_tag)}")
                    output = None
                else:
                    output = min(self.output.end[0], output[0] + distance), output[1]
                    commands.append(self._move(self.output_tag, output))
            if commands:
                self.workshop.run(commands)
                self.delivered += int(self.output_position is not None and output is None)
                self.input_position, self.output_position = feed, output

    def _move(self, tag: str, point: Point) -> str:
        return f"tp {self._selector(tag)} {entity_coords(self.workshop.settings.world(point))}"

    @contextmanager
    def running(self):
        stopped = Event()

        def run() -> None:
            last = monotonic()
            while not stopped.wait(BELT_INTERVAL):
                now = monotonic()
                try:
                    if self.error is None:
                        self.advance(now - last)
                except ServerError as exc:
                    self.error = exc
                    print(f"Conveyor stopped: {exc}", flush=True)
                last = now

        worker = Thread(target=run, name="minecraft-conveyors", daemon=True)
        worker.start()
        try:
            yield
        finally:
            stopped.set()
            worker.join()
