"""Record and repeat accepted robot poses and cargo actions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import dist, isfinite
from pathlib import Path
import re
from uuid import uuid4

from .robot_controller import CargoActionUnavailable, Point, RobotController, RobotState


MAX_RECORDING_MS = 300_000
LOOP_PAUSE_MS = 650
RECORDING = Path(__file__).resolve().parents[1] / "logs" / "minecraft_last_recording.json"
PROGRAM_ID = re.compile(r"[a-f0-9]{32}\Z")


@dataclass(frozen=True)
class Step:
    at: int
    position: Point | None = None
    action: str | None = None
    yaw: float | None = None


class JobReplay:
    def __init__(self, robot: RobotController, path: Path | None = None) -> None:
        self.robot, self.path = robot, path
        self.initial: RobotState | None = None
        self.steps: list[Step] = []
        self.duration = 0
        self.legacy_pickup = False
        self.conveyor_job = False
        self.pending: list[Step] = []
        self.draft: RobotState | None = None
        self.record_from: int | None = None
        self.replaying = False
        self._elapsed = 0
        self._previous: int | None = None
        self._index = 0
        self._returning: list[Point] = []
        self._preparing = False
        self._finished = False
        self.program_id: str | None = None
        self.external = False
        self.revision = 0
        self.listener = None
        if path and path.exists():
            try:
                self.load_local()
            except (OSError, ValueError, TypeError, KeyError):
                pass

    def emit(self, event: str, **detail) -> None:
        if self.listener:
            self.listener(event, **detail)

    def cancelled(self, program_id: str) -> bool:
        return bool(self.path and (self.path.parent / "cancelled_programs" / program_id).exists())

    def load(self, raw: dict, *, program_id: str | None = None) -> None:
        def point(value):
            if (not isinstance(value, (tuple, list)) or len(value) != 2
                    or any(type(v) not in (int, float) or not isfinite(v) for v in value)
                    or not self.robot.s.contains(tuple(value))):
                raise ValueError("Saved position is outside the workshop")
            return tuple(value)

        if raw["workspace"] != self.robot.s.tag:
            raise ValueError("Saved program belongs to a different workshop")
        version = raw.get("version", 1)
        external = program_id is not None
        program_id = program_id or raw.get("program_id")
        if (type(version) is not int or version not in (1, 2, 3)
                or program_id is not None and (not PROGRAM_ID.fullmatch(program_id) or self.cancelled(program_id))):
            raise ValueError("Invalid or cancelled saved program")
        state = dict(raw["initial"])
        state["position"] = point(state["position"])
        if state["cargo_position"] is not None:
            state["cargo_position"] = point(state["cargo_position"])
        initial = RobotState(**state)
        duration = raw["duration"]
        rows = raw["steps"]
        if (type(duration) is not int or not 0 < duration <= MAX_RECORDING_MS
                or not isinstance(rows, list) or not 0 < len(rows) <= 12000
                or initial.cargo not in ("ground", "carrying", "placed")
                or any(type(v) not in (int, float) or not isfinite(v) for v in (initial.yaw, initial.cargo_yaw))):
            raise ValueError("Invalid saved program")
        steps = []
        for row in rows:
            at, position, action, yaw = row["at"], row["position"], row["action"], row.get("yaw")
            if (type(at) is not int or not (steps[-1].at if steps else 0) <= at <= duration
                    or (action not in ("PICK", "PLACE") if position is None else action is not None)
                    or (yaw is not None and (position is None or type(yaw) not in (int, float) or not isfinite(yaw)))):
                raise ValueError("Invalid saved step")
            steps.append(Step(at, point(position) if position is not None else None, action, yaw))
        self.initial, self.steps, self.duration = initial, steps, duration
        self.conveyor_job = raw.get("conveyors") is True
        self.legacy_pickup = version == 1
        self.program_id = program_id
        self.external = external

    def load_local(self) -> None:
        self.load(json.loads(self.path.read_text(encoding="utf-8")))

    def document(self) -> dict:
        return {"version": 1 if self.legacy_pickup else 3, "workspace": self.robot.s.tag,
                "initial": asdict(self.initial), "steps": [asdict(row) for row in self.steps],
                "duration": self.duration, "conveyors": self.conveyor_job, "program_id": self.program_id}

    def save_local(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.document(), allow_nan=False), encoding="utf-8")
            temporary.replace(self.path)

    @property
    def label(self) -> str:
        if self.replaying:
            return "RETURN" if self._preparing else "LOOP"
        if self.record_from is not None:
            return "REC"
        return "SAVED" if self.steps else ""

    def confirm(self, now: int) -> str:
        if self.replaying:
            return "Already repeating"
        if self.record_from is None:
            self.pending.clear()
            self.draft = self.robot.state
            self.record_from = now
            self.emit("recording_started")
            return "Recording started"
        if not self.pending:
            self.stop_capture()
            return "No robot actions recorded"
        conveyor_job = self.robot.belts is not None
        duration = min(MAX_RECORDING_MS, max(1, now - self.record_from))
        self.steps, self.initial, self.duration = self.pending.copy(), self.draft, duration
        self.legacy_pickup = False
        self.conveyor_job = conveyor_job
        self.program_id = uuid4().hex
        self.external = False
        self.revision += 1
        saved = True
        try:
            self.save_local()
        except OSError:
            saved = False
        self.stop_capture()
        self.emit("approved", local_saved=saved)
        message = self.start(from_end=conveyor_job)
        return message if saved else "Repeating (could not save to disk)"

    def start(self, *, from_end: bool = False) -> str:
        if not self.steps or self.initial is None:
            return "No saved program"
        if self.conveyor_job != (self.robot.belts is not None):
            return "Saved program uses a different workshop layout"
        self.robot.set_replay_path(())
        if self.conveyor_job:
            self._preparing = True
            self._returning = [self.initial.position]
            if from_end:
                self._returning.extend(step.position for step in self.steps if step.position is not None)
        else:
            self.robot.restore(self.initial)
        self.replaying = True
        self._previous, self._elapsed, self._index = None, 0, 0
        self._finished = False
        if not self._preparing:
            self.show_route()
        return "Repeating recorded actions"

    def show_route(self) -> None:
        route = tuple(step.position for step in self.steps if step.position is not None)
        if route:
            self.robot.set_replay_path((self.initial.position, *route))

    def add(self, now: int, *, position: Point | None = None, action: str | None = None,
            yaw: float | None = None) -> None:
        if self.record_from is not None and 0 <= now - self.record_from <= MAX_RECORDING_MS:
            self.pending.append(Step(now - self.record_from, position, action, yaw))

    def stop_capture(self) -> None:
        self.record_from = self.draft = None
        self.pending.clear()

    def pause(self) -> None:
        self._previous = None

    def reset_live(self) -> None:
        self.revision += 1
        self.stop_capture()
        self.replaying = False
        self._preparing = False
        self._returning.clear()
        self.pause()
        self.robot.set_replay_path(())

    def delete(self) -> None:
        program_id = self.program_id
        self.reset_live()
        self.steps.clear()
        self.initial = None
        self.program_id = None
        saved = True
        try:
            if self.path and program_id:
                marker = self.path.parent / "cancelled_programs" / program_id
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
            if self.path and (not self.external or (self.path.exists()
                              and json.loads(self.path.read_text(encoding="utf-8")).get("program_id") == program_id)):
                self.path.unlink(missing_ok=True)
        except OSError:
            saved = False
            raise
        finally:
            self.emit("cancelled", cancelled_id=program_id, local_deleted=saved)

    def update(self, now: int) -> str:
        delta = max(0, min(250, now - self._previous)) if self._previous is not None else 0
        self._previous = now
        if self._preparing:
            while self._returning and dist(self.robot.state.position, self._returning[-1]) <= 1e-7:
                self._returning.pop()
            if self._returning:
                current = self.robot.state.position
                target = self._returning[-1]
                fraction = min(1.0, self.robot.s.speed * delta / (1000 * dist(current, target)))
                point = target if fraction == 1 else tuple(a + (b - a) * fraction for a, b in zip(current, target))
                self.robot.replay_point(point, quick=True, pass_cargo=True)
                return "Returning to the recorded start"
            self.robot.replay_facing(self.initial.yaw)
            self._preparing = False
            self.show_route()
            return "Repeating recorded actions"
        self._elapsed += delta
        message = "Repeating / thumb down to delete"
        if self._index < len(self.steps):
            step = self.steps[self._index]
            if step.at <= self._elapsed:
                if step.position is not None:
                    self.robot.replay_point(step.position, quick=self.conveyor_job, yaw=step.yaw,
                                            pass_cargo=self.conveyor_job)
                elif step.action is not None:
                    try:
                        self.robot.stop_stream()
                        if step.action == "PICK":
                            self.robot.pick(legacy_recording=self.legacy_pickup)
                        else:
                            self.robot.place()
                        self.emit(step.action.lower(), result="success", source="replay")
                    except CargoActionUnavailable as exc:
                        message = f"{step.action} skipped - {exc}"
                        self.emit(step.action.lower(), result="skipped", source="replay", detail=str(exc))
                self._index += 1
        elif self._elapsed >= self.duration + LOOP_PAUSE_MS:
            self.finish_cycle()
            return self.start(from_end=self.conveyor_job)
        elif self._elapsed >= self.duration:
            self.robot.stop_stream()
            self.finish_cycle()
        return message

    def finish_cycle(self) -> None:
        if not self._finished:
            self._finished = True
            self.emit("cycle_completed")

