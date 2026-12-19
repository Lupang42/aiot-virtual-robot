"""Translate the current hand into bounded Minecraft robot actions."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from pathlib import Path

from device.control_workspace import InputMode, WorkshopSettings
from device.direction_control import DirectionSectors, SECTORS, projected_angle
from device.finger_pose import FingerPose, FingerSettings, finger_pose, geometry_command
from device.gesture_recognition import GestureFrame
from device.move_stabilization import MoveDecision, usable_tip

from .job_replay import JobReplay
from .path_target import PathTarget
from .robot_controller import Point, RobotController


ACTION_HOLD_MS = 210
ACTION_RELEASE_MS = 120
POINTING_HOLD_MS = 200
PINKY_START_MS = 240
START_PROMPT = "Hold pinky up to start"
PATH_LINK_MS = 90
PATH_RENDER_HZ = 20
PATH_MAX_SPEED = 41.0
REMOTE_PATH_HOLD_MS = 450
REMOTE_PATH_INTERVAL = 1 / 12
PASSIVE_LABELS = (None, "", "None", "Unknown", "Pointing_Up")


@dataclass(frozen=True)
class CameraDecision:
    command: str | None
    message: str
    cursor: Point | None = None
    sector: str | None = None


class GestureControl:
    def __init__(self, robot: RobotController, mode: InputMode, program_path: Path | None = None,
                 *, require_observed_release: bool = False) -> None:
        self.robot = robot
        self.mode = mode
        self.enabled = False
        self.motion = WorkshopSettings()
        self.finger = FingerSettings()
        self.path = PathTarget(robot.s.size, robot.s.margin)
        self.direction = DirectionSectors(self.motion.angle_hysteresis_deg)
        self.job = JobReplay(robot, program_path)
        self.last_frame: int | None = None
        self.last_tick: int | None = None
        self._path_tick: float | None = None
        self.last_pointing: int | None = None
        self.path_pose: FingerPose | None = None
        self.path_started = 0
        self.pinky_started: int | None = None
        self.pinky_pose: str | None = None
        self.pinky_hold_ms = 0
        self.action: str | None = None
        self.action_started = self.action_seen = 0
        self.action_result: str | None = None
        self.require_observed_release = require_observed_release
        self._action_released = False
        self._pinky_needs_release = require_observed_release

    def _stop_motion(self) -> None:
        self.last_tick = None
        self._path_tick = None
        self.last_pointing = None
        self.path_pose = None
        self.pinky_started = None
        self.path.reset()
        self.direction.update(None)
        self.robot.reset_tracking_heading()
        self.robot.stop_stream()

    def _clear_action(self) -> None:
        self.action = self.action_result = None
        self._action_released = False

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.suspend_input()
        self._clear_action()

    def suspend_input(self) -> None:
        if not self.enabled:
            self._pinky_needs_release = self.require_observed_release
            self.pinky_hold_ms = 0
        self._stop_motion()
        if self.action_result is None:
            self._clear_action()
        self.job.pause()
        self.last_frame = None

    def set_mode(self, mode: InputMode) -> None:
        if mode != self.mode:
            self._stop_motion()
            if not self.require_observed_release:
                self._clear_action()
            self.mode = mode

    def reset(self) -> None:
        self.set_enabled(False)
        self.job.reset_live()
        self.robot.reset()

    def clear_path(self) -> None:
        self.set_enabled(False)
        self.robot.clear_path()

    def start_saved(self) -> str:
        if not self.enabled:
            return "Start control before replay"
        if self.job.replaying:
            return "Already repeating"
        if self.job.external:
            try:
                if not self.job.path:
                    return "No local saved program"
                self.job.load_local()
            except (OSError, KeyError, TypeError, ValueError):
                return "No usable local saved program"
        self._stop_motion()
        return self.job.start()

    def _work(self, command: str, timestamp: int, remote_contiguous: bool | None = None,
              record_at: int | None = None) -> str:
        # A missing remote frame can break a pending hold without releasing an executed action.
        pending = self.action_result is None
        gap = timestamp - self.action_seen > ACTION_RELEASE_MS
        timed_release = gap and (self._action_released or remote_contiguous is None)
        if self.action != command or timed_release or (pending and remote_contiguous is False):
            self.action = command
            self.action_started = timestamp
            self.action_result = None
        self._action_released = False
        self.action_seen = timestamp
        if self.action_result is None and timestamp - self.action_started >= ACTION_HOLD_MS:
            record_at = timestamp if record_at is None else record_at
            try:
                if command == "PICK":
                    self.robot.pick()
                    self.job.add(record_at, action=command)
                    self.action_result = "Cargo picked up"
                    self.job.emit("pick", result="success", source="manual")
                elif command == "PLACE":
                    self.robot.place()
                    self.job.add(record_at, action=command)
                    self.job.emit("place", result="success", source="manual")
                    self.action_result = "Cargo placed"
                    if self.robot.belts:
                        self.action_result = ("Box on output belt" if self.robot.state.cargo == "ground"
                                              else "Box on floor - aim at the output belt")
                elif command == "CONFIRM":
                    self.action_result = self.job.confirm(record_at)
                else:
                    self.job.delete()
                    self.action_result = "Recording deleted"
            except (ValueError, OSError) as exc:
                if command in ("PICK", "PLACE"):
                    self.job.emit(command.lower(), result="rejected", source="manual", detail=str(exc))
                self.action_result = str(exc) if isinstance(exc, ValueError) else "Could not update saved recording"
        return self.action_result or f"Hold {command} briefly"

    def _elapsed(self, timestamp: int, render_hz: float) -> float:
        if self.last_tick is None:
            self.last_tick = timestamp
            return 0.0
        elapsed = (timestamp - self.last_tick) / 1000
        if elapsed < 1 / render_hz:
            return 0.0
        self.last_tick = timestamp
        return min(elapsed, self.motion.max_gap_s)

    def step_replay(self, timestamp: int) -> str:
        try:
            return self.job.update(timestamp)
        except ValueError as exc:
            self.job.reset_live()
            self._stop_motion()
            return str(exc)

    def update(self, frame: GestureFrame, size: tuple[int, int], *, tick_replay: bool = True,
               remote_contiguous: bool | None = None, control_time: float | None = None) -> CameraDecision:
        timestamp = frame.timestamp_ms
        remote_path = control_time is not None and self.mode == InputMode.PATH
        record_at = round(control_time * 1000) if control_time is not None else timestamp
        path_hold = REMOTE_PATH_HOLD_MS if remote_path else self.path.HOLD_MS
        self.pinky_hold_ms = 0
        if self.last_frame is not None:
            gap_ms = timestamp - self.last_frame
            # At 10 Hz, consecutive Pi samples can be two 15 FPS camera frames apart.
            if remote_contiguous is False or (remote_contiguous is None and gap_ms > ACTION_RELEASE_MS):
                self.pinky_started = None
            gap = gap_ms / 1000
            if gap <= 0 or gap > self.motion.max_gap_s:
                if not (remote_path and self.path.retain(timestamp, path_hold)):
                    self._stop_motion()
                if not self.require_observed_release or self._action_released or self.action_result is None:
                    self._clear_action()
                self.job.pause()
            if gap <= 0:
                return CameraDecision(None, "Stale camera frame")
        elif self.action_result is not None:
            # Require an observed release before repeating a completed action after recovery.
            self.action_seen = timestamp
        self.last_frame = timestamp
        pose = finger_pose(frame, *size, self.finger)
        self.pinky_pose = pose.pinky_vertical
        if pose.pinky_vertical != "UP":
            self._pinky_needs_release = False
        if pose.pinky_vertical == "DOWN":
            self.pinky_started = None
            if self.enabled:
                self.set_enabled(False)
            return CameraDecision("STOP", "Pinky down - control paused")
        if pose.pinky_vertical == "UP" and not self.enabled:
            if self._pinky_needs_release:
                return CameraDecision(None, "Lower pinky before rearming")
            if self.pinky_started is None:
                self.pinky_started = timestamp
            self.pinky_hold_ms = timestamp - self.pinky_started
            if self.pinky_hold_ms < PINKY_START_MS:
                return CameraDecision(None, START_PROMPT)
            self.set_enabled(True)
            return CameraDecision("START", "Control ready - lower your pinky")
        self.pinky_started = None
        decision = MoveDecision() if pose.pinky_vertical else geometry_command(frame, pose, self.finger)
        command = decision.command
        coordinate = decision.coordinate
        if pose.thumb_up and frame.command in (None, "MOVE") and frame.gesture in (*PASSIVE_LABELS, "Thumb_Up", "Closed_Fist"):
            command = "CONFIRM"
        elif pose.palm_open and frame.gesture in (*PASSIVE_LABELS, "Open_Palm"):
            command = "PLACE"
        work_hint = frame.gesture in ("Closed_Fist", "Thumb_Up", "Thumb_Down", "Open_Palm")
        path_fist = self.mode == InputMode.PATH and frame.gesture == "Closed_Fist"
        if command == "MOVE" and (pose.index_tucked or path_fist or (work_hint and (frame.confidence or 0) >= .45)):
            command = None
        if coordinate is not None and command == "MOVE":
            self.last_pointing = timestamp
        elif (command is None and pose.pointing_relaxed
              and (self.mode == InputMode.DIRECTION or self.path.point is not None)
              and not pose.index_tucked and self.last_pointing is not None
              and timestamp - self.last_pointing <= POINTING_HOLD_MS
              and frame.gesture in PASSIVE_LABELS):
            coordinate = usable_tip(frame)
            if coordinate is not None:
                command = "MOVE"
        if not self.enabled:
            return CameraDecision(command, START_PROMPT)
        if command != self.action:
            self._action_released = True
        if self.job.replaying:
            if command == "CANCEL":
                self.robot.stop_stream()
                self.job.pause()
                return CameraDecision(command, self._work(command, timestamp, remote_contiguous, record_at))
            message = self.step_replay(timestamp) if tick_replay else "Repeating / thumb down to delete"
            return CameraDecision(command, message)
        if coordinate is None or command != "MOVE":
            tracking_gap = (self.mode == InputMode.PATH and command is None and
                            (not frame.hand_detected or not pose.valid) and self.path.note_loss(timestamp))
            if tracking_gap:
                # Stop the rig immediately. Only the finger-to-robot association survives a short gap.
                if remote_path:
                    self.suspend_path()
                else:
                    self.robot.stop_stream()
                return CameraDecision(None, "Tracking briefly lost - stopped")
            self._stop_motion()
            if command in ("PICK", "PLACE", "CONFIRM", "CANCEL"):
                return CameraDecision(command, self._work(command, timestamp, remote_contiguous, record_at))
            if timestamp - self.action_seen > ACTION_RELEASE_MS:
                self._clear_action()
            return CameraDecision(command, "Extend index to move" if frame.hand_detected else "Hand lost - stopped")

        self._clear_action()
        before_pose = self.robot.state
        before = before_pose.position
        cursor = sector = None
        try:
            if self.mode == InputMode.PATH:
                if self.path.point is not None and not self.path.retain(timestamp, path_hold):
                    self._stop_motion()
                if not self._settle_index(pose, timestamp, keep_pointing=remote_path):
                    return CameraDecision(None, "Hold index straight to link")
                if self.path.point is None:
                    self.last_tick = timestamp
                cursor = self.path.update(coordinate, size, before, timestamp, path_hold)
                if remote_path:
                    return CameraDecision("MOVE", "Index linked - move fingertip", cursor)
                elapsed = self._elapsed(timestamp, max(self.robot.s.render_hz, PATH_RENDER_HZ))
                target = self.path.next_position(before, elapsed, PATH_MAX_SPEED)
                message = "Index linked - move fingertip"
                if target != before:
                    self.robot.begin_motion()
                    self.robot.track_point(target)
                    if dist(self.robot.state.position, target) > 1e-8:
                        cursor = self.robot.state.position
                        self.path.stop_at_obstacle(cursor)
                        if cursor == before:
                            self.robot.stop_stream()
                            message = "Box ahead - face it and make a fist"
                elif elapsed:
                    self.robot.stop_stream()
            else:
                angle = projected_angle(frame, *size, self.motion.min_palm_ratio, self.motion.min_plane_fraction)
                index = self.direction.update(angle)
                if index is None:
                    self._stop_motion()
                    return CameraDecision(None, "No screen direction - stopped")
                sector = SECTORS[index]
                elapsed = self._elapsed(timestamp, self.robot.s.render_hz)
                if elapsed:
                    self.robot.begin_motion()
                    self.robot.move_direction(sector, self.robot.s.speed, elapsed)
                    if self.robot.state.position == before:
                        self.robot.stop_stream()
                        return CameraDecision("MOVE", "Workspace boundary - stopped", sector=sector)
                message = f"Direction: {sector}"
        except ValueError as exc:
            self._stop_motion()
            return CameraDecision("MOVE", str(exc), cursor, sector)
        after = self.robot.state
        if after.position != before or after.yaw != before_pose.yaw:
            yaw = after.yaw if self.mode == InputMode.PATH else None
            self.job.add(record_at, position=after.position, yaw=yaw)
        return CameraDecision("MOVE", message, cursor, sector)

    def suspend_path(self) -> None:
        self._path_tick = None
        self.path.suspend(self.robot.state.position)
        self.robot.stop_stream()

    def advance_path(self, now: float, decision: CameraDecision) -> CameraDecision:
        if self.path.point is None or decision.command != "MOVE":
            return decision
        if self._path_tick is None:
            self._path_tick = now
            return decision
        elapsed = now - self._path_tick
        if elapsed + 1e-8 < REMOTE_PATH_INTERVAL:
            return decision
        self._path_tick = now
        before = self.robot.state
        target = self.path.interpolate(before.position, min(elapsed, REMOTE_PATH_INTERVAL), PATH_MAX_SPEED)
        try:
            if target == before.position:
                self.robot.stop_stream()
            else:
                self.robot.begin_motion()
                self.robot.track_point(target)
                if dist(self.robot.state.position, target) > 1e-8:
                    self.path.stop_at_obstacle(self.robot.state.position)
                    if self.robot.state.position == before.position:
                        self.robot.stop_stream()
                        decision = CameraDecision("MOVE", "Box ahead - face it and make a fist", self.path.point)
        except ValueError as exc:
            self._stop_motion()
            return CameraDecision(None, str(exc))
        after = self.robot.state
        if after.position != before.position or after.yaw != before.yaw:
            self.job.add(round(now * 1000), position=after.position, yaw=after.yaw)
        return decision

    def _settle_index(self, pose: FingerPose, timestamp: int, *, keep_pointing: bool = False) -> bool:
        if keep_pointing and self.path.point is not None and pose.pointing:
            self.path_pose = pose
            return True
        # Joint changes can move the fingertip while the hand remains in place.
        reference = self.path_pose
        if reference is not None and (
            abs(pose.index_bend - reference.index_bend) > 10
            or abs(pose.index_reach - reference.index_reach) > .035
            or abs(pose.index_mcp_bend - reference.index_mcp_bend) > 9
            or any(abs(a - b) > .18 for a, b in zip(pose.other_extension, reference.other_extension))
        ):
            self._stop_motion()
        if self.path_pose is None:
            self.path_pose = pose
            self.path_started = timestamp
        elif self.path.point is not None and pose.pointing:
            # Follow gradual changes of a still-pointing hand without losing the link.
            self.path_pose = pose
        return timestamp - self.path_started >= PATH_LINK_MS
