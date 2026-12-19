"""Keep camera acquisition and preview independent of Minecraft command latency."""

from __future__ import annotations

from argparse import Namespace
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import SimpleQueue
from threading import Condition, Event, Thread
from time import monotonic

import numpy as np

from device.control_workspace import InputMode
from device.gesture_recognition import (CameraCaptureError, GestureFrame, GestureModel, camera_images,
                                        open_camera_capture, parse_args)

from .gesture_control import START_PROMPT, CameraDecision, GestureControl
from .robot_controller import RobotController, RobotState
from .status_chat import RobotStatusChat
from .workspace import ConveyorLane, Point


RECONNECT_DELAY_S = 1.0
RECONNECT_PROMPT = "Reconnecting camera - control paused"


@dataclass(frozen=True)
class CameraImage:
    id: int
    frame: np.ndarray
    at: float
    fps: float | None


@dataclass(frozen=True)
class CameraPacket:
    frame: CameraImage
    result: GestureFrame
    fps: float | None = None


@dataclass(frozen=True)
class CameraView:
    mode: InputMode
    enabled: bool
    state: RobotState
    job: str
    decision: CameraDecision
    lanes: tuple[ConveyorLane, ConveyorLane] | None = None
    input_box: Point | None = None
    output_box: Point | None = None
    delivered: int = 0
    path: tuple[Point, ...] = ()
    cloud_message: str = ""


def control_view(control: GestureControl, decision: CameraDecision, cloud_message: str = "") -> CameraView:
    robot = control.robot
    belts = robot.belts
    return CameraView(control.mode, control.enabled, robot.state, control.job.label, decision,
                      robot.workshop.lanes, belts.input_position if belts else None,
                      belts.output_position if belts else None, belts.delivered if belts else 0,
                      tuple(robot.path[-256:]), cloud_message)


def observe_rate(samples: deque[float], now: float) -> float | None:
    samples.append(now)
    while len(samples) > 2 and now - samples[0] > 1.0:
        samples.popleft()
    elapsed = now - samples[0]
    return (len(samples) - 1) / elapsed if elapsed > 0 else None


class CameraPipeline:
    def __init__(self, robot: RobotController, mode: InputMode, recording: Path | None,
                 camera_args: Namespace | None = None, *, focused: bool = True, mobius=None) -> None:
        self.control = GestureControl(robot, mode, recording)
        self.camera_args = camera_args if camera_args is not None else parse_args([])
        self.focused = focused
        self.mobius = mobius
        self.view = self._view(CameraDecision(None, START_PROMPT))
        self.image: CameraImage | None = None
        self.packet: CameraPacket | None = None
        self.error: Exception | None = None
        self.reconnecting = False
        self._camera_generation = 0
        self._wake = Condition()
        self._stopped = Event()
        self._actions: SimpleQueue[str] = SimpleQueue()
        self._workers = (Thread(target=self._capture, name="camera-frames", daemon=True),
                         Thread(target=self._recognize, name="camera-inference", daemon=True),
                         Thread(target=self._drive, name="minecraft-control", daemon=True))

    def __enter__(self):
        for worker in self._workers:
            worker.start()
        return self

    def __exit__(self, *args):
        self._stopped.set()
        with self._wake:
            self._wake.notify_all()
        for worker in reversed(self._workers):
            worker.join()

    def post(self, action: str) -> None:
        self._actions.put(action)
        with self._wake:
            self._wake.notify_all()

    def _fail(self, error: Exception) -> None:
        if self.error is None:
            self.error = error
        self._stopped.set()
        with self._wake:
            self._wake.notify_all()

    def _capture(self) -> None:
        try:
            args = self.camera_args
            args.latest_frame_only = True
            total_frames = 0
            while not self._stopped.is_set():
                try:
                    with open_camera_capture(args) as (capture, label):
                        samples: deque[float] = deque()
                        sample_start = None
                        for frame_id, _, image in camera_images(args, capture, label):
                            if self._stopped.is_set():
                                return
                            total_frames += 1
                            now = monotonic()
                            fps = observe_rate(samples, now)
                            if frame_id == 30:
                                sample_start = now
                            elif frame_id == 120 and sample_start is not None and now > sample_start:
                                print(f"Camera acquisition: {90 / (now - sample_start):.1f} FPS after warmup", flush=True)
                            with self._wake:
                                self.reconnecting = False
                                self.image = CameraImage(total_frames, image, now, fps)
                                self._wake.notify_all()
                    return
                except CameraCaptureError as exc:
                    if not total_frames:
                        raise
                    with self._wake:
                        if not self.reconnecting:
                            print(f"Camera input interrupted: {exc}", flush=True)
                            self._actions.put("camera_lost")
                        self.reconnecting = True
                        self._camera_generation += 1
                        self.image = self.packet = None
                        self._wake.notify_all()
                    self._stopped.wait(RECONNECT_DELAY_S)
        except Exception as exc:
            self._fail(exc)

    def _recognize(self) -> None:
        try:
            args = self.camera_args
            previous = None
            samples: deque[float] = deque()
            with GestureModel(args.model, args.confidence) as model:
                while not self._stopped.is_set():
                    with self._wake:
                        self._wake.wait_for(lambda: self._stopped.is_set()
                                            or (self.image is not None and self.image is not previous))
                        if self._stopped.is_set():
                            break
                        previous = self.image
                        generation = self._camera_generation
                    result = model.recognize_bgr(previous.frame)
                    fps = observe_rate(samples, monotonic())
                    with self._wake:
                        if generation != self._camera_generation:
                            samples.clear()
                            continue
                        self.packet = CameraPacket(previous, replace(result, timestamp_ms=round(previous.at * 1000)), fps)
                        self._wake.notify_all()
        except Exception as exc:
            self._fail(exc)

    def _view(self, decision: CameraDecision) -> CameraView:
        return control_view(self.control, decision, self.mobius.message if self.mobius else "")

    def attach_mobius(self, resources, api) -> None:
        from .mobius_jobs import WorkshopMobius

        self.mobius = resources.enter_context(WorkshopMobius(api, self.control, "camera"))

    def _drive(self) -> None:
        control = self.control
        status_chat = RobotStatusChat(control)
        seen = 0
        stale = False
        try:
            while not self._stopped.is_set():
                while not self._actions.empty():
                    action = self._actions.get()
                    if action == "start" and self.focused and not self.reconnecting:
                        control.set_enabled(not control.enabled)
                    elif action == "focus":
                        self.focused = True
                    elif action == "blur":
                        self.focused = False
                        control.set_enabled(False)
                    elif action == "camera_lost":
                        control.set_enabled(False)
                    elif action == "reset":
                        control.reset()
                    elif action == "clear":
                        control.clear_path()
                    elif action == "play":
                        self.view = self._view(CameraDecision(None, control.start_saved()))
                    elif action == "cloud" and self.mobius:
                        self.mobius.request_load()
                    elif action == "upload" and self.mobius:
                        self.mobius.save()
                    if action not in ("play", "cloud", "upload"):
                        prompt = "Ready" if control.enabled else START_PROMPT
                        self.view = self._view(CameraDecision(None, RECONNECT_PROMPT if self.reconnecting else prompt))
                packet = self.packet
                fresh = packet is not None and monotonic() - packet.frame.at <= control.motion.max_gap_s
                if fresh and packet.frame.id != seen:
                    seen = packet.frame.id
                    stale = False
                    if self.focused:
                        height, width = packet.frame.frame.shape[:2]
                        self.view = self._view(control.update(packet.result, (width, height)))
                elif not fresh and not stale:
                    stale = True
                    control._stop_motion()
                    control.job.pause()
                    control.last_frame = None
                    prompt = RECONNECT_PROMPT if self.reconnecting else "Waiting for a fresh camera frame"
                    self.view = self._view(CameraDecision(None, prompt))
                status_chat.update(monotonic())
                if self.mobius:
                    self.mobius.tick(fresh and not self.reconnecting)
                    if self.view.cloud_message != self.mobius.message or self.view.job != control.job.label:
                        self.view = self._view(self.view.decision)
                with self._wake:
                    self._wake.wait_for(lambda: (self._stopped.is_set() or not self._actions.empty()
                                                 or (self.packet is not None and self.packet is not packet)),
                                        timeout=.025)
        except Exception as exc:
            self._fail(exc)
        finally:
            try:
                control.set_enabled(False)
                if self.mobius:
                    self.mobius.event("control_closed")
            except Exception as exc:
                self._fail(exc)
