"""Drive one existing Minecraft controller from STEP 6 Mobius receipts."""

from __future__ import annotations

import json
import sys
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from device.control_workspace import InputMode
from device.mobius_input import GestureReceipt, MobiusInput

from .gesture_control import START_PROMPT, CameraDecision, GestureControl
from .camera_pipeline import control_view, observe_rate
from .job_replay import RECORDING
from .robot_controller import RobotController
from .status_chat import RobotStatusChat

CONTROL_INTERVAL = 1 / 30
WAITING = "Waiting for fresh Mobius input (robot paused)"
RESUMING = "Input delayed - resumes with a fresh frame"


@dataclass(frozen=True)
class RemoteFeed:
    generation: int = 0
    receipt: GestureReceipt | None = None
    interruption: str | None = None
    rate: float | None = None


@dataclass
class Cadence:
    previous: float | None = None
    last_ms: float | None = None
    max_ms: float = 0.

    def mark(self, now: float) -> None:
        if self.previous is not None:
            self.last_ms = round((now - self.previous) * 1000, 1)
            self.max_ms = max(self.max_ms, self.last_ms)
        self.previous = now

    def summary(self) -> dict:
        return {"last_ms": self.last_ms, "max_ms": self.max_ms if self.last_ms is not None else None}


class RemotePoller:
    """One HTTP worker publishes only the latest receipt and a latched interruption generation."""

    def __init__(self, source: MobiusInput, hz: float, *, diagnostics: bool = False) -> None:
        self.source = source
        self.interval = 1 / hz
        self.feed = RemoteFeed()
        self.error: Exception | None = None
        self.poll_cadence = Cadence() if diagnostics else None
        self.arrival_cadence = Cadence() if diagnostics else None
        self._stop = Event()
        self._arrivals: deque[float] = deque()
        self._worker = Thread(target=self._run, name="mobius-telemetry", daemon=True)

    def __enter__(self) -> RemotePoller:
        self._worker.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        # GET owns no robot state. A slow network response must not hold the Minecraft shell open.
        self._worker.join(timeout=1)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                started = monotonic()
                if self.poll_cadence is not None:
                    self.poll_cadence.mark(started)
                self.poll_once()
                self._stop.wait(max(0., self.interval - (monotonic() - started)))
        except Exception as error:
            self.error = error

    def poll_once(self) -> None:
        receipt = self.source.poll()
        previous = self.feed
        if receipt is not None:
            if self.arrival_cadence is not None:
                self.arrival_cadence.mark(receipt.received_at)
            rate = observe_rate(self._arrivals, receipt.received_at)
            self.feed = RemoteFeed(previous.generation, receipt, previous.interruption, rate)
        elif previous.receipt is not None and self.source.fresh() is None:
            reason = self.source.last_invalidation or "watchdog"
            self.feed = RemoteFeed(previous.generation + 1, interruption=reason)
            self._arrivals.clear()


class RemoteDriver:
    """Apply each new frame once. Drive approved replay separately on the Windows clock."""

    def __init__(self, robot: RobotController, mode: InputMode, freshness: float,
                 recording: Path | None = RECORDING) -> None:
        self.control = GestureControl(robot, mode, recording, require_observed_release=True)
        self.freshness = freshness
        self.decision = CameraDecision(None, WAITING)
        self.live = False
        self.session: str | None = None
        self.sequence = 0
        self.generation = 0
        self.applied = 0
        self.controller_sequence_gaps = 0
        self.reason = "startup"
        self.interruptions: Counter[str] = Counter()
        self.capture_gap_ms: int | None = None
        self._command: str | None = None

    def _interrupt(self, reason: str) -> None:
        if self.live:
            self.interruptions[reason] += 1
        self.reason = reason
        self.control.suspend_input()
        self._command = None

    def tick(self, feed: RemoteFeed, now: float) -> None:
        receipt = feed.receipt
        age = now - receipt.received_at if receipt else float("inf")
        if age >= self.freshness:
            if self.live:
                self._interrupt((feed.interruption if receipt is None else None) or "watchdog")
                self.live = False
            self.generation = feed.generation
            self.decision = CameraDecision(None, RESUMING if self.control.enabled else WAITING)
            return

        sample = receipt.sample
        new_session = sample.session_id != self.session
        if new_session or feed.generation != self.generation:
            self._interrupt("new_session" if new_session else feed.interruption or "link_reset")
            if new_session:
                if self.session is not None:
                    self.control.job.stop_capture()
                self.session = sample.session_id
                self.sequence = 0
            self.generation = feed.generation
        self.live = True

        if sample.seq > self.sequence:
            previous_capture = self.control.last_frame
            consecutive = previous_capture is not None and sample.seq == self.sequence + 1
            if not new_session:
                self.controller_sequence_gaps += sample.seq - self.sequence - 1
            self.sequence = sample.seq
            self.applied += 1
            self.capture_gap_ms = (sample.frame.timestamp_ms - previous_capture
                                   if previous_capture is not None else None)
            was_enabled = self.control.enabled
            self.decision = self.control.update(sample.frame, sample.size, tick_replay=False,
                                                remote_contiguous=consecutive, control_time=now)
            if self.control.enabled != was_enabled:
                self.reason = "pinky_up" if self.control.enabled else "pinky_down"
            self._command = self.decision.command

        if self.control.enabled and self.control.job.replaying and self._command != "CANCEL":
            message = self.control.step_replay(round(now * 1000))
            self.decision = CameraDecision(self._command, message)
        elif self.control.enabled and self.control.mode == InputMode.PATH and self.decision.command == "MOVE":
            if age >= self.control.motion.max_gap_s:
                self.control.suspend_path()
                self.decision = CameraDecision(None, "Waiting for next index sample - stopped")
            else:
                self.decision = self.control.advance_path(now, self.decision)

    def key(self, key: str) -> None:
        if key in ("s", "q"):
            self.reason = "keyboard_pause" if key == "s" else "exit"
            self.control.set_enabled(False)
            self.decision = CameraDecision(None, START_PROMPT if self.live else WAITING)
        elif key == "r":
            self.control.reset()
        elif key == "c":
            self.control.clear_path()
        elif key == "start" and self.live:
            self.control.set_enabled(not self.control.enabled)
            self.reason = "keyboard_start" if self.control.enabled else "keyboard_pause"
        elif key == "p" and self.live:
            self.decision = CameraDecision(None, self.control.start_saved())


def _terminal_key() -> str:
    if sys.platform == "win32" and sys.stdin.isatty():
        import msvcrt

        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
    return ""


def _report_diagnostics(driver: RemoteDriver, poller: RemotePoller, loop: Cadence) -> None:
    arrival = poller.arrival_cadence
    last_arrival = arrival.previous
    feed = poller.feed
    sample = feed.receipt.sample if feed.receipt else None
    report = {
        "transport": asdict(poller.source.metrics),
        "latest_session": sample.session_id if sample else None,
        "latest_seq": sample.seq if sample else None,
        "applied": driver.applied, "applied_session": driver.session, "applied_seq": driver.sequence,
        "controller_sequence_gaps": driver.controller_sequence_gaps,
        "poll_gap": poller.poll_cadence.summary(), "arrival_gap": arrival.summary(),
        "control_loop_gap": loop.summary(), "capture_gap_ms": driver.capture_gap_ms,
        "input_age_ms": round((monotonic() - last_arrival) * 1000, 1) if last_arrival is not None else None,
        "interruptions": dict(driver.interruptions), "last_link_invalidation": feed.interruption,
        "link_fresh": driver.live,
        "pinky": driver.control.pinky_pose if driver.live else None,
        "pinky_hold_ms": driver.control.pinky_hold_ms,
        "state": "ACTIVE" if driver.control.enabled else "PAUSED", "reason": driver.reason,
        "decision": driver.decision.message,
    }
    print("MOBIUS_DIAG " + json.dumps(report), flush=True)


class RemoteSession:
    def __init__(self, driver: RemoteDriver, poller: RemotePoller, cloud, diagnostics: bool):
        self.driver, self.poller, self.cloud, self.diagnostics = driver, poller, cloud, diagnostics
        self.view = control_view(driver.control, driver.decision)
        self.actions = SimpleQueue()
        self.stop = Event()
        self.error: Exception | None = None
        self.thread = Thread(target=self._drive, name="minecraft-remote-control", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def _drive(self):
        driver, poller, cloud = self.driver, self.poller, self.cloud
        chat = RobotStatusChat(driver.control)
        last_state = last_error = None
        loop = Cadence()
        next_report = 0.
        try:
            while not self.stop.is_set():
                started = monotonic()
                if self.diagnostics:
                    loop.mark(started)
                if poller.error is not None:
                    raise RuntimeError("Mobius input worker stopped") from poller.error
                actions = []
                while True:
                    try:
                        actions.append(self.actions.get_nowait())
                    except Empty:
                        break
                for key in actions:
                    if key in ("s", "r", "c"):
                        driver.key(key)
                # Check freshness before processing explicit start or play requests.
                driver.tick(poller.feed, monotonic())
                if cloud:
                    cloud.tick(driver.live)
                for key in actions:
                    if key in ("start", "p"):
                        driver.key(key)
                    elif key == "m" and cloud:
                        cloud.request_load()
                    elif key == "u" and cloud:
                        cloud.save()
                chat.update(monotonic())
                self.view = control_view(driver.control, driver.decision, cloud.message if cloud else "")
                state = (driver.control.enabled, driver.decision.message)
                if state != last_state:
                    enabled, message = state
                    print(f"MOBIUS PATH {'ACTIVE' if enabled else 'PAUSED'} {message}", flush=True)
                    last_state = state
                error = poller.source.last_error
                if error and error != last_error:
                    print(f"Mobius GET: {error}", flush=True)
                last_error = error
                if self.diagnostics and started >= next_report:
                    _report_diagnostics(driver, poller, loop)
                    next_report = started + 1.
                self.stop.wait(max(0., CONTROL_INTERVAL - (monotonic() - started)))
        except Exception as error:
            self.error = error
        finally:
            try:
                driver.control.set_enabled(False)
                driver.control.robot.set_replay_path(())
                if cloud:
                    cloud.event("control_closed")
            except Exception as error:
                if self.error is None:
                    self.error = error


def run_remote_control(robot: RobotController, mode: InputMode, source: MobiusInput, poll_hz: float,
                       *, diagnostics: bool = False, mobius=None) -> None:
    import cv2

    from .camera_control import WAITING, WINDOW, preview_action, preview_window, render
    from .mobius_jobs import WorkshopMobius

    driver = RemoteDriver(robot, mode, source.freshness)
    print("Mobius Path paused. Pinky up starts; pinky down pauses. "
          "Keys: S pause, P local replay, M Mobius replay, U retry save, R reset, C clear, Q exit.", flush=True)
    try:
        with ExitStack() as stack:
            overlay = stack.enter_context(preview_window(docked=False))
            poller = stack.enter_context(RemotePoller(source, poll_hz, diagnostics=diagnostics))
            cloud = stack.enter_context(WorkshopMobius(mobius, driver.control, "pi")) if mobius else None
            session = stack.enter_context(RemoteSession(driver, poller, cloud, diagnostics))
            previous = None
            while True:
                if session.error is not None:
                    raise session.error
                terminal = _terminal_key()
                if terminal == "q":
                    break
                if terminal:
                    session.actions.put(terminal)
                if overlay:
                    opened, active = overlay.refresh()
                    if not opened:
                        break
                    actions = overlay.shortcuts(active)
                    if "close" in actions:
                        break
                    for action in actions:
                        session.actions.put({"play": "p", "cloud": "m", "upload": "u", "reset": "r"}.get(action, action))
                receipt = poller.feed.receipt
                fresh = receipt is not None and monotonic() - receipt.received_at < source.freshness
                sample = receipt.sample if fresh else None
                view = session.view
                current = sample, view
                if current != previous:
                    cv2.imshow(WINDOW, render(None, sample.frame if sample else WAITING,
                                              poller.feed.rate if sample else None, view, robot.s,
                                              remote_size=sample.size if sample else (640, 480)))
                    previous = current
                key = cv2.waitKey(8) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if not overlay and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 0:
                    break
                if action := preview_action(key):
                    session.actions.put({"play": "p", "cloud": "m", "upload": "u", "reset": "r",
                                         "clear": "c"}.get(action, action))
    except KeyboardInterrupt:
        pass
    except cv2.error as error:
        raise RuntimeError(f"OpenCV could not show Mobius control: {error}") from error
    finally:
        print("Mobius control closed. Robot paused.", flush=True)
