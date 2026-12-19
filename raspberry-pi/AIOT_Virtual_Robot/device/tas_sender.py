"""Publish sampled camera gestures to the existing local nCube TCP TAS."""

from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import sys
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from threading import Event, Lock, Thread
from uuid import uuid4

import cv2

from .gesture_recognition import (
    CSV_FIELDS, GestureFrame, camera_parser, draw_overlay, open_camera_frames, open_csv_log,
    parse_args, write_csv_row,
)
from .gesture_wire import IDENTIFIER, MAX_SAMPLE_BYTES, GestureSample

CONTAINER = "telemetry"
DELIMITER = b"<EOF>"
MAX_ACK_BYTES = 1024
WINDOW = "AIoT TAS sender"


class TASProtocolError(RuntimeError):
    """The request may have reached Mobius, but the socket did not confirm it."""


class TASConnection:
    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.address = (host, port)
        self.timeout = timeout
        self.socket: socket.socket | None = None
        self.buffer = bytearray()

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        self.buffer.clear()

    def store(self, content: str) -> int:
        if len(content.encode("utf-8")) > MAX_SAMPLE_BYTES:
            raise ValueError("Gesture payload too large")
        # Keep the delimiter exclusive to framing, including in category strings.
        envelope = json.dumps({"ctname": CONTAINER, "con": content}, separators=(",", ":"))
        payload = envelope.replace("<", r"\u003c").encode("utf-8") + DELIMITER
        if self.socket is None:
            self.socket = socket.create_connection(self.address, timeout=self.timeout)
        deadline = time.monotonic() + self.timeout
        self.socket.settimeout(self.timeout)
        self.socket.sendall(payload)
        while DELIMITER not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for the TAS response")
            self.socket.settimeout(remaining)
            chunk = self.socket.recv(MAX_ACK_BYTES + len(DELIMITER) - len(self.buffer))
            if not chunk:
                raise TASProtocolError("TAS closed before sending a complete acknowledgement")
            self.buffer.extend(chunk)
            if len(self.buffer) >= MAX_ACK_BYTES + len(DELIMITER) and DELIMITER not in self.buffer:
                raise TASProtocolError("TAS acknowledgement too large")
        raw, _, trailing = self.buffer.partition(DELIMITER)
        if not raw or len(raw) > MAX_ACK_BYTES or trailing:
            raise TASProtocolError("Unexpected TAS acknowledgement framing")
        self.buffer.clear()
        try:
            ack = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError) as error:
            raise TASProtocolError("Malformed TAS acknowledgement") from error
        if not isinstance(ack, dict) or ack.get("ctname") != CONTAINER:
            raise TASProtocolError("TAS acknowledgement has an unexpected container")
        status = ack.get("con")
        if type(status) is int and 1000 <= status <= 9999:
            return status
        if isinstance(status, str) and len(status) == 4 and status.isascii() and status.isdecimal():
            return int(status)
        raise TASProtocolError("TAS acknowledgement is missing a numeric response code")


@dataclass
class SendMetrics:
    sampled: int = 0
    replaced: int = 0
    stale: int = 0
    attempted: int = 0
    stored: int = 0
    rejected: int = 0
    timeouts: int = 0
    transport_errors: int = 0
    invalid_payloads: int = 0
    pending_at_close: int = 0


def percentile(values, fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return round(ordered[max(0, math.ceil(len(ordered) * fraction) - 1)], 3)


class LatestSender:
    """At most one pending sample and one in-flight request. Each attempt gets its own seq."""

    def __init__(self, connection: TASConnection, device_id: str, rate: float, max_age: float) -> None:
        self.connection = connection
        self.device_id = device_id
        self.session_id = uuid4().hex
        self.rate, self.max_age = rate, max_age
        self.metrics = SendMetrics()
        self.rtt_ms = deque(maxlen=4096)
        self._pending: tuple[GestureFrame, int, int, bool, float] | None = None
        self._stop = Event()
        self._lock = Lock()
        self._worker = Thread(target=self._run, name="gesture-tas")

    def __enter__(self) -> LatestSender:
        self._worker.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._worker.join()
        with self._lock:
            self.metrics.pending_at_close = int(self._pending is not None)
            self._pending = None

    def submit(self, frame: GestureFrame, width: int, height: int, mirrored: bool) -> None:
        with self._lock:
            self.metrics.sampled += 1
            if self._pending is not None:
                self.metrics.replaced += 1
            self._pending = frame, width, height, mirrored, time.monotonic()

    def _run(self) -> None:
        interval = 1 / self.rate
        retry_delay = interval
        wait = interval
        try:
            while not self._stop.wait(wait):
                started = time.monotonic()
                wait = interval
                with self._lock:
                    pending = self._pending
                    self._pending = None
                if pending is None:
                    continue
                frame, width, height, mirrored, queued_at = pending
                if started - queued_at > self.max_age:
                    self.metrics.stale += 1
                    continue
                sequence = self.metrics.attempted + 1
                sample = GestureSample(self.device_id, self.session_id, sequence, frame, width, height, mirrored)
                try:
                    content = sample.to_json()
                    if len(content) > MAX_SAMPLE_BYTES:
                        raise ValueError("Gesture payload too large")
                except ValueError as error:
                    self.metrics.invalid_payloads += 1
                    print(f"TAS sample skipped: {error}", file=sys.stderr, flush=True)
                    continue
                self.metrics.attempted = sequence
                try:
                    status = self.connection.store(content)
                except (OSError, TASProtocolError) as error:
                    if isinstance(error, TimeoutError):
                        self.metrics.timeouts += 1
                    else:
                        self.metrics.transport_errors += 1
                    self.connection.close()
                    wait = retry_delay
                    retry_delay = max(interval, min(2.0, retry_delay * 2))
                    print(f"TAS attempt {sequence} unconfirmed: {error}", file=sys.stderr, flush=True)
                    continue
                self.rtt_ms.append((time.monotonic() - started) * 1000)
                if status == 2001:
                    self.metrics.stored += 1
                else:
                    self.metrics.rejected += 1
                    print(f"TAS attempt {sequence} returned RSC {status}", file=sys.stderr, flush=True)
                retry_delay = interval
                wait = max(0., interval - (time.monotonic() - started))
        finally:
            self.connection.close()


def run(args: argparse.Namespace) -> dict:
    args.latest_frame_only = True
    sender = LatestSender(TASConnection(args.tas_host, args.tas_port, args.timeout),
                          args.device_id, args.send_hz, args.max_sample_age)
    inference_ms = deque(maxlen=4096)
    frames_count = 0
    started = time.monotonic()
    capture_seconds = 0.0
    try:
        with ExitStack() as resources:
            frames = resources.enter_context(open_camera_frames(args))
            resources.enter_context(sender)
            writer = None
            if args.log:
                log = resources.enter_context(open_csv_log(args.log_dir))
                writer = csv.writer(log)
                writer.writerow(CSV_FIELDS)
                print(f"CSV: {log.name}", flush=True)
            if args.display:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                resources.callback(cv2.destroyWindow, WINDOW)
            print(f"TAS device={sender.device_id} session={sender.session_id} send_hz={args.send_hz:g}", flush=True)
            capture_started = time.monotonic()
            try:
                for frame_id, captured_at, image, frame, fps in frames:
                    frames_count += 1
                    inference_ms.append(frame.inference_ms)
                    height, width = image.shape[:2]
                    sender.submit(frame, width, height, args.mirror)
                    if writer is not None:
                        write_csv_row(writer, captured_at, frame_id, frame, fps)
                    if args.display:
                        draw_overlay(image, frame, fps)
                        cv2.imshow(WINDOW, image)
                        if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                            break
                    if args.duration and time.monotonic() - capture_started >= args.duration:
                        break
            finally:
                capture_seconds = time.monotonic() - capture_started
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    elapsed = time.monotonic() - started
    return {
        **asdict(sender.metrics), "device_id": sender.device_id, "session_id": sender.session_id,
        "requested_hz": args.send_hz, "seconds": round(elapsed, 3), "camera_frames": frames_count,
        "camera_fps": round(frames_count / capture_seconds, 3) if capture_seconds else 0,
        "inference_ms_p50": percentile(inference_ms, .50), "inference_ms_p95": percentile(inference_ms, .95),
        "stored_per_second": round(sender.metrics.stored / capture_seconds, 3) if capture_seconds else 0,
        "tas_rtt_ms_p50": percentile(sender.rtt_ms, .50), "tas_rtt_ms_p95": percentile(sender.rtt_ms, .95),
    }


def main(argv: list[str] | None = None) -> int:
    parser = camera_parser("Send gesture frames to nCube's TCP TAS through a latest-only worker.")
    parser.set_defaults(backend="v4l2", display=False)
    parser.add_argument("--device-id", default="pi5")
    parser.add_argument("--tas-host", default="127.0.0.1")
    parser.add_argument("--tas-port", type=int, default=3105)
    parser.add_argument("--send-hz", type=float, default=10.)
    parser.add_argument("--timeout", type=float, default=.75, help="TCP connect and per-request response deadline (s)")
    parser.add_argument("--max-sample-age", type=float, default=.25, help="Maximum local pending sample age (s)")
    parser.add_argument("--duration", type=float, help="Stop capture after this many seconds")
    args = parse_args(argv, parser)
    if not IDENTIFIER.fullmatch(args.device_id) or not 1 <= args.tas_port <= 65535:
        parser.error("Invalid device ID or TCP port")
    for name, limit in (("send_hz", 60), ("timeout", 10), ("max_sample_age", 10), ("duration", math.inf)):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or not 0 < value <= limit):
            parser.error(f"Invalid --{name.replace('_', '-')}")
    try:
        report = run(args)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print("TAS_METRICS " + json.dumps(report), flush=True)
    return 0 if report["stored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
