"""Read latest oneM2M telemetry as a single-use GestureFrame input for STEP 7."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable
from urllib.parse import urlsplit
from uuid import uuid4

from .gesture_wire import IDENTIFIER, GestureSample, decode_sample

DEFAULT_URL = "http://127.0.0.1:7579/Mobius/aiot_virtual_robot/telemetry/la"
MAX_RESPONSE_BYTES = 64 * 1024


class MobiusReadError(RuntimeError):
    """A latest-CIN query could not establish a usable response."""


@dataclass(frozen=True)
class LatestCIN:
    resource_id: str
    content: str | dict
    created: datetime
    age_lower_bound: float | None = None


class MobiusReader:
    def __init__(self, url: str, origin: str, timeout: float = .5) -> None:
        parsed = urlsplit(url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
                or parsed.fragment or not parsed.path.endswith(("/la", "/latest"))):
            raise ValueError("Specify an HTTP(S) latest-CIN URL without credentials or fragments")
        if not origin or not origin.isascii() or any(not 32 < ord(c) < 127 for c in origin):
            raise ValueError("Supply a valid oneM2M Origin")
        self.url, self.origin, self.timeout = parsed, origin, timeout

    def read(self) -> LatestCIN | None:
        connection_type = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        target = self.url.path
        if self.url.query:
            target += "?" + self.url.query
        connection = connection_type(self.url.hostname, self.url.port, timeout=self.timeout)
        try:
            connection.request("GET", target, headers={
                "Accept": "application/json", "X-M2M-Origin": self.origin, "X-M2M-RI": uuid4().hex,
                "X-M2M-RVI": "2a", "Cache-Control": "no-cache",
            })
            response = connection.getresponse()
            code = response.getheader("X-M2M-RSC")
            if response.status == 404 and code == "4004":
                return None
            if response.status != 200 or code not in (None, "2000"):
                raise MobiusReadError(f"HTTP {response.status}, oneM2M RSC {code or 'missing'}")
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise MobiusReadError("Latest CIN response too large")
            cin = json.loads(body)["m2m:cin"]
            resource_id = cin["ri"]
            if not isinstance(resource_id, str) or not 1 <= len(resource_id) <= 256:
                raise ValueError("Invalid CIN resource ID")
            created = datetime.strptime(cin["ct"], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            server_date = response.getheader("Date")
            age = None
            if server_date:
                # Both timestamps come from Mobius and only have whole-second precision.
                age = max(0., (parsedate_to_datetime(server_date) - created).total_seconds() - 1.)
            return LatestCIN(resource_id, cin["con"], created, age)
        except (http.client.HTTPException, OSError, TypeError, KeyError, ValueError, RecursionError) as error:
            raise MobiusReadError(f"Latest CIN read failed ({type(error).__name__})") from error
        finally:
            connection.close()


@dataclass(frozen=True)
class GestureReceipt:
    sample: GestureSample
    cin_id: str
    received_at: float
    poll_rtt_ms: float


@dataclass
class ReceiveMetrics:
    polls: int = 0
    received: int = 0
    baselines: int = 0
    empty: int = 0
    duplicate_cins: int = 0
    duplicate_frames: int = 0
    out_of_order: int = 0
    missing_sequences: int = 0
    retired_sessions: int = 0
    other_devices: int = 0
    malformed: int = 0
    stale: int = 0
    errors: int = 0
    expired: int = 0


class MobiusInput:
    """A single polling owner can hand each new receipt to the controller once."""

    def __init__(self, read: Callable[[], LatestCIN | None], device_id: str,
                 freshness: float = .35, clock: Callable[[], float] = time.monotonic) -> None:
        self.read = read
        self.device_id = device_id
        self.freshness = freshness
        self.clock = clock
        self.metrics = ReceiveMetrics()
        self.poll_ms = deque(maxlen=4096)
        self.last_error: str | None = None
        self.last_invalidation: str | None = None
        self._baseline = True
        self._active: GestureReceipt | None = None
        self._recent_cins = deque(maxlen=256)
        self._watermark: GestureSample | None = None
        self._retired: set[str] = set()
        self._last_created: datetime | None = None
        self._anchor = (0., 0)
        self._minimum_skew = 0.

    def fresh(self) -> GestureReceipt | None:
        """For watchdog checks only. Repeated calls do not supply new inputs."""
        active = self._active
        if active is not None and self.clock() - active.received_at < self.freshness:
            return active
        return None

    def _check_expiry(self) -> None:
        if self._active is not None and self.fresh() is None:
            self.metrics.expired += 1
            self._invalidate("watchdog")

    def _invalidate(self, reason: str) -> None:
        self._active = None
        self._baseline = True
        self.last_invalidation = reason

    def poll(self) -> GestureReceipt | None:
        """Perform one GET. Return each accepted CIN once, including explicit no-hand input."""
        self._check_expiry()
        start = self.clock()
        self.metrics.polls += 1
        try:
            cin = self.read()
        except MobiusReadError as error:
            self._check_expiry()
            self.metrics.errors += 1
            self.last_error = str(error)
            self._invalidate("http_error")
            return None
        now = self.clock()
        self._check_expiry()
        self.last_error = None
        rtt = (now - start) * 1000
        self.poll_ms.append(rtt)
        if rtt >= self.freshness * 1000:
            self.metrics.stale += 1
            self._invalidate("http_deadline")
            return None
        if cin is None:
            # An empty latest response is not fresh input. Leave the age gate in charge.
            self.metrics.empty += 1
            return None
        baseline = self._baseline
        self._baseline = False
        if baseline:
            self.metrics.baselines += 1
        if cin.resource_id in self._recent_cins:
            self.metrics.duplicate_cins += 1
            return None
        self._recent_cins.append(cin.resource_id)
        if (self._last_created is not None and cin.created < self._last_created
                or cin.age_lower_bound is not None and cin.age_lower_bound >= self.freshness):
            self.metrics.stale += 1
            return None
        try:
            sample = decode_sample(cin.content)
        except (ValueError, RecursionError):
            self.metrics.malformed += 1
            return None
        if sample.device_id != self.device_id:
            self.metrics.other_devices += 1
            return None
        if sample.session_id in self._retired:
            self.metrics.retired_sessions += 1
            return None
        previous = self._watermark
        capture_ms = sample.frame.timestamp_ms
        if previous is None or previous.session_id != sample.session_id:
            if previous is not None:
                self._retired.add(previous.session_id)
            self._active = None
            self._anchor = now, capture_ms
            self._minimum_skew = 0.
        else:
            if sample.seq == previous.seq:
                self.metrics.duplicate_frames += 1
                return None
            if sample.seq < previous.seq or capture_ms <= previous.frame.timestamp_ms:
                self.metrics.out_of_order += 1
                return None
            self.metrics.missing_sequences += sample.seq - previous.seq - 1
        self._watermark = sample
        self._last_created = cin.created
        # Compare elapsed intervals on each device, never cross-device clock readings.
        first_seen, first_capture = self._anchor
        skew = (now - first_seen) - (capture_ms - first_capture) / 1000
        self._minimum_skew = min(self._minimum_skew, skew)
        if skew - self._minimum_skew >= self.freshness:
            self.metrics.stale += 1
            self._invalidate("capture_backlog")
            return None
        if baseline:
            return None
        receipt = GestureReceipt(sample, cin.resource_id, now, rtt)
        self._active = receipt
        self.last_invalidation = None
        self.metrics.received += 1
        return receipt


def _percentile(values, fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return round(ordered[max(0, math.ceil(len(ordered) * fraction) - 1)], 3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read new Mobius gesture frames and report sequence/transport metrics.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--origin", default=os.environ.get("MOBIUS_ORIGIN"))
    parser.add_argument("--device-id", default="pi5")
    parser.add_argument("--poll-hz", type=float, default=20.)
    parser.add_argument("--timeout", type=float, default=.5, help="HTTP socket timeout in seconds")
    parser.add_argument("--freshness", type=float, default=.35, help="Seconds before input expires")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--quiet", action="store_true", help="Only print transport changes and final metrics")
    args = parser.parse_args(argv)
    for name, limit in (("poll_hz", 60), ("timeout", 10), ("freshness", 10), ("duration", math.inf)):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or not 0 < value <= limit):
            parser.error(f"Invalid --{name.replace('_', '-')}")
    if not args.origin or not IDENTIFIER.fullmatch(args.device_id):
        parser.error("Supply --origin (or MOBIUS_ORIGIN) and a valid device ID")
    try:
        reader = MobiusReader(args.url, args.origin, args.timeout)
    except ValueError as error:
        parser.error(str(error))
    inputs = MobiusInput(reader.read, args.device_id, args.freshness)
    started = time.monotonic()
    previously_live = False
    previous_error = None
    try:
        while args.duration is None or time.monotonic() - started < args.duration:
            cycle = time.monotonic()
            receipt = inputs.poll()
            if receipt is not None and not args.quiet:
                sample = receipt.sample
                print(json.dumps({
                    "cin_id": receipt.cin_id, "session_id": sample.session_id, "seq": sample.seq,
                    "hand_detected": sample.frame.hand_detected, "gesture": sample.frame.gesture,
                    "command": sample.frame.command, "size": sample.size, "poll_rtt_ms": round(receipt.poll_rtt_ms, 3),
                }), flush=True)
            live = inputs.fresh() is not None
            if previously_live and not live:
                print("Mobius input invalidated", flush=True)
            previously_live = live
            if inputs.last_error and inputs.last_error != previous_error:
                print(inputs.last_error, file=sys.stderr, flush=True)
            previous_error = inputs.last_error
            delay = max(0., 1 / args.poll_hz - (time.monotonic() - cycle))
            if args.duration is not None:
                delay = min(delay, max(0., args.duration - (time.monotonic() - started)))
            time.sleep(delay)
    except KeyboardInterrupt:
        pass
    duration = time.monotonic() - started
    report = {
        **asdict(inputs.metrics), "seconds": round(duration, 3), "requested_poll_hz": args.poll_hz,
        "received_per_second": round(inputs.metrics.received / duration, 3),
        "http_rtt_ms_p50": _percentile(inputs.poll_ms, .50), "http_rtt_ms_p95": _percentile(inputs.poll_ms, .95),
    }
    print("MOBIUS_METRICS " + json.dumps(report), flush=True)
    return 0 if inputs.poll_ms else 1


if __name__ == "__main__":
    raise SystemExit(main())
