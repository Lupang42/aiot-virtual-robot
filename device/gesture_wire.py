"""Versioned numeric hand input shared by the TAS sender and Mobius reader."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from .gesture_recognition import COMMANDS, LANDMARK_COUNT, GestureFrame, GestureStatus, Landmark

SCHEMA_VERSION = 1
MAX_SAMPLE_BYTES = 8192
IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")


@dataclass(frozen=True)
class GestureSample:
    device_id: str
    session_id: str
    seq: int
    frame: GestureFrame
    width: int
    height: int
    mirrored: bool

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def to_json(self) -> str:
        frame = self.frame
        content = {
            "v": SCHEMA_VERSION, "device_id": self.device_id, "session_id": self.session_id, "seq": self.seq,
            "capture_ms": frame.timestamp_ms, "width": self.width, "height": self.height,
            "mirrored": self.mirrored, "hand_detected": frame.hand_detected, "status": frame.status.value,
            "gesture": frame.gesture, "confidence": frame.confidence, "command": frame.command,
            "handedness": frame.handedness, "inference_ms": frame.inference_ms,
            "landmarks": [[p.x, p.y, p.z] for p in frame.landmarks],
            "world_landmarks": [[p.x, p.y, p.z] for p in frame.world_landmarks],
        }
        return json.dumps(content, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key}")
        result[key] = value
    return result


def _integer(value: object, minimum: int, maximum: int, name: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Invalid {name}")
    return value


def _number(value: object, minimum: float, maximum: float, name: str) -> float:
    if type(value) not in (int, float) or not minimum <= value <= maximum or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    return float(value)


def _landmarks(value: object, name: str) -> tuple[Landmark, ...]:
    if not isinstance(value, list) or len(value) not in (0, LANDMARK_COUNT):
        raise ValueError(f"{name} must contain zero or 21 points")
    for point in value:
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError(f"Invalid point in {name}")
    # Image points can extend outside the frame. Keep them for the existing geometry checks.
    return tuple(Landmark(*(_number(coord, -1000, 1000, name) for coord in point)) for point in value)


def _label(value: object, name: str) -> str | None:
    if value is not None and (not isinstance(value, str) or len(value) > 64):
        raise ValueError(f"Invalid {name}")
    return value


def decode_sample(con: str | dict) -> GestureSample:
    """Decode one CIN con string or the same JSON object from Mobius."""
    if isinstance(con, str):
        if len(con.encode("utf-8")) > MAX_SAMPLE_BYTES:
            raise ValueError("Gesture payload too large")
        con = json.loads(con, object_pairs_hook=_unique_fields)
    if not isinstance(con, dict):
        raise ValueError("Gesture payload must be a JSON object")
    if type(con.get("v")) is not int or con["v"] != SCHEMA_VERSION:
        raise ValueError("Unsupported gesture schema version")
    try:
        device_id, session_id = con["device_id"], con["session_id"]
        if not all(isinstance(value, str) and IDENTIFIER.fullmatch(value) for value in (device_id, session_id)):
            raise ValueError("Invalid device or session ID")
        seq = _integer(con["seq"], 1, 2**53 - 1, "seq")
        capture_ms = _integer(con["capture_ms"], 0, 2**53 - 1, "capture_ms")
        width = _integer(con["width"], 1, 16384, "width")
        height = _integer(con["height"], 1, 16384, "height")
        mirrored, hand_detected = con["mirrored"], con["hand_detected"]
        if type(mirrored) is not bool or type(hand_detected) is not bool:
            raise ValueError("Invalid boolean field")
        status = GestureStatus(con["status"])
        landmarks = _landmarks(con["landmarks"], "landmarks")
        world = _landmarks(con["world_landmarks"], "world_landmarks")
        gesture = _label(con["gesture"], "gesture")
        handedness = _label(con["handedness"], "handedness")
        command = _label(con["command"], "command")
        confidence = con["confidence"]
        if confidence is not None:
            confidence = _number(confidence, 0, 1, "confidence")
        inference_ms = _number(con["inference_ms"], 0, 60000, "inference_ms")
    except (KeyError, TypeError) as error:
        raise ValueError("Incomplete or invalid gesture payload") from error
    if hand_detected != bool(landmarks) or hand_detected == (status is GestureStatus.NO_HAND):
        raise ValueError("Inconsistent hand detection status")
    if not hand_detected and (world or any(value is not None for value in (gesture, confidence, command, handedness))):
        raise ValueError("No-hand sample contains hand data")
    if status is GestureStatus.RECOGNIZED:
        if command is None or COMMANDS.get(gesture) != command or confidence is None:
            raise ValueError("Inconsistent recognized command")
    elif command is not None:
        raise ValueError("Unexpected command for unrecognized gesture")
    frame = GestureFrame(capture_ms, status, gesture, confidence, command, landmarks, inference_ms, world, handedness)
    return GestureSample(device_id, session_id, seq, frame, width, height, mirrored)
