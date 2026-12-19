"""Derive a MOVE decision from one ordered stream of raw gesture frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gesture_recognition import GestureFrame, Landmark


@dataclass(frozen=True)
class MoveSettings:
    start_confidence: float = 0.7
    hold_confidence: float = 0.5
    grace_ms: int = 75

    def __post_init__(self) -> None:
        if not 0 <= self.hold_confidence <= self.start_confidence <= 1:
            raise ValueError("MOVE thresholds must satisfy 0 <= hold <= start <= 1.")
        if not 0 <= self.grace_ms <= 150:
            raise ValueError("MOVE grace must be between 0 and 150 ms.")


@dataclass(frozen=True)
class MoveDecision:
    command: str | None = None
    coordinate: Landmark | None = None


BASELINE_SETTINGS = MoveSettings(grace_ms=0)


def usable_tip(frame: GestureFrame) -> Landmark | None:
    tip = frame.index_tip
    if tip is not None and 0 <= tip.x <= 1 and 0 <= tip.y <= 1:
        return tip
    return None


class MoveStabilizer:
    """Keep MOVE eligible through a brief uncertain frame without emitting it."""

    def __init__(self, settings: MoveSettings = MoveSettings()) -> None:
        self.settings = settings
        self._previous_ms: int | None = None
        self.reset()

    def reset(self) -> None:
        self._last_valid_ms: int | None = None
        self._interrupted = False

    def update(self, frame: GestureFrame) -> MoveDecision:
        now = frame.timestamp_ms
        if self._previous_ms is not None and now <= self._previous_ms:
            raise ValueError("MOVE requires strictly increasing frame timestamps.")
        self._previous_ms = now

        if not frame.hand_detected:
            self.reset()
            return MoveDecision()
        if frame.gesture not in ("Pointing_Up", "None", "Unknown", None, ""):
            self.reset()
            return MoveDecision(frame.command)
        tip = usable_tip(frame)
        if tip is None:
            self.reset()
            return MoveDecision()

        last_valid = self._last_valid_ms
        expired = last_valid is not None and now - last_valid > self.settings.grace_ms
        if self._interrupted and expired:
            self.reset()
        threshold = self.settings.start_confidence if self._last_valid_ms is None else self.settings.hold_confidence
        if frame.gesture == "Pointing_Up" and frame.confidence is not None and frame.confidence >= threshold:
            self._last_valid_ms = now
            self._interrupted = False
            return MoveDecision("MOVE", tip)

        if last_valid is not None:
            if expired or self.settings.grace_ms == 0:
                self.reset()
            else:
                self._interrupted = True
        return MoveDecision()
