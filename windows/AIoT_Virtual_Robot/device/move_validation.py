"""Guide timed camera trials and log paired MOVE decisions from the same frames."""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .gesture_recognition import GestureFrame, camera_parser, open_csv_log, parse_args, run_with_error_handling
from .move_stabilization import MoveSettings, MoveStabilizer, usable_tip


GRACE_CANDIDATES_MS = (0, 75, 150)
GRACE_COLUMNS = tuple(f"grace_{ms}_command" for ms in GRACE_CANDIDATES_MS)
COMPARISON_FIELDS = (
    "timestamp", "frame_id", "timestamp_ms", "session_state", "trial_id", "segment", "segment_elapsed_ms",
    "expected_command", "expected_hand", "hand_detected", "raw_gesture", "raw_confidence",
    "baseline_command", "stabilized_command", "index_x", "index_y", "coordinate_valid", "input_coordinate_valid",
    "inference_ms", "fps", "comparison_ms", "baseline_confidence", "move_start_confidence",
    "move_hold_confidence", "move_grace_ms", *GRACE_COLUMNS,
)


@dataclass(frozen=True)
class Segment:
    name: str
    instruction: str
    duration_ms: int
    expected: str
    expected_hand: bool = True


@dataclass(frozen=True)
class Trial:
    title: str
    segments: tuple[Segment, ...]


def transition(title: str, cue: str, expected: str, hand: bool = True) -> Trial:
    return Trial(title, (
        Segment("move", "Point upward and move slowly.", 3000, "MOVE"),
        Segment("target", cue, 4000, expected, hand),
    ))


TRIALS = (
    Trial("Still index", (Segment("move", "Point upward and hold still.", 5000, "MOVE"),)),
    Trial("Left and right", (Segment("move", "Keep pointing up. Move left and right.", 5000, "MOVE"),)),
    Trial("Up and down", (Segment("move", "Keep pointing up. Move up and down.", 5000, "MOVE"),)),
    Trial("L-shaped motion", (Segment("move", "Keep pointing up. Move down, then right.", 6000, "MOVE"),)),
    Trial("Square motion", (Segment("move", "Keep pointing up. Move around a square.", 7000, "MOVE"),)),
    transition("Point to fist", "Now close your hand into a fist.", "PICK"),
    transition("Point to open palm", "Now open your palm toward the camera.", "PLACE"),
    transition("Point to thumb up", "Now show thumbs up.", "CONFIRM"),
    transition("Point to thumb down", "Now show thumbs down.", "CANCEL"),
    transition("Hand leaves the frame", "Now move your hand out of view and keep it out.", "NONE", hand=False),
    Trial("Unsupported poses", (
        Segment("move", "Point up before switching to the V sign.", 3000, "MOVE"),
        Segment("victory", "Now show a V sign. Extend index and middle.", 4000, "NONE"),
        Segment("other", "Now extend thumb, index and pinky only.", 4000, "NONE"),
    )),
)
PREP_MS = 4000
COMPLETED_DISPLAY_MS = 3000


@dataclass(frozen=True)
class Cue:
    state: str
    elapsed_ms: int
    remaining_ms: int | None
    trial_id: int | None = None
    segment: Segment | None = None


class TrialGuide:
    def __init__(self, auto_start_ms: int | None = None, trials: tuple[Trial, ...] = TRIALS) -> None:
        self.trials = trials
        self.auto_start_ms = auto_start_ms
        self._started_ms: int | None = None
        self._steps = [("ready", None, None)]
        for trial_id, trial in enumerate(trials, start=1):
            self._steps.append(("prep", trial_id, None))
            self._steps.extend(("trial", trial_id, segment) for segment in trial.segments)
        self._steps.append(("completed", None, None))
        self._step = 0

    def start(self, timestamp_ms: int) -> None:
        if self._step == 0:
            self._step = 1
            self._started_ms = timestamp_ms

    def cue(self, timestamp_ms: int) -> Cue:
        if self._started_ms is None:
            self._started_ms = timestamp_ms
        state, trial_id, segment = self._steps[self._step]
        duration_ms = {
            "ready": self.auto_start_ms, "prep": PREP_MS, "completed": COMPLETED_DISPLAY_MS,
        }.get(state) if segment is None else segment.duration_ms
        elapsed_ms = timestamp_ms - self._started_ms
        if state != "completed" and duration_ms is not None and elapsed_ms >= duration_ms:
            self._step += 1
            self._started_ms = timestamp_ms
            return self.cue(timestamp_ms)
        remaining_ms = None if duration_ms is None else max(0, duration_ms - elapsed_ms)
        return Cue(state, elapsed_ms, remaining_ms, trial_id, segment)


class MoveExperiment:
    def __init__(
        self, log_dir: Path, settings: MoveSettings, baseline_confidence: float, guide: TrialGuide,
    ) -> None:
        self.log_dir = log_dir
        self.settings = settings
        self.baseline_confidence = baseline_confidence
        self.guide = guide
        self.candidates = {
            ms: MoveStabilizer(MoveSettings(settings.start_confidence, settings.hold_confidence, ms))
            for ms in (*GRACE_CANDIDATES_MS, settings.grace_ms)
        }
        self._active_trial = None
        self.finished = False

    def __enter__(self) -> MoveExperiment:
        self._log = open_csv_log(self.log_dir, prefix="move_trials")
        try:
            self._writer = csv.writer(self._log)
            self._writer.writerow(COMPARISON_FIELDS)
        except Exception:
            self._log.close()
            raise
        print(f"MOVE comparison CSV: {self._log.name}", flush=True)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._log.close()

    def record(self, captured_at: datetime, frame_id: int, result: GestureFrame, fps: float | None) -> None:
        self._cue = self.guide.cue(result.timestamp_ms)
        segment = self._cue.segment
        if segment is not None and self._cue.trial_id != self._active_trial:
            self._active_trial = self._cue.trial_id
            for candidate in self.candidates.values():
                candidate.reset()

        started_ns = time.perf_counter_ns()
        decisions = {ms: candidate.update(result) for ms, candidate in self.candidates.items()}
        comparison_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        self._decision = decisions[self.settings.grace_ms]
        self._baseline = result.command
        tip = result.index_tip
        self._writer.writerow((
            captured_at.isoformat(timespec="milliseconds"), frame_id, result.timestamp_ms,
            self._cue.state, self._cue.trial_id, segment.name if segment else None, self._cue.elapsed_ms,
            segment.expected if segment else None, int(segment.expected_hand) if segment else None,
            int(result.hand_detected), result.gesture, result.confidence, result.command, self._decision.command,
            tip.x if tip else None, tip.y if tip else None, int(self._decision.coordinate is not None),
            int(usable_tip(result) is not None), result.inference_ms, fps, comparison_ms, self.baseline_confidence,
            self.settings.start_confidence, self.settings.hold_confidence, self.settings.grace_ms,
            *(decisions[ms].command for ms in GRACE_CANDIDATES_MS),
        ))
        self.finished = self._cue.state == "completed" and self._cue.remaining_ms == 0

    def handle_key(self, key: int, timestamp_ms: int) -> None:
        if key == ord(" "):
            self.guide.start(timestamp_ms)

    def draw(self, frame: np.ndarray) -> None:
        cue = self._cue
        timer = "" if cue.remaining_ms is None else f"  |  {math.ceil(cue.remaining_ms / 1000)}s"
        if cue.state == "ready":
            title, instruction = "MOVE validation", "Focus the window. SPACE to start. Q/Esc to stop."
        elif cue.state == "completed":
            title, instruction = "All trials recorded", "The window will close automatically."
        else:
            trial = self.guide.trials[cue.trial_id - 1]
            title = f"{cue.trial_id}/{len(self.guide.trials)}  {trial.title}"
            instruction = f"Get ready. {trial.segments[0].instruction}" if cue.state == "prep" else cue.segment.instruction
        comparison = (
            f"Baseline {self._baseline or '--'}  |  Stabilized {self._decision.command or '--'}"
            f"  |  MOVE coordinate {'valid' if self._decision.coordinate is not None else '--'}"
        )
        lines = (title + timer, instruction, comparison)
        height, width = frame.shape[:2]
        scale = min(width / 640, height / 480, 1.35)
        line_height = max(1, round(24 * scale))
        font = cv2.FONT_HERSHEY_SIMPLEX
        padding = max(1, round(10 * scale))
        font_scale = 0.53 * scale
        top = max(0, height - 4 * line_height)
        panel = frame[top:, :]
        cv2.convertScaleAbs(panel, dst=panel, alpha=0.23)
        for i, line in enumerate(lines, start=1):
            color = (70, 235, 255) if i == 2 else (245, 245, 245)
            cv2.putText(frame, line, (padding, top + i * line_height), font, font_scale, color, 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> int:
    parser = camera_parser("Guide laptop-camera trials for MOVE stabilization.")
    parser.add_argument("--move-start", type=float, default=0.7, help="confidence required to start MOVE")
    parser.add_argument("--move-hold", type=float, default=0.5, help="confidence required to keep MOVE")
    parser.add_argument("--move-grace-ms", type=int, default=75, help="primary grace period, from 0 to 150 ms")
    parser.add_argument("--auto-start-seconds", type=int, help="start automatically after this many seconds")
    args = parse_args(argv, parser)
    if not args.display:
        parser.error("Guided trials require a display.")
    if args.auto_start_seconds is not None and args.auto_start_seconds < 0:
        parser.error("--auto-start-seconds must be nonnegative.")
    try:
        settings = MoveSettings(args.move_start, args.move_hold, args.move_grace_ms)
    except ValueError as exc:
        parser.error(str(exc))
    auto_start_ms = None if args.auto_start_seconds is None else args.auto_start_seconds * 1000
    experiment = MoveExperiment(args.log_dir, settings, args.confidence, TrialGuide(auto_start_ms))
    return run_with_error_handling(args, experiment)


if __name__ == "__main__":
    raise SystemExit(main())
