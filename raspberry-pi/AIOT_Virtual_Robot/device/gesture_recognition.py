"""Recognize single-hand gestures from a camera or caller-supplied BGR frames."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import mediapipe as mp
import numpy as np

if __package__:
    from .move_stabilization import BASELINE_SETTINGS, MoveDecision, MoveSettings, MoveStabilizer
else:
    from move_stabilization import BASELINE_SETTINGS, MoveDecision, MoveSettings, MoveStabilizer

if TYPE_CHECKING:
    from .move_validation import MoveExperiment


DEVICE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = DEVICE_DIR / "models" / "gesture_recognizer.task"
DEFAULT_LOG_DIR = DEVICE_DIR.parent / "logs"
DEFAULT_CONFIDENCE = 0.7
WINDOW_NAME = "AIoT Virtual Robot - Gesture Recognition"
INDEX_TIP = 8
LANDMARK_COUNT = 21
COMMANDS = {
    "Pointing_Up": "MOVE",
    "Closed_Fist": "PICK",
    "Open_Palm": "PLACE",
    "Thumb_Up": "CONFIRM",
    "Thumb_Down": "CANCEL",
}
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)
CSV_FIELDS = (
    "timestamp", "frame_id", "hand_detected", "gesture", "confidence",
    "command", "index_x", "index_y", "index_z", "inference_ms", "fps",
)
CAMERA_BACKENDS = {
    "auto": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
}


class GestureStatus(str, Enum):
    RECOGNIZED = "Recognized"
    LOW_CONFIDENCE = "Low gesture confidence"
    UNSUPPORTED = "Unsupported gesture"
    UNCLASSIFIED = "Unclassified gesture"
    NO_HAND = "No hand"


class CameraCaptureError(RuntimeError):
    """The selected camera could not open or deliver a frame."""


@dataclass(frozen=True)
class Landmark:
    """MediaPipe image-space coordinates. z represents relative depth."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class GestureFrame:
    timestamp_ms: int
    status: GestureStatus
    gesture: str | None
    confidence: float | None
    command: str | None
    landmarks: tuple[Landmark, ...]
    inference_ms: float
    world_landmarks: tuple[Landmark, ...] = ()
    handedness: str | None = None

    @property
    def hand_detected(self) -> bool:
        return bool(self.landmarks)

    @property
    def index_tip(self) -> Landmark | None:
        return self.landmarks[INDEX_TIP] if len(self.landmarks) > INDEX_TIP else None


class MonotonicTimestamp:
    """Give each frame a strictly increasing millisecond timestamp."""

    def __init__(self) -> None:
        self._last_ms = -1

    def next_ms(self) -> int:
        clock_ms = time.monotonic_ns() // 1_000_000
        self._last_ms = max(clock_ms, self._last_ms + 1)
        return self._last_ms


def validate_confidence(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    return value


def interpret_result(
    result: mp.tasks.vision.GestureRecognizerResult,
    confidence_threshold: float,
    timestamp_ms: int,
    inference_ms: float,
) -> GestureFrame:
    if not result.hand_landmarks:
        return GestureFrame(timestamp_ms, GestureStatus.NO_HAND, None, None, None, (), inference_ms)

    landmarks = tuple(Landmark(point.x, point.y, point.z) for point in result.hand_landmarks[0])
    if len(landmarks) != LANDMARK_COUNT or any(
        not all(map(math.isfinite, (point.x, point.y, point.z))) for point in landmarks
    ):
        raise ValueError("Expected 21 finite hand landmarks from MediaPipe.")

    categories = result.gestures[0] if result.gestures else []
    category = max(categories, key=lambda entry: entry.score, default=None)
    gesture = category.category_name if category else None
    confidence = validate_confidence(category.score) if category else None
    command = None
    if not gesture or gesture in {"None", "Unknown"}:
        status = GestureStatus.UNCLASSIFIED
    elif gesture not in COMMANDS:
        status = GestureStatus.UNSUPPORTED
    elif confidence < confidence_threshold:
        status = GestureStatus.LOW_CONFIDENCE
    else:
        status = GestureStatus.RECOGNIZED
        command = COMMANDS[gesture]
    world_hands = getattr(result, "hand_world_landmarks", None)
    world = tuple(Landmark(point.x, point.y, point.z) for point in world_hands[0]) if world_hands else ()
    handedness = getattr(result, "handedness", None)
    hand = max(handedness[0], key=lambda entry: entry.score, default=None) if handedness else None
    return GestureFrame(
        timestamp_ms, status, gesture, confidence, command, landmarks, inference_ms,
        world, hand.category_name if hand else None,
    )


def resolve_model_path(model_path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Gesture model not found: {path}. See README.md for the download URL.")
    return path


class GestureModel:
    """One VIDEO recognizer per ordered stream. Input and landmarks use the same orientation."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE,
    ) -> None:
        self._threshold = validate_confidence(confidence_threshold)
        self._clock = MonotonicTimestamp()
        path = resolve_model_path(model_path)
        options = mp.tasks.vision.GestureRecognizerOptions(
            # pathlib reads the file without native model-path encoding restrictions.
            base_options=mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            canned_gestures_classifier_options=mp.tasks.components.processors.ClassifierOptions(
                score_threshold=0.0,
            ),
        )
        try:
            self._recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Could not initialize the MediaPipe model at {path}: {exc}") from exc

    def __enter__(self) -> GestureModel:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._recognizer.close()

    def recognize_bgr(self, frame: np.ndarray) -> GestureFrame:
        if (
            not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size
        ):
            raise ValueError("Expected a nonempty HxWx3 uint8 BGR frame.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = self._clock.next_ms()
        started_ns = time.perf_counter_ns()
        result = self._recognizer.recognize_for_video(image, timestamp_ms)
        inference_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        return interpret_result(result, self._threshold, timestamp_ms, inference_ms)


def write_csv_row(writer, timestamp: datetime, frame_id: int, result: GestureFrame, fps: float | None) -> None:
    tip = result.index_tip
    coordinates = (tip.x, tip.y, tip.z) if tip else (None, None, None)
    writer.writerow((
        timestamp.isoformat(timespec="milliseconds"), frame_id, int(result.hand_detected),
        result.gesture, result.confidence, result.command, *coordinates, result.inference_ms, fps,
    ))


def open_csv_log(log_dir: Path, prefix: str = "gestures"):
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=log_dir,
        prefix=f"{prefix}_{stamp}_", suffix=".csv", delete=False,
    )


def landmark_to_pixel(point: Landmark, width: int, height: int) -> tuple[int, int] | None:
    if not (0 <= point.x <= 1 and 0 <= point.y <= 1):
        return None
    return min(int(point.x * width), width - 1), min(int(point.y * height), height - 1)


def draw_hand(frame: np.ndarray, result: GestureFrame) -> None:
    height, width = frame.shape[:2]
    pixels = [landmark_to_pixel(point, width, height) for point in result.landmarks]
    for start, end in HAND_CONNECTIONS if len(pixels) == LANDMARK_COUNT else ():
        if pixels[start] is not None and pixels[end] is not None:
            cv2.line(frame, pixels[start], pixels[end], (90, 225, 160), 2, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        if pixel is not None:
            cv2.circle(frame, pixel, 3, (255, 255, 255), -1, cv2.LINE_AA)
            if index == INDEX_TIP:
                cv2.circle(frame, pixel, 8, (55, 205, 255), 2, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray, result: GestureFrame, fps: float | None, stable: MoveDecision | None = None,
) -> None:
    height, width = frame.shape[:2]
    draw_hand(frame, result)

    confidence = f"{result.confidence:.2f}" if result.confidence is not None else "--"
    tip = result.index_tip
    coordinates = f"x {tip.x:.3f}  y {tip.y:.3f}  z {tip.z:.3f}" if tip else "--"
    fps_text = f"{fps:.1f}" if fps is not None else "--"
    hand = "Detected" if result.hand_detected else "Not detected"
    lines = (
        "AIoT Virtual Robot",
        f"Hand: {hand}  |  {result.status.value}",
        f"Gesture: {result.gesture or '--'}  |  Confidence: {confidence}",
        (f"Raw: {result.command or '--'}  |  Stable: {stable.command or '--'}"
         if stable is not None else f"Command: {result.command or '--'}"),
        f"Index tip: {coordinates}",
        f"FPS: {fps_text}  |  Inference: {result.inference_ms:.1f} ms  |  Q / Esc",
    )
    scale = min(width / 640, height / 480, 1.35)
    font_scale = 0.55 * scale
    line_height = max(1, round(24 * scale))
    padding = max(1, round(10 * scale))
    thickness = max(1, round(scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Darken only the text area so the hand and the highlighted tip remain visible.
    text_width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    panel = frame[:padding + len(lines) * line_height, :text_width + 2 * padding]
    cv2.convertScaleAbs(panel, dst=panel, alpha=0.30)
    for index, line in enumerate(lines):
        color = (90, 225, 160) if index == 0 or (index == 3 and result.command) else (245, 245, 245)
        cv2.putText(frame, line, (padding, (index + 1) * line_height), font, font_scale, color, thickness, cv2.LINE_AA)


def camera_parser(description: str = "Recognize single-hand gestures from a camera.") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="requested frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="requested frame height (default: 480)")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE, help="command threshold (default: 0.7)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="MediaPipe .task model path")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True, help="mirror frames (default: on)")
    parser.add_argument("--display", action=argparse.BooleanOptionalAction, default=True, help="show a window (default: on)")
    parser.add_argument("--log", action="store_true", help="save a CSV with numeric results only")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="directory for CSV logs")
    parser.add_argument("--backend", choices=CAMERA_BACKENDS, default="auto", help="camera API (default: auto)")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    return parser


def parse_args(
    argv: list[str] | None = None, parser: argparse.ArgumentParser | None = None,
) -> argparse.Namespace:
    parser = parser or camera_parser()
    args = parser.parse_args(argv)
    if args.camera < 0 or args.width <= 0 or args.height <= 0:
        parser.error("Camera index must be nonnegative and dimensions must be positive.")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive.")
    try:
        validate_confidence(args.confidence)
    except ValueError as exc:
        parser.error(str(exc))
    return args


@contextmanager
def open_camera_capture(args: argparse.Namespace):
    camera_label = f"camera {args.camera} (backend={args.backend})"
    with ExitStack() as resources:
        capture = cv2.VideoCapture(args.camera, CAMERA_BACKENDS[args.backend])
        resources.callback(capture.release)
        if not capture.isOpened():
            raise CameraCaptureError(
                f"Could not open {camera_label}. Check camera permissions, other apps, and the camera index."
            )
        fourcc = getattr(args, "fourcc", None)
        if fourcc:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        requested_fps = getattr(args, "fps", None)
        if requested_fps:
            capture.set(cv2.CAP_PROP_FPS, requested_fps)
        if getattr(args, "latest_frame_only", False):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        yield capture, camera_label


@contextmanager
def open_camera_frames(args: argparse.Namespace):
    with open_camera_capture(args) as (capture, camera_label), GestureModel(args.model, args.confidence) as model:
        yield camera_frames(args, capture, model, camera_label)


def camera_images(args, capture, camera_label):
    frame_id = 0
    while args.max_frames is None or frame_id < args.max_frames:
        ok, frame = capture.read()
        if not ok or frame is None or not frame.size:
            raise CameraCaptureError(f"Failed to read frame {frame_id + 1} from {camera_label}.")
        captured_at = datetime.now(timezone.utc)
        frame_id += 1
        if frame_id == 1:
            height, width = frame.shape[:2]
            print(f"Camera {args.camera}: {capture.getBackendName()}, {width}x{height}", flush=True)
        if args.mirror:
            frame = cv2.flip(frame, 1)
        yield frame_id, captured_at, frame


def camera_frames(args, capture, model, camera_label):
    previous_ns = None
    fps = None
    for frame_id, captured_at, frame in camera_images(args, capture, camera_label):
        result = model.recognize_bgr(frame)
        now_ns = time.perf_counter_ns()
        if previous_ns is not None and now_ns > previous_ns:
            measured_fps = 1_000_000_000 / (now_ns - previous_ns)
            fps = measured_fps if fps is None else 0.9 * fps + 0.1 * measured_fps
        previous_ns = now_ns
        yield frame_id, captured_at, frame, result, fps


def run_camera(args: argparse.Namespace, experiment: MoveExperiment | None = None) -> None:
    with ExitStack() as resources:
        frames = resources.enter_context(open_camera_frames(args))
        settings = getattr(args, "move_settings", BASELINE_SETTINGS)
        stabilizer = MoveStabilizer(settings) if experiment is None else None
        previous_ms = -1
        if args.display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            resources.callback(cv2.destroyWindow, WINDOW_NAME)

        writer = None
        if args.log:
            log = resources.enter_context(open_csv_log(args.log_dir))
            writer = csv.writer(log)
            writer.writerow(CSV_FIELDS)
            print(f"CSV: {log.name}", flush=True)
        stable_writer = None
        if stabilizer is not None and getattr(args, "log_stabilized", False):
            stable_log = resources.enter_context(open_csv_log(args.log_dir, "move_stabilized"))
            stable_writer = csv.writer(stable_log)
            stable_writer.writerow(("timestamp", "frame_id", "raw_command", "stabilized_command", "index_x", "index_y"))
            print(f"Stabilized CSV: {stable_log.name}", flush=True)
        if experiment is not None:
            resources.enter_context(experiment)

        frame_id = 0
        for frame_id, captured_at, frame, result, fps in frames:
            stable = None
            if stabilizer is not None:
                if result.timestamp_ms > previous_ms:
                    stable = stabilizer.update(result)
                    previous_ms = result.timestamp_ms
                else:
                    stabilizer.reset()
                    stable = MoveDecision()
            if writer:
                write_csv_row(writer, captured_at, frame_id, result, fps)
            if stable_writer is not None:
                tip = stable.coordinate
                stable_writer.writerow((captured_at.isoformat(timespec="milliseconds"), frame_id,
                                        result.command, stable.command, tip.x if tip else None, tip.y if tip else None))
            if experiment is not None:
                experiment.record(captured_at, frame_id, result, fps)
            if args.display:
                draw_overlay(frame, result, fps, stable)
                if experiment is not None:
                    experiment.draw(frame)
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if experiment is not None:
                    experiment.handle_key(key, result.timestamp_ms)
            if experiment is not None and experiment.finished:
                break
    print(f"Processed {frame_id} frame(s).", flush=True)


def run_with_error_handling(args: argparse.Namespace, experiment: MoveExperiment | None = None) -> int:
    try:
        run_camera(args, experiment)
    except KeyboardInterrupt:
        print("Stopped by user.")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = camera_parser()
    parser.add_argument("--move-start", type=float, default=BASELINE_SETTINGS.start_confidence)
    parser.add_argument("--move-hold", type=float, default=BASELINE_SETTINGS.hold_confidence)
    parser.add_argument("--move-grace-ms", type=int, default=BASELINE_SETTINGS.grace_ms)
    parser.add_argument("--log-stabilized", action="store_true", help="write a separate raw/stable comparison CSV")
    args = parse_args(argv, parser)
    try:
        args.move_settings = MoveSettings(args.move_start, args.move_hold, args.move_grace_ms)
    except ValueError as exc:
        parser.error(str(exc))
    return run_with_error_handling(args)


if __name__ == "__main__":
    raise SystemExit(main())
