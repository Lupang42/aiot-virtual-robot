import csv
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import mediapipe as mp
import numpy as np
import pytest

from device import gesture_recognition as gr


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def make_result(gesture=None, score=0.95, hand=True):
    landmarks = [gr.Landmark(i / 25, i / 50, -i / 100) for i in range(21)]
    categories = [[SimpleNamespace(category_name=gesture, score=score)]] if gesture else []
    return SimpleNamespace(hand_landmarks=[landmarks] if hand else [], gestures=categories)


def interpret(result):
    return gr.interpret_result(result, 0.7, timestamp_ms=123, inference_ms=2.0)


def test_dependencies_import_and_opencv_supports_gui():
    assert callable(mp.tasks.vision.GestureRecognizer.create_from_options)
    assert callable(cv2.VideoCapture)
    gui = next(line.split(":", 1)[1].strip() for line in cv2.getBuildInformation().splitlines() if "GUI:" in line)
    assert gui and gui != "NONE"


def test_model_paths_independent_of_cwd_and_support_custom_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert gr.DEFAULT_MODEL_PATH == Path(gr.__file__).resolve().parent / "models" / "gesture_recognizer.task"
    assert gr.DEFAULT_MODEL_PATH.is_absolute()
    custom = tmp_path / "한글 모델.task"
    custom.touch()
    assert gr.resolve_model_path(custom.name) == custom
    with pytest.raises(FileNotFoundError, match="Gesture model not found"):
        gr.resolve_model_path("missing.task")


@pytest.mark.parametrize(
    ("gesture", "command"),
    [
        ("Pointing_Up", "MOVE"), ("Closed_Fist", "PICK"), ("Open_Palm", "PLACE"),
        ("Thumb_Up", "CONFIRM"), ("Thumb_Down", "CANCEL"),
    ],
)
def test_supported_gesture_at_threshold(gesture, command):
    result = interpret(make_result(gesture, score=0.7))
    assert result.status is gr.GestureStatus.RECOGNIZED
    assert result.gesture == gesture
    assert result.confidence == 0.7
    assert result.command == command


@pytest.mark.parametrize(
    ("gesture", "score", "status"),
    [
        ("Victory", 0.98, gr.GestureStatus.UNSUPPORTED),
        ("Pointing_Up", 0.69, gr.GestureStatus.LOW_CONFIDENCE),
        ("None", 0.98, gr.GestureStatus.UNCLASSIFIED),
        (None, None, gr.GestureStatus.UNCLASSIFIED),
    ],
)
def test_non_command_states_preserve_detected_hand(gesture, score, status):
    result = interpret(make_result(gesture, score))
    assert result.status is status
    assert result.gesture == gesture and result.confidence == score
    assert result.command is None and result.hand_detected
    assert result.index_tip is not None


def test_index_tip_is_current_frame_data_and_clears_on_no_hand():
    result = interpret(make_result("Pointing_Up"))
    assert len(result.landmarks) == 21
    assert result.index_tip == gr.Landmark(0.32, 0.16, -0.08)
    assert gr.landmark_to_pixel(result.index_tip, 640, 480) == (204, 76)
    missing = interpret(make_result("Pointing_Up", hand=False))
    assert missing.status is gr.GestureStatus.NO_HAND
    assert not missing.hand_detected and not missing.landmarks
    assert (missing.index_tip, missing.command, missing.gesture, missing.confidence) == (None,) * 4


def test_invalid_input_is_rejected_before_inference():
    model = gr.GestureModel.__new__(gr.GestureModel)
    with pytest.raises(ValueError, match="uint8 BGR"):
        model.recognize_bgr(np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="uint8 BGR"):
        model.recognize_bgr(np.empty((0, 0, 3), dtype=np.uint8))
    malformed = make_result()
    malformed.hand_landmarks[0].pop()
    with pytest.raises(ValueError, match="21 finite"):
        interpret(malformed)
    with pytest.raises(ValueError, match="between 0 and 1"):
        interpret(make_result("Thumb_Up", score=float("nan")))


def test_timestamp_increases_when_clock_repeats_or_ticks_backward(monkeypatch):
    clock = iter([20_100_000, 20_900_000, 19_000_000, 40_000_000])
    monkeypatch.setattr(gr.time, "monotonic_ns", lambda: next(clock))
    sequence = gr.MonotonicTimestamp()
    assert [sequence.next_ms() for _ in range(4)] == [20, 21, 22, 40]


def test_camera_open_failure_reports_error_and_releases(monkeypatch, capsys):
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    model_factory = Mock()
    monkeypatch.setattr(gr, "GestureModel", model_factory)
    assert gr.main(["--camera", "12", "--no-display"]) == 1
    assert "Could not open camera 12" in capsys.readouterr().err
    capture.release.assert_called_once()
    model_factory.assert_not_called()


@pytest.fixture
def camera_pipeline(monkeypatch):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, 0] = 100
    capture = Mock()
    capture.getBackendName.return_value = "test"
    capture.read.return_value = (True, frame.copy())
    camera_factory = Mock(return_value=capture)
    monkeypatch.setattr(cv2, "VideoCapture", camera_factory)
    model = Mock()
    model.recognize_bgr.return_value = interpret(make_result("Pointing_Up"))
    context = Mock(__enter__=Mock(return_value=model), __exit__=Mock(return_value=False))
    monkeypatch.setattr(gr, "GestureModel", Mock(return_value=context))
    return frame, capture, model, context, camera_factory


def test_frame_read_error_releases_camera_and_model(camera_pipeline, capsys):
    _, capture, _, context, _ = camera_pipeline
    capture.read.return_value = (False, None)
    assert gr.main(["--no-display"]) == 1
    assert "Failed to read frame 1" in capsys.readouterr().err
    context.__exit__.assert_called_once()
    capture.release.assert_called_once()


def test_headless_camera_creates_distinct_logs_with_valid_rows(
    camera_pipeline, tmp_path, monkeypatch,
):
    frame, capture, model, context, _ = camera_pipeline
    model.recognize_bgr.side_effect = [interpret(make_result("Pointing_Up")), interpret(make_result(hand=False))]
    create_window = Mock()
    monkeypatch.setattr(cv2, "namedWindow", create_window)
    assert gr.main(["--no-display", "--log", "--log-dir", str(tmp_path), "--max-frames", "2"]) == 0
    create_window.assert_not_called()
    capture.release.assert_called_once()
    context.__exit__.assert_called_once()
    np.testing.assert_array_equal(model.recognize_bgr.call_args.args[0], frame[:, ::-1])

    (log_path,) = tmp_path.glob("gestures_*.csv")
    with log_path.open(newline="", encoding="utf-8") as log:
        reader = csv.DictReader(log)
        assert reader.fieldnames == list(gr.CSV_FIELDS)
        detected, missing = list(reader)
    with gr.open_csv_log(tmp_path) as other:
        assert Path(other.name) != log_path
    assert datetime.fromisoformat(detected["timestamp"]).tzinfo == timezone.utc
    assert detected["frame_id"] == "1" and missing["frame_id"] == "2"
    assert detected["hand_detected"] == "1" and detected["command"] == "MOVE"
    assert float(detected["index_x"]) == 0.32 and float(detected["inference_ms"]) == 2.0
    assert detected["fps"] == "" and float(missing["fps"]) > 0
    assert missing["hand_detected"] == "0"
    assert all(missing[key] == "" for key in ("gesture", "confidence", "command", "index_x", "index_y", "index_z"))


@pytest.mark.parametrize("key", [27, ord("q"), ord("Q")])
def test_display_quit_releases_resources_and_honors_camera_options(camera_pipeline, monkeypatch, key):
    frame, capture, model, context, camera_factory = camera_pipeline
    for name in ("namedWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "waitKey", lambda delay: key)
    args = ["--camera", "2", "--backend", "dshow", "--width", "800", "--height", "600", "--no-mirror"]
    assert gr.main(args) == 0
    camera_factory.assert_called_once_with(2, cv2.CAP_DSHOW)
    assert [call.args for call in capture.set.call_args_list] == [
        (cv2.CAP_PROP_FRAME_WIDTH, 800), (cv2.CAP_PROP_FRAME_HEIGHT, 600),
    ]
    model.recognize_bgr.assert_called_once()
    shown = cv2.imshow.call_args.args[1]
    assert np.any(shown[:, 0] == frame[:, 0]) and not np.array_equal(shown, frame)
    cv2.destroyWindow.assert_called_once_with(gr.WINDOW_NAME)
    context.__exit__.assert_called_once()
    capture.release.assert_called_once()


def test_cli_defaults_overrides_and_invalid_options():
    defaults = gr.parse_args([])
    assert (defaults.camera, defaults.width, defaults.height, defaults.confidence) == (0, 640, 480, 0.7)
    assert defaults.mirror and defaults.display and not defaults.log
    args = gr.parse_args(["--confidence", "0.85", "--model", "sample.task", "--no-display", "--log"])
    assert (args.confidence, args.model, args.display, args.log) == (0.85, Path("sample.task"), False, True)
    with pytest.raises(SystemExit) as exc:
        gr.parse_args(["--confidence", "nan"])
    assert exc.value.code == 2


@pytest.mark.model
def test_real_model_initializes_and_processes_empty_video_frames(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    empty = np.zeros((480, 640, 3), dtype=np.uint8)
    with gr.GestureModel() as model:
        first = model.recognize_bgr(empty)
        second = model.recognize_bgr(empty)
    assert first.status is second.status is gr.GestureStatus.NO_HAND
    assert first.timestamp_ms < second.timestamp_ms
    assert second.inference_ms > 0 and second.index_tip is None


@pytest.mark.model
@pytest.mark.parametrize(
    ("filename", "gesture", "command"),
    [
        ("pointing_up.jpg", "Pointing_Up", "MOVE"),
        ("thumbs_up.jpg", "Thumb_Up", "CONFIRM"),
        ("thumbs_down.jpg", "Thumb_Down", "CANCEL"),
        ("victory.jpg", "Victory", None),
    ],
)
def test_real_model_detects_gesture_on_google_sample(filename, gesture, command):
    path = FIXTURES / filename
    assert path.is_file(), f"Missing {path.name}. Download the test images described in README.md."
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert frame is not None
    with gr.GestureModel() as model:
        result = model.recognize_bgr(cv2.flip(frame, 1))
    assert result.gesture == gesture and 0 <= result.confidence <= 1
    if command:
        assert result.confidence >= 0.7
    assert result.command == command
    assert result.status is (gr.GestureStatus.RECOGNIZED if command else gr.GestureStatus.UNSUPPORTED)
    assert result.hand_detected and len(result.landmarks) == 21
    assert result.index_tip is not None
