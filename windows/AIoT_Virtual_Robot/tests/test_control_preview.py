import csv
from dataclasses import replace
from datetime import datetime, timezone
from math import cos, dist, radians, sin
from pathlib import Path

import cv2
import numpy as np
import pytest

from device.control_preview import handle_key, render
from device.control_validation import FIELDS, ControlTrials, summarize_trials
from device.control_workspace import InputMode, Workshop, WorkshopSettings
from device.direction_control import SECTORS, DirectionSectors, advance, projected_angle
from device.finger_pose import FingerSettings, finger_pose, geometry_command
from device.gesture_recognition import GestureFrame, GestureModel, GestureStatus, Landmark
from device.move_stabilization import BASELINE_SETTINGS, MoveStabilizer
from device.path_drawing import PathDrawing, camera_to_workshop


SIZE = (640, 480)


def hand(ms=0, bearing=-90, *, tip=(0.5, 0.5), fingers=(0,), mirror=False,
         forward=False, use_world=True, gesture=None, confidence=None, command=None):
    points = np.zeros((21, 3))
    points[0] = (0, 2, 0)
    points[1:5] = [[-1.2, 1.4, 0], [-1.5, 1, 0], [-1.7, 0.8, 0], [-1.8, 0.6, 0]]
    for digit, start in enumerate((5, 9, 13, 17)):
        x = digit * 0.55 - 0.85
        if digit in fingers:
            points[start:start + 4] = [(x, -joint * 0.5, 0) for joint in range(4)]
        else:
            points[start:start + 4] = [(x, 0, 0), (x, -0.4, 0), (x, -0.4, -0.3), (x, -0.1, -0.3)]
    if forward:
        points[5:9, 2] = points[5:9, 1]
        points[5:9, 1] = 0
    angle = radians(bearing + 90)
    points[:, :2] = points[:, :2] @ np.array([[cos(angle), sin(angle)], [-sin(angle), cos(angle)]])
    if mirror:
        points[:, 0] *= -1
    world = tuple(Landmark(*p) for p in points * 0.03) if use_world else ()
    image = (points - points[8]) * 38 / np.asarray([SIZE[0], SIZE[1], SIZE[0]]) + (*tip, 0)
    return GestureFrame(ms, GestureStatus.RECOGNIZED if command else GestureStatus.UNCLASSIFIED,
                        gesture, confidence, command, tuple(Landmark(*p) for p in image), 9.0, world, "Left")


def missing(ms):
    return GestureFrame(ms, GestureStatus.NO_HAND, None, None, None, (), 7.0)


@pytest.mark.parametrize("angle", [-90, -45, 0, 45, 90, 135, 180, -135])
def test_pointing_is_invariant_to_rotation_and_screen_reflection(angle):
    for mirrored in (False, True):
        for source in (False, True):
            frame = hand(bearing=angle, mirror=mirrored, use_world=source)
            pose = finger_pose(frame, *SIZE)
            assert pose.pointing and pose.source == ("world" if source else "image")
            assert geometry_command(frame, pose, FingerSettings()).command == "MOVE"


@pytest.mark.parametrize("fingers", [(), (0, 1), (0, 1, 2, 3)])
def test_fist_v_and_open_hand_do_not_trigger_geometry(fingers):
    frame = hand(fingers=fingers)
    pose = finger_pose(frame, *SIZE)
    assert pose.valid and not pose.pointing
    assert geometry_command(frame, pose, FingerSettings()).command is None


@pytest.mark.parametrize("command", ["PICK", "PLACE", "CONFIRM", "CANCEL"])
def test_recognized_work_commands_override_even_pointing_geometry(command):
    workshop = Workshop()
    workshop.set_mode(InputMode.DIRECTION)
    workshop.update(hand(10), SIZE)
    assert workshop.update(hand(43), SIZE).moving
    out = workshop.update(hand(76, command=command), SIZE)
    assert out.final_command == command and not out.moving and out.sector is None


def test_unsupported_high_confidence_and_missing_invalid_landmarks():
    frame = hand(gesture="Victory", confidence=0.9)
    pose = finger_pose(frame, *SIZE)
    assert pose.pointing and geometry_command(frame, pose, FingerSettings()).command is None
    assert not finger_pose(replace(frame, landmarks=frame.landmarks[:6]), *SIZE).valid
    assert not finger_pose(replace(frame, world_landmarks=(Landmark(float("nan"), 0, 0),) * 21), *SIZE).valid
    offscreen = hand(tip=(1.2, 0.5))
    assert not finger_pose(offscreen, *SIZE).valid
    assert not finger_pose(missing(33), *SIZE).valid


def test_confirmed_baseline_thresholds_keep_raw_state_separate():
    baseline = MoveStabilizer(BASELINE_SETTINGS)
    results = [baseline.update(hand(t, gesture="Pointing_Up", confidence=score)).command
               for t, score in ((0, .64), (33, .7), (66, .5), (99, .49), (132, .55))]
    assert results == [None, "MOVE", "MOVE", None, None]


@pytest.mark.parametrize("angle,expected", list(zip(range(0, 360, 45), SECTORS)))
def test_sectors_use_camera_aspect_and_down_positive(angle, expected):
    frame = hand(bearing=angle)
    actual = projected_angle(frame, *SIZE, .30, .45)
    assert actual is not None
    assert SECTORS[DirectionSectors().update(actual)] == expected


def test_angle_hysteresis_and_wraparound():
    classifier = DirectionSectors(7)
    assert [classifier.update(x) for x in (20, 25, 29, 30, 19, 15, None, 25)] == [0, 0, 0, 1, 1, 0, None, 1]
    assert classifier.update(-179) == classifier.update(179) == 4


def test_projected_depth_only_is_safe_and_path_can_still_use_tip_position():
    frame = hand(forward=True)
    assert finger_pose(frame, *SIZE).pointing
    assert projected_angle(frame, *SIZE, .30, .45) is None
    workshop = Workshop()
    assert workshop.update(frame, SIZE).final_command == "MOVE"
    workshop.set_mode(InputMode.DIRECTION)
    assert workshop.update(replace(frame, timestamp_ms=30), SIZE).final_command is None


def test_camera_mapping_keeps_origin_and_fits_aspect():
    assert camera_to_workshop(Landmark(0, 0, 0), SIZE, (20, 20)) == (0, 2.5)
    assert camera_to_workshop(Landmark(1, 1, 0), SIZE, (20, 20)) == (20, 17.5)
    assert camera_to_workshop(Landmark(0.5, 0.5, 0), SIZE, (12, 20)) == (6, 10)
    left, right = hand(mirror=True, bearing=0), hand(bearing=0)
    assert projected_angle(right, *SIZE, .30, .45) == pytest.approx(0)
    assert abs(projected_angle(left, *SIZE, .30, .45)) == pytest.approx(180)


def test_path_samples_reduce_duplicates_and_splits_never_teleport():
    path = PathDrawing(0.5, 0.2, 0.8, 3)
    path.step((5, 5), (5, 5), 0)
    path.step((5.05, 5), (5, 5), 0)
    assert len(path.segments[0]) == 1
    sample, position = path.step((6, 5), (5, 5), 0.15)
    assert sample.raw != sample.filtered
    assert position == pytest.approx((5.15, 5))
    path.interrupt()
    _, stopped = path.step((19, 19), position, 3)
    assert len(path.segments) == 2 and stopped == position
    path.step((1, 1), position, 4)
    assert len(path.segments) == 3


def test_path_uses_tip_motion_not_where_finger_points_and_stops_on_loss():
    workshop = Workshop()
    workshop.update(hand(0, bearing=0), SIZE)
    moved = workshop.update(hand(40, bearing=0, tip=(.46, .5)), SIZE)
    assert moved.moving and moved.position[0] < workshop.start[0]
    assert moved.sector == "RIGHT"
    stopped = workshop.update(missing(80), SIZE)
    assert stopped.position == moved.position and not stopped.moving and stopped.sample is None
    disconnected = workshop.update(hand(120, tip=(.81, .5)), SIZE)
    assert disconnected.position == moved.position and len(workshop.path.segments) == 2


@pytest.mark.parametrize("interval", [20, 50, 100])
@pytest.mark.parametrize("angle", [0, 45])
def test_direction_moves_at_constant_speed_with_fixed_tip_and_normalized_diagonal(interval, angle):
    workshop = Workshop()
    workshop.set_mode(InputMode.DIRECTION)
    for t in range(0, 1001, interval):
        state = workshop.update(hand(t, bearing=angle), SIZE)
    assert dist(workshop.start, state.position) == pytest.approx(5)


def test_pause_loss_and_boundary_stop_direction_without_sliding():
    assert advance((19, 10), (2 ** -.5, 2 ** -.5), 6, (20, 20)) == pytest.approx((20, 11))
    assert advance((20, 11), (2 ** -.5, 2 ** -.5), 6, (20, 20)) == (20, 11)
    workshop = Workshop(WorkshopSettings(max_gap_s=.2))
    workshop.set_mode(InputMode.DIRECTION)
    workshop.update(hand(0, bearing=0), SIZE)
    moved = workshop.update(hand(50, bearing=0), SIZE)
    assert workshop.update(hand(1500, bearing=0), SIZE).position == moved.position
    stopped = workshop.update(missing(1530), SIZE)
    assert not stopped.moving and stopped.position == moved.position
    resume = workshop.update(hand(1560, bearing=0), SIZE)
    assert not resume.moving and resume.position == moved.position
    assert not workshop.update(hand(1560), SIZE).moving


def test_mode_switch_reset_and_clear_paths_remove_inherited_motion():
    workshop = Workshop()
    workshop.update(hand(0), SIZE)
    moved = workshop.update(hand(40, tip=(.55, .5)), SIZE)
    assert moved.moving and workshop.trails and workshop.path.segments
    workshop.clear_paths()
    assert workshop.position == moved.position and not workshop.trails and not workshop.path.segments
    workshop.set_mode(InputMode.DIRECTION)
    assert workshop.position == workshop.start and workshop.direction.current is None
    assert not workshop.update(hand(80), SIZE).moving
    workshop.update(hand(120), SIZE)
    workshop.reset()
    assert workshop.position == workshop.start and not workshop.trails


def test_manual_markers_csv_and_analysis_excludes_practice_and_discarded(tmp_path):
    workshop = Workshop()
    path = tmp_path / "comparison.csv"
    now = datetime.now(timezone.utc)
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        trials = ControlTrials(writer, workshop, mirrored=True)
        def record(i, frame):
            trials.record(i, now, frame, workshop.update(frame, SIZE), 32)
        record(1, hand(10))
        handle_key(ord("h"), workshop, trials)
        handle_key(ord(" "), workshop, trials)
        record(2, hand(50))
        handle_key(ord(" "), workshop, trials)
        record(3, hand(90, tip=(.51, .5)))
        handle_key(ord(" "), workshop, trials)
        record(4, hand(130))
        handle_key(ord("x"), workshop, trials)
        record(5, missing(170))
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert [r["event"] for r in rows] == ["frame", "start", "end", "start", "discard"]
    assert rows[0]["trial_id"] == "" and rows[1]["user_hand"] == "LEFT"
    assert rows[1]["model_handedness"] == "Left" and rows[1]["camera_mirrored"] == "1"
    assert rows[4]["index_x"] == "" and rows[4]["moving"] == "0"
    [result] = summarize_trials(path)
    assert result["valid_move"] == [2, 2] and result["longest_move_ms"] == 40


def test_transition_marker_measures_to_first_requested_work_command(tmp_path):
    workshop = Workshop()
    path = tmp_path / "transition.csv"
    now = datetime.now(timezone.utc)
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        trials = ControlTrials(writer, workshop, mirrored=False)
        trials.scenario_index = next(i for i, s in enumerate(trials.scenarios) if s.transition == "PICK")
        trials.toggle()
        start = hand(10)
        trials.record(1, now, start, workshop.update(start, SIZE), 30)
        trials.transition()
        trans = hand(50)
        trials.record(2, now, trans, workshop.update(trans, SIZE), 30)
        hit = hand(90, command="PICK")
        trials.record(3, now, hit, workshop.update(hit, SIZE), 30)
        trials.toggle()
        end = hand(120, command="PICK")
        trials.record(4, now, end, workshop.update(end, SIZE), 30)
    [result] = summarize_trials(path)
    assert result["transition"] == "PICK" and result["transition_ms"] == 40
    assert result["unintended_move"] == [1, 3] and result["work_command_while_moving"] == 0


def test_single_window_renders_a_camera_panel_next_to_workshop():
    from io import StringIO
    workshop = Workshop()
    trials = ControlTrials(csv.writer(StringIO()), workshop, mirrored=True)
    frame = hand()
    canvas = render(np.zeros((480, 640, 3), dtype=np.uint8), frame, workshop.update(frame, SIZE), workshop, trials, 30)
    assert canvas.shape == (752, 1180, 3)
    assert (canvas[:, :590] != 0).any() and (canvas[:, 612:] != 0).any()


@pytest.mark.model
@pytest.mark.parametrize("filename,expected", [
    ("pointing_up.jpg", "MOVE"), ("thumbs_up.jpg", "CONFIRM"), ("thumbs_down.jpg", "CANCEL"), ("victory.jpg", None),
])
def test_real_model_landmarks_drive_geometry_and_preserve_work_commands(filename, expected):
    fixture = Path(__file__).parent / "fixtures" / filename
    image = cv2.imdecode(np.frombuffer(fixture.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    image = cv2.flip(image, 1)
    with GestureModel() as model:
        result = model.recognize_bgr(image)
    assert len(result.world_landmarks) == 21 and result.handedness in ("Left", "Right")
    pose = finger_pose(result, image.shape[1], image.shape[0])
    assert geometry_command(result, pose, FingerSettings()).command == expected


@pytest.mark.model
@pytest.mark.parametrize("rotation,sector", [
    (cv2.ROTATE_90_CLOCKWISE, "RIGHT"), (cv2.ROTATE_180, "DOWN"), (cv2.ROTATE_90_COUNTERCLOCKWISE, "LEFT"),
])
def test_rotated_real_model_sample_supports_new_screen_directions(rotation, sector):
    fixture = Path(__file__).parent / "fixtures" / "pointing_up.jpg"
    image = cv2.imdecode(np.frombuffer(fixture.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    image = cv2.rotate(cv2.flip(image, 1), rotation)
    with GestureModel() as model:
        frame = model.recognize_bgr(image)
    workshop = Workshop()
    workshop.set_mode(InputMode.DIRECTION)
    state = workshop.update(frame, (image.shape[1], image.shape[0]))
    assert state.pose.source == "world" and state.final_command == "MOVE" and state.sector == sector
