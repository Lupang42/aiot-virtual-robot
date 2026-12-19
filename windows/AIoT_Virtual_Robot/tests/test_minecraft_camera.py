import json
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from math import cos, dist, radians, sin
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from device.control_workspace import InputMode
from device.finger_pose import finger_pose
from device.gesture_recognition import CameraCaptureError, GestureModel, Landmark
from minecraft.camera_control import PREVIEW_SIZE, WINDOW, preview_window, render
from minecraft.camera_hud import CameraHud, component, recognition_rows
from minecraft.camera_pipeline import CameraPipeline, CameraView, observe_rate
from minecraft.gesture_control import PATH_MAX_SPEED, GestureControl
from minecraft.humanoid_robot import Humanoid
from minecraft.job_replay import JobReplay
from minecraft.robot_controller import RobotController
from minecraft.path_target import PathTarget
from minecraft.status_chat import RobotStatusChat
from minecraft.workspace import Settings, Workspace
from minecraft.windows_preview import WindowsPreview, top_right
from test_control_preview import SIZE, hand, missing


@pytest.fixture
def robot():
    world = Workspace(Settings.load(), Mock(), Mock())
    world.ready = True
    world.run = Mock(return_value=["Test passed. Count: 1", "Teleported 25 entities"])
    controller = RobotController(world, Humanoid(world))
    controller.spawn()
    return controller


def test_direction_starts_paused_and_stops_on_invalid_pose_or_camera_gap(robot):
    control = GestureControl(robot, InputMode.DIRECTION)
    start = robot.state.position
    for ms in (0, 150, 300):
        control.update(hand(ms, bearing=0), SIZE)
    assert robot.state.position == start
    control.set_enabled(True)
    control.update(hand(330, bearing=0), SIZE)
    out = control.update(hand(480, bearing=0), SIZE)
    assert out.sector == "RIGHT" and robot.state.position == pytest.approx((11.35, 24))
    stopped = robot.state.position
    out = control.update(missing(520), SIZE)
    assert out.command is None and robot.state.status == "idle"
    assert robot.state.position == stopped
    control.update(hand(550, forward=True), SIZE)
    control.update(hand(720, forward=True), SIZE)
    control.update(hand(760, bearing=0), SIZE)
    control.update(hand(1200, bearing=0), SIZE)
    control.update(hand(1190, bearing=0), SIZE)
    assert robot.state.position == stopped


def test_path_anchors_anywhere_and_reacquires_without_jumping(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    assert control.update(hand(0, tip=(0.8, 0.5)), SIZE).command is None
    out = control.update(hand(90, tip=(0.8, 0.5)), SIZE)
    assert out.cursor == pytest.approx(robot.s.start)
    assert "Index linked" in out.message and robot.state.position == robot.s.start
    control.update(hand(125, tip=(0.82, 0.5)), SIZE)
    control.update(hand(180, tip=(0.86, 0.5)), SIZE)
    end = robot.state.position
    assert end[0] > 10 and end[1] == 24
    assert dist(robot.s.start, end) <= 0.09 * PATH_MAX_SPEED
    control.update(missing(310), SIZE)
    control.update(hand(350, tip=(0.8, 0.5)), SIZE)
    control.update(hand(450, tip=(0.8, 0.5)), SIZE)
    assert robot.state.position == end


def test_work_commands_hold_once_and_cancel_keeps_recognition_enabled(robot):
    robot.move_to((26.4, 15))
    control = GestureControl(robot, InputMode.DIRECTION)
    control.set_enabled(True)
    for ms in (0, 100, 200, 300, 400):
        out = control.update(hand(ms, command="PICK"), SIZE)
    assert out.message == "Cargo picked up" and robot.state.cargo == "carrying"
    robot.move_to((26.4, 34))
    for ms in (500, 600, 700, 800, 900):
        out = control.update(hand(ms, command="PLACE"), SIZE)
    assert out.message == "Cargo placed" and robot.state.cargo == "placed"
    for ms in (1000, 1100, 1200, 1300):
        out = control.update(hand(ms, command="CANCEL"), SIZE)
    assert out.message == "Recording deleted" and control.enabled


@pytest.mark.parametrize("mirror", [False, True])
def test_pinky_up_starts_after_hold_and_pinky_down_pauses_without_a_cargo_command(robot, mirror):
    control = GestureControl(robot, InputMode.PATH)
    for ms in (0, 65, 130, 195, 260):
        decision = control.update(hand(ms, fingers=(3,), mirror=mirror, command="PICK"), SIZE)
        assert control.enabled == (ms == 260)
    assert decision.command == "START" and robot.state.cargo == "ground"
    control.update(hand(330), SIZE)
    control.update(hand(430), SIZE)
    control.update(hand(495, tip=(.52, .5)), SIZE)
    position = robot.state.position
    assert position != robot.s.start
    stopped = control.update(hand(560, bearing=90, fingers=(3,), mirror=mirror, command="CANCEL"), SIZE)
    assert stopped.command == "STOP" and not control.enabled
    control.update(hand(630, tip=(.55, .5)), SIZE)
    assert robot.state.position == position


def test_pinky_start_requires_one_uninterrupted_hold_and_an_isolated_vertical_pinky(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.update(hand(0, fingers=(3,)), SIZE)
    control.update(missing(80), SIZE)
    control.update(hand(150, fingers=(3,)), SIZE)
    control.update(hand(215, fingers=(3,)), SIZE)
    control.update(hand(380, fingers=(3,)), SIZE)  # Missing frames interrupt the hold.
    assert not control.enabled
    for fingers, bearing in (((0, 3), -90), ((3,), 0), ((), -90), ((0, 1, 2, 3), -90)):
        frame = hand(fingers=fingers, bearing=bearing)
        assert finger_pose(frame, *SIZE).pinky_vertical is None
    for ms in (445, 510, 575):
        control.update(hand(ms, fingers=(3,)), SIZE)
    assert not control.enabled
    assert control.update(hand(640, fingers=(3,)), SIZE).command == "START"


def test_pinky_matches_the_control_toggle_without_sending_a_loop_command(robot, tmp_path):
    recording = tmp_path / "job.json"
    control = GestureControl(robot, InputMode.PATH, recording)
    control.set_enabled(True)
    control.job.confirm(0)
    control.job.add(50, position=(11, 24))
    control.job.add(120, position=(12, 24))
    control.job.confirm(300)
    saved = recording.read_bytes()
    control.update(missing(350), SIZE)
    control.update(hand(425, fingers=(3,), command="CANCEL"), SIZE)
    assert robot.state.position == (11, 24)
    control.update(hand(460, bearing=90, fingers=(3,), command="CANCEL"), SIZE)
    control.update(missing(530), SIZE)
    assert robot.state.position == (11, 24) and not control.enabled
    assert control.job.replaying and recording.read_bytes() == saved
    for ms in (560, 625, 690, 755, 820):
        control.update(hand(ms, fingers=(3,)), SIZE)
    control.update(missing(855), SIZE)
    control.update(missing(920), SIZE)
    assert control.enabled and robot.state.position == (12, 24)


def test_mode_switch_keeps_control_active_and_reset_pauses(robot):
    control = GestureControl(robot, InputMode.DIRECTION)
    control.set_enabled(True)
    control.update(hand(0), SIZE)
    control.update(hand(155), SIZE)
    moved = robot.state.position
    assert moved != robot.s.start and len(robot.path) == 2
    control.set_mode(InputMode.PATH)
    assert control.enabled and robot.state.position == moved
    frame = hand(190, tip=(10 / 48, 0.5))
    assert control.update(frame, SIZE).cursor is None
    out = control.update(replace(frame, timestamp_ms=285), SIZE)
    assert out.cursor is not None
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    width, height = PREVIEW_SIZE
    view = CameraView(control.mode, control.enabled, robot.state, "", out)
    assert render(image, frame, 30, view, robot.s).shape == (height, width, 3)
    control.set_enabled(True)
    control.reset()
    assert not control.enabled and robot.path == [robot.s.start]
    assert robot.state.position == robot.s.start and robot.state.cargo == "ground"


def test_camera_hud_updates_only_changed_rows_and_clears_objectives(robot):
    hud = CameraHud(robot, "test_player")
    console = robot.workshop.console
    console.batch.return_value = ["There are no objectives"]
    with hud.display():
        first = console.batch.call_count
        hud.show(hud.rows)
        assert console.batch.call_count == first
        control = GestureControl(robot, InputMode.DIRECTION)
        frame = missing(10)
        hud.show(recognition_rows(frame, control, control.update(frame, SIZE)))
        assert component("손 없음", "white") in " ".join(console.batch.call_args.args[0])
    assert console.batch.call_args.args[0] == [
        "scoreboard objectives remove aiot_cam", "scoreboard objectives remove aiot_camera",
    ]


def test_hud_triggers_require_the_selected_player_and_disconnect_disarms(robot):
    hud = CameraHud(robot, "test_player")
    control = GestureControl(robot, InputMode.PATH)
    console = robot.workshop.console
    console.batch.return_value = ["System chat: other_player has 1 [aiot_cam]"]
    assert hud.poll(control, 0) and not control.enabled
    console.batch.return_value = ["System chat: test_player has 1 [aiot_cam]"]
    assert hud.poll(control, 1) and control.enabled
    console.batch.return_value = []
    assert hud.poll(control, 2) and not control.enabled
    console.batch.return_value = ["System chat: test_player has 3 [aiot_cam]"]
    assert hud.poll(control, 3) and control.mode == InputMode.PATH
    console.batch.return_value = ["System chat: test_player has 5 [aiot_cam]"]
    assert not hud.poll(control, 4)


def test_camera_hud_preserves_existing_scoreboard(robot):
    hud = CameraHud(robot, "test_player")
    console = robot.workshop.console
    console.batch.return_value = ["There are 1 objective(s): [existing]"]
    with pytest.raises(ValueError, match="existing scoreboard"), hud.display():
        pytest.fail("The existing sidebar must be preserved")
    console.batch.assert_called_once_with(["scoreboard objectives list"])


def test_hud_encodes_korean_text_independently_of_the_console_code_page():
    escaped = component("검지 ↑", "white")
    assert escaped.isascii()
    assert json.loads(escaped) == {"text": "검지 ↑", "color": "white"}


def test_preview_aligns_to_the_players_monitor_including_negative_coordinates():
    assert top_right((0, 0, 1920, 1080), 312) == (1596, 12)
    assert top_right((-1280, 140, 0, 1164), 312) == (-324, 152)


def test_popup_opens_at_default_size_with_resizing_enabled(monkeypatch):
    create, resize, destroy = Mock(), Mock(), Mock()
    monkeypatch.setattr(cv2, "namedWindow", create)
    monkeypatch.setattr(cv2, "resizeWindow", resize)
    monkeypatch.setattr(cv2, "destroyWindow", destroy)
    monkeypatch.setattr("minecraft.windows_preview.WindowsPreview", Mock())

    with preview_window(docked=False):
        create.assert_called_once_with(WINDOW, cv2.WINDOW_NORMAL)
        resize.assert_called_once_with(WINDOW, *PREVIEW_SIZE)

    destroy.assert_called_once_with(WINDOW)


def test_popup_preview_does_not_restyle_move_or_hide_windows():
    preview = WindowsPreview.__new__(WindowsPreview)
    preview.win = Mock()
    preview.docked = False
    preview.game = 1
    preview.win.FindWindowW.return_value = 2
    preview.win.GetForegroundWindow.side_effect = (1, 3, 2)

    preview.attach("AIoT Camera")
    assert preview.refresh() == (True, True)   # Minecraft
    assert preview.refresh() == (True, False)  # Another application
    assert preview.refresh() == (True, True)   # Popup
    preview.win.SetWindowLongW.assert_not_called()
    preview.win.SetWindowPos.assert_not_called()
    preview.win.ShowWindow.assert_not_called()


def test_path_links_at_any_orientation_and_keeps_target_through_one_missed_frame(robot):
    ctl = GestureControl(robot, InputMode.DIRECTION)
    ctl.set_enabled(True)
    ctl.set_mode(InputMode.PATH)
    assert ctl.update(hand(100, bearing=90, tip=(.25, .68)), SIZE).command is None
    linked = ctl.update(hand(195, bearing=90, tip=(.25, .68)), SIZE)
    assert linked.cursor == robot.s.start and ctl.enabled
    ctl.update(hand(250, bearing=90, tip=(.27, .68)), SIZE)
    before_loss = robot.state.position
    assert ctl.update(missing(284), SIZE).command is None
    assert robot.state.position == before_loss
    resumed = ctl.update(hand(330, bearing=90, tip=(.32, .68)), SIZE)
    assert resumed.cursor[0] > robot.s.start[0]
    assert robot.state.position[0] > before_loss[0]
    assert dist(robot.s.start, robot.state.position) <= PATH_MAX_SPEED * .135 + 1e-8


def test_fast_path_catches_up_without_overshoot_and_does_not_move_after_hand_loss(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    start = robot.s.start
    control.update(hand(0, tip=(.30, .5)), SIZE)
    control.update(hand(100, tip=(.30, .5)), SIZE)
    for t, x in ((134, .325), (168, .35), (202, .39)):
        decision = control.update(hand(t, tip=(x, .5)), SIZE)
    moved = robot.state.position
    moved_distance = dist(start, moved)
    assert moved_distance > robot.s.speed * .102
    assert PATH_MAX_SPEED == 41.0
    assert moved_distance <= PATH_MAX_SPEED * .102 + 1e-8
    assert moved[0] <= decision.cursor[0]
    assert control.update(missing(236), SIZE).command is None
    assert robot.state.position == moved


def test_path_responds_to_small_fingertip_moves_with_fractional_world_coordinates(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    control.update(hand(0, tip=(.5, .5)), SIZE)
    control.update(hand(100, tip=(.5, .5)), SIZE)
    control.update(hand(133, tip=(.502, .5)), SIZE)
    control.update(hand(166, tip=(.506, .5)), SIZE)
    delta = robot.state.position[0] - robot.s.start[0]
    assert .06 < delta <= (.006 * robot.s.size - PathTarget.FINE_TIP_DEAD_ZONE) * PathTarget.GAIN


def test_path_keeps_following_a_continuously_pointing_finger_as_its_bend_changes(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    control.update(hand(0), SIZE)
    control.update(hand(100), SIZE)
    previous = robot.state.position[0]

    for ms, bend, x in ((167, 6, .52), (234, 12, .54), (301, 18, .56), (368, 24, .58)):
        frame = hand(ms, tip=(x, .5))
        points = list(frame.world_landmarks)
        dip, end = points[7:9]
        length = dist((dip.x, dip.y, dip.z), (end.x, end.y, end.z))
        points[8] = Landmark(dip.x + sin(radians(bend)) * length, dip.y - cos(radians(bend)) * length, dip.z)
        result = control.update(replace(frame, world_landmarks=tuple(points)), SIZE)
        assert result.command == "MOVE" and robot.state.position[0] > previous
        previous = robot.state.position[0]


def test_path_can_back_away_from_a_box_without_relinking_the_finger(robot):
    robot.state = replace(robot.state, position=(25.8, 15), yaw=-90)
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    control.update(hand(0), SIZE)
    control.update(hand(100), SIZE)
    for ms, x in ((170, .53), (240, .57), (310, .61)):
        control.update(hand(ms, tip=(x, .5)), SIZE)
    stopped = robot.state.position
    assert stopped[0] == pytest.approx(robot.s.pickup[0] - robot.cargo_clearance - .01)
    assert control.path.point == stopped

    for ms, x in ((380, .607), (450, .604), (520, .601), (590, .601)):
        decision = control.update(hand(ms, tip=(x, .5)), SIZE)
        assert decision.command == "MOVE"
    assert 0 < stopped[0] - robot.state.position[0] < .30


def test_short_path_stroke_stays_within_one_block_without_delaying_initial_response(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    start = robot.s.start
    control.update(hand(0, tip=(.5, .5)), SIZE)
    control.update(hand(90, tip=(.5, .5)), SIZE)
    control.update(hand(157, tip=(.52, .5)), SIZE)
    assert robot.state.position[0] > start[0]
    for time in range(190, 691, 33):
        control.update(hand(time, tip=(.52, .5)), SIZE)
    dx = robot.state.position[0] - start[0]
    expected = (.02 * robot.s.size - PathTarget.TIP_DEAD_ZONE) * .87
    assert 0 <= expected - dx <= PathTarget.DEAD_ZONE + 1e-6
    assert robot.state.position[1] == start[1]


def test_tracking_holds_facing_through_small_changes_and_turns_for_a_clear_stroke(robot):
    for x, z in ((10.08, 24), (10, 24.12), (9.95, 24.05), (10.17, 24.04)):
        robot.track_point((x, z))
        assert robot.state.position == (x, z) and robot.state.yaw == 180
    for x in (10.25, 10.55, 10.92):
        robot.track_point((x, 24))
        assert robot.state.yaw == 180
    robot.track_point((11.2, 24))
    assert robot.state.yaw == pytest.approx(-90)
    robot.track_point((10.48, 24.15))
    assert robot.state.yaw == pytest.approx(-90)
    robot.track_point((10, 24))
    assert robot.state.yaw == pytest.approx(90)


def test_fingertip_jitter_does_not_displace_robot_holding_cargo(robot):
    robot.state = replace(robot.state, position=(26, 34), yaw=-90, cargo="carrying")
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    start = robot.state
    control.update(hand(0), SIZE)
    control.update(hand(100), SIZE)
    for ms, x, y in ((140, .502, .498), (180, .498, .501), (220, .503, .5), (260, .5, .502)):
        control.update(hand(ms, tip=(x, y)), SIZE)
        assert robot.state == start


def test_robot_chat_emits_motion_actions_and_loop_once_across_repeated_frames(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    chat = RobotStatusChat(control)
    robot.robot.walking = True
    chat.update(1)
    chat.update(1.1)
    robot.robot.walking = False
    chat.update(1.15)
    robot.robot.walking = True  # A brief tracking gap leaves the moving status visible.
    chat.update(1.25)
    robot.robot.walking = False
    for t, status in ((2, "pick"), (2.1, "pick"), (3, "complete"), (3.1, "complete")):
        robot.state = replace(robot.state, status=status)
        chat.update(t)
    control.job.replaying = True
    chat.update(4)
    robot.state = replace(robot.state, status="pick")
    chat.update(5)
    control.set_enabled(False)
    chat.update(6)
    chat.update(6.4)
    chat.update(7)
    commands = [op for call in robot.workshop.run.call_args_list for op in call.args[0] if "tellraw" in op]
    messages = [json.loads(op.split("] ", 1)[1])["text"] for op in commands]
    assert messages == [f"[로봇] {label}" for label in ("이동 중", "집기", "놓기", "반복 중", "정지")]


def test_recorded_path_replays_the_facing_even_when_moving_sideways(robot, tmp_path):
    program = tmp_path / "job.json"
    job = JobReplay(robot, program)
    job.confirm(100)
    job.add(160, position=(10.2, 24.0), yaw=180)
    job.add(230, position=(10.2, 24.0), yaw=-90)
    job.confirm(300)
    restored = JobReplay(robot, program)
    restored.start()
    restored.update(350)
    restored.update(415)
    assert robot.state.position == (10.2, 24.0) and robot.state.yaw == 180
    restored.update(490)
    assert robot.state.position == (10.2, 24.0) and robot.state.yaw == -90


def test_direction_pointing_hysteresis_requires_recent_strict_pointing_and_respects_v_sign(robot):
    def relaxed(ms):
        frame = hand(ms)
        joints = list(frame.world_landmarks)
        dip, tip = joints[7:9]
        length = dist((dip.x, dip.y, dip.z), (tip.x, tip.y, tip.z))
        angle = radians(42)
        joints[8] = Landmark(dip.x + sin(angle) * length, dip.y - cos(angle) * length, dip.z)
        return replace(frame, world_landmarks=tuple(joints))

    pose = finger_pose(relaxed(0), *SIZE)
    assert pose.pointing_relaxed and not pose.pointing
    control = GestureControl(robot, InputMode.DIRECTION)
    control.set_enabled(True)
    assert control.update(relaxed(0), SIZE).command is None
    assert control.update(hand(30), SIZE).command == "MOVE"
    assert control.update(relaxed(110), SIZE).command == "MOVE"
    victory = hand(140, fingers=(0, 1), gesture="Victory", confidence=.92)
    assert control.update(victory, SIZE).command is None
    assert control.update(hand(175), SIZE).command == "MOVE"
    assert control.update(relaxed(340), SIZE).command == "MOVE"
    assert control.update(relaxed(390), SIZE).command is None


def test_flexing_the_index_does_not_drag_the_robot_as_the_pose_changes(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    start = robot.state.position

    def flex(ms, angle, tip):
        frame = hand(ms, tip=tip)
        points = list(frame.world_landmarks)
        dip, end = points[7:9]
        length = dist((dip.x, dip.y, dip.z), (end.x, end.y, end.z))
        points[8] = Landmark(dip.x + sin(radians(angle)) * length, dip.y - cos(radians(angle)) * length, dip.z)
        return replace(frame, world_landmarks=tuple(points))

    for ms, angle, x in ((0, 43, .46), (67, 31, .47), (134, 17, .48), (201, 0, .50), (301, 0, .50)):
        decision = control.update(flex(ms, angle, (x, .5)), SIZE)
        assert decision.command == ("MOVE" if ms == 301 else None)
        assert robot.state.position == start
    control.update(flex(370, 0, (.52, .5)), SIZE)
    end = robot.state.position
    assert end[0] > start[0]
    for ms, angle, x in ((430, 18, .49), (500, 34, .46), (570, 43, .45)):
        assert control.update(flex(ms, angle, (x, .5)), SIZE).command is None
        assert robot.state.position == end


def test_knuckle_motion_and_fist_release_do_not_feed_fingertip_displacements(robot):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    start = robot.state.position
    control.update(hand(0), SIZE)
    control.update(hand(100), SIZE)

    bent = hand(170, tip=(.55, .5), gesture="Pointing_Up", confidence=.8, command="MOVE")
    points = list(bent.world_landmarks)
    base = points[5]
    angle = radians(14)
    points[6:9] = [Landmark(base.x - (p.y - base.y) * sin(angle),
                            base.y + (p.y - base.y) * cos(angle), p.z) for p in points[6:9]]
    bent = replace(bent, world_landmarks=tuple(points))
    assert finger_pose(bent, *SIZE).pointing
    assert control.update(bent, SIZE).command is None
    assert robot.state.position == start

    control.update(hand(230, fingers=(), gesture="Closed_Fist", confidence=.8, command="PICK"), SIZE)
    for ms, x in ((280, .55), (315, .58), (350, .6), (385, .62), (455, .62)):
        control.update(hand(ms, tip=(x, .5)), SIZE)
        assert robot.state.position == start
    control.update(hand(520, tip=(.64, .5)), SIZE)
    assert robot.state.position[0] > start[0]


@pytest.mark.parametrize("label,confidence", [("Closed_Fist", .21), ("Thumb_Up", .52), ("Thumb_Down", .52)])
def test_uncertain_work_gesture_is_not_used_as_move(robot, label, confidence):
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    control.update(hand(0), SIZE)
    control.update(hand(100), SIZE)
    out = control.update(hand(175, tip=(.6, .5), gesture=label, confidence=confidence), SIZE)
    assert out.command is None and out.cursor is None
    assert robot.state.position == robot.s.start


@pytest.mark.model
@pytest.mark.parametrize("mirror,handedness", [(False, "Right"), (True, "Left")])
def test_thumb_up_with_incorrect_model_label_confirms_without_move(robot, mirror, handedness):
    fixture = Path(__file__).parent / "fixtures" / "thumbs_up.jpg"
    image = cv2.imdecode(np.frombuffer(fixture.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if mirror:
        image = cv2.flip(image, 1)
    with GestureModel() as model:
        thumb = model.recognize_bgr(image)
    assert thumb.handedness == handedness
    control = GestureControl(robot, InputMode.PATH)
    control.set_enabled(True)
    for ms in range(0, 285, 70):
        frame = (replace(thumb, timestamp_ms=ms, command=None, gesture="Thumb_Up", confidence=.43) if ms % 140
                 else replace(thumb, timestamp_ms=ms, command="MOVE", gesture="Pointing_Up"))
        out = control.update(frame, (image.shape[1], image.shape[0]))
        assert out.command == "CONFIRM" and out.cursor is None
    assert control.job.label == "REC" and robot.state.position == robot.s.start


def test_path_can_reverse_immediately_after_target_reaches_wall():
    target = PathTarget(48, 2.45)
    origin = (45.3, 24)
    assert target.update(Landmark(.5, .5, 0), SIZE, origin, 100) == origin
    for i, x in enumerate((.55, .60, .65), 1):
        target.update(Landmark(x, .5, 0), SIZE, origin, 100 + i * 35)
    at_wall = target.point
    reversed_target = target.update(Landmark(.63, .5, 0), SIZE, origin, 250)
    assert at_wall[0] <= 45.55 and reversed_target[0] < at_wall[0]


def test_short_fingertip_recoil_cannot_pull_a_settled_robot_backward():
    target = PathTarget(48, 2.45)
    position = (10., 24.)
    forward_stroke = [.5, .515, .53, .545, .56, .575, .59] + [.60] * 14
    for index, x in enumerate(forward_stroke):
        target.update(Landmark(x, .5, 0), SIZE, position, index * 50)
        position = target.next_position(position, .05, PATH_MAX_SPEED)
    settled = position
    for index in range(len(forward_stroke), len(forward_stroke) + 14):
        target.update(Landmark(.583, .5, 0), SIZE, position, index * 50)
        position = target.next_position(position, .05, PATH_MAX_SPEED)
        assert position == settled
    target.update(Landmark(.56, .5, 0), SIZE, position, (index + 1) * 50)
    assert target.next_position(position, .05, PATH_MAX_SPEED)[0] < settled[0]


def test_slow_intentional_reversal_moves_robot_by_less_than_old_reverse_dead_zone():
    target = PathTarget(48, 2.45)
    position = (10., 24.)
    samples = [.5, .52, .54, .56, .58] + [.60] * 10
    for index, x in enumerate(samples):
        target.update(Landmark(x, .5, 0), SIZE, position, index * 50)
        position = target.next_position(position, .05, PATH_MAX_SPEED)
    settled = position
    for index, x in enumerate((.5975, .595, .5925, .5925, .5925), len(samples)):
        target.update(Landmark(x, .5, 0), SIZE, position, index * 50)
        position = target.next_position(position, .05, PATH_MAX_SPEED)
    assert .05 < settled[0] - position[0] < .30


def test_fps_uses_arrival_rate_instead_of_driver_request_or_burst_intervals():
    samples = deque()
    for frame in range(31):
        # The camera alternates an early and late frame but averages 30 actual arrivals per second.
        rate = observe_rate(samples, frame / 30 + (.009 if frame % 2 else 0))
    assert rate == pytest.approx(30)


def test_open_palm_works_with_mirrored_geometry_and_places_inside_drop_zone(robot):
    from dataclasses import replace

    robot.state = replace(robot.state, position=robot.s.drop, cargo="carrying")
    ctl = GestureControl(robot, InputMode.DIRECTION)
    ctl.set_enabled(True)
    for ms in range(0, 301, 60):
        palm = hand(ms, fingers=(0, 1, 2, 3), mirror=True, gesture="Open_Palm", confidence=.49)
        out = ctl.update(palm, SIZE)
    assert out.command == "PLACE" and out.message == "Cargo placed"
    assert robot.state.cargo == "placed"
    assert dist(robot.state.position, robot.state.cargo_position) > 2.35


def test_two_thumb_ups_record_and_loop_then_thumb_down_deletes(robot, tmp_path):
    recording = tmp_path / "job.json"
    ctl = GestureControl(robot, InputMode.DIRECTION, recording)
    ctl.set_enabled(True)
    for ms in (0, 80, 160, 240, 320):
        ctl.update(hand(ms, command="CONFIRM"), SIZE)
    assert ctl.job.label == "REC"
    for ms in (370, 450, 530, 610, 690):
        ctl.update(hand(ms, bearing=0), SIZE)
    end = robot.state.position
    assert end != robot.s.start
    for ms in (740, 820, 900, 980, 1060):
        decision = ctl.update(hand(ms, command="CONFIRM"), SIZE)
    assert ctl.job.label == "LOOP", decision
    assert robot.state.position == robot.s.start
    positions = []
    for ms in range(1100, 3100, 80):
        ctl.update(missing(ms), SIZE)
        positions.append(robot.state.position)
    first_finish = positions.index(end)
    next_start = positions.index(robot.s.start, first_finish + 1)
    assert end in positions[next_start + 1:]
    for ms in (3100, 3180, 3260, 3340):
        ctl.update(hand(ms, command="CANCEL"), SIZE)
    assert ctl.enabled and not ctl.job.replaying and not recording.exists()


def test_camera_replaces_frames_during_a_blocked_server_action(robot, monkeypatch):
    reset_started, release_reset, next_frames = Event(), Event(), Event()
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    @contextmanager
    def open_test_camera(_):
        yield None, "test"

    def images(*_):
        yield 1, None, image
        if next_frames.wait(3):
            yield 2, None, image
            yield 3, None, image

    @contextmanager
    def slow_recognizer(*_):
        class Recognizer:
            def recognize_bgr(self, frame):
                release_reset.wait(3)
                return missing(int(monotonic() * 1000))
        yield Recognizer()

    def slow_reset():
        reset_started.set()
        release_reset.wait(3)

    monkeypatch.setattr("minecraft.camera_pipeline.open_camera_capture", open_test_camera)
    monkeypatch.setattr("minecraft.camera_pipeline.camera_images", images)
    monkeypatch.setattr("minecraft.camera_pipeline.GestureModel", slow_recognizer)
    monkeypatch.setattr(robot, "reset", slow_reset)
    with CameraPipeline(robot, InputMode.DIRECTION, None) as pipeline:
        try:
            pipeline.post("reset")
            assert reset_started.wait(2)
            next_frames.set()
            deadline = monotonic() + 2
            while (pipeline.image is None or pipeline.image.id != 3) and monotonic() < deadline:
                sleep(.01)
            assert pipeline.image is not None and pipeline.image.id == 3
        finally:
            release_reset.set()
            next_frames.set()


def test_camera_reopens_after_losing_frames_and_waits_for_a_fresh_start(robot, monkeypatch):
    disconnect, reconnect = Event(), Event()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    attempts = 0

    @contextmanager
    def fake_camera(_):
        nonlocal attempts
        attempts += 1
        if attempts > 1:
            reconnect.wait(3)
        yield attempts, "test"

    def fake_images(_, camera, label):
        yield 1, None, image
        if camera == 1 and disconnect.wait(3):
            raise CameraCaptureError("simulated USB disconnect")

    @contextmanager
    def no_hand_model(*_):
        yield Mock(recognize_bgr=lambda _: missing(0))

    def wait_for(predicate):
        deadline = monotonic() + 2
        while not predicate() and monotonic() < deadline:
            sleep(.01)
        assert predicate()

    monkeypatch.setattr("minecraft.camera_pipeline.open_camera_capture", fake_camera)
    monkeypatch.setattr("minecraft.camera_pipeline.camera_images", fake_images)
    monkeypatch.setattr("minecraft.camera_pipeline.GestureModel", no_hand_model)
    monkeypatch.setattr("minecraft.camera_pipeline.RECONNECT_DELAY_S", .01)
    with CameraPipeline(robot, InputMode.PATH, None) as pipeline:
        try:
            wait_for(lambda: pipeline.packet is not None)
            pipeline.post("start")
            wait_for(lambda: pipeline.view.enabled)
            disconnect.set()
            wait_for(lambda: pipeline.reconnecting and not pipeline.view.enabled)
            assert pipeline.image is None and pipeline.packet is None
            reconnect.set()
            wait_for(lambda: pipeline.packet is not None and pipeline.packet.frame.id == 2)
            assert not pipeline.reconnecting and not pipeline.view.enabled and pipeline.error is None
        finally:
            disconnect.set()
            reconnect.set()
