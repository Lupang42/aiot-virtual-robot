"""Exercise the Minecraft bridge with synthetic Pi frames and the existing robot fixture."""

from contextlib import nullcontext
from datetime import datetime, timezone
from unittest.mock import Mock

import cv2
import pytest

from device.control_workspace import InputMode
from device.gesture_wire import GestureSample, decode_sample
from device.mobius_input import GestureReceipt, LatestCIN, MobiusInput, MobiusReadError
from minecraft.manual_control import shell
from minecraft.remote_control import RemoteDriver, RemoteFeed, RemotePoller, run_remote_control
from test_control_preview import SIZE, hand, missing
from test_minecraft_camera import robot


def work(ms, command):
    labels = {"PICK": "Closed_Fist", "PLACE": "Open_Palm", "CONFIRM": "Thumb_Up", "CANCEL": "Thumb_Down"}
    return hand(ms, fingers=(0, 1, 2, 3) if command == "PLACE" else (),
                gesture=labels[command], confidence=.9, command=command)


class Stream:
    def __init__(self, driver):
        self.driver = driver
        self.now = 1000.
        self.seq = 0
        self.session = "first"
        self.feed = RemoteFeed()

    def send(self, frame, *, size=SIZE, mirrored=True, skipped=0):
        self.now += .1
        self.seq += 1 + skipped
        sample = GestureSample("pi5", self.session, self.seq, frame, *size, mirrored)
        receipt = GestureReceipt(decode_sample(sample.to_json()), f"ri-{self.session}-{self.seq}", self.now, 31.)
        self.feed = RemoteFeed(0, receipt)
        self.driver.tick(self.feed, self.now)
        return self.driver.decision

    def arm(self, start=0):
        self.send(missing(start))
        for ms in range(start + 100, start + 401, 100):
            decision = self.send(hand(ms, fingers=(3,)))
        assert decision.command == "START"
        assert self.driver.control.enabled


def test_direction_uses_capture_time_and_duplicate_cannot_extend_freshness(robot):
    driver = RemoteDriver(robot, InputMode.DIRECTION, .35, recording=None)
    stream = Stream(driver)
    stream.arm()
    driver.control.update = Mock(wraps=driver.control.update)
    for ms in range(500, 1501, 100):
        decision = stream.send(hand(ms, bearing=0), size=(1280, 960), mirrored=False)
    assert decision.command == "MOVE" and decision.sector == "RIGHT"
    assert robot.state.position == pytest.approx((19, 24))
    sample = stream.feed.receipt.sample
    driver.control.update.assert_called_with(sample.frame, sample.size, tick_replay=False, remote_contiguous=True,
                                             control_time=stream.now)
    driver.tick(stream.feed, stream.now + .20)
    assert driver.control.update.call_count == 11
    driver.tick(stream.feed, stream.now + .36)
    assert not driver.live and driver.control.enabled
    assert not robot.robot.walking and robot.state.position == pytest.approx((19, 24))


def test_path_mirror_coordinates_and_hand_loss_do_not_jump(robot):
    driver = RemoteDriver(robot, InputMode.PATH, .35, recording=None)
    stream = Stream(driver)
    stream.arm()
    stream.send(hand(500, tip=(.30, .5), mirror=True))
    linked = stream.send(hand(600, tip=(.30, .5), mirror=True))
    assert linked.cursor == robot.s.start
    stream.send(hand(700, tip=(.26, .5), mirror=True))
    stream.send(hand(800, tip=(.22, .5), mirror=True))
    stop = robot.state.position
    assert stop[0] < robot.s.start[0] and stop[1] == robot.s.start[1]
    assert stream.send(missing(900)).command is None
    assert not robot.robot.walking
    stream.send(hand(1000, tip=(.80, .5), mirror=True))
    stream.send(hand(1100, tip=(.80, .5), mirror=True))
    assert robot.state.position == stop


def test_path_render_uses_fresh_goal_between_receipts_and_stops_at_age_limit(robot):
    driver = RemoteDriver(robot, InputMode.PATH, .35, recording=None)
    stream = Stream(driver)
    stream.arm()
    stream.send(hand(500, tip=(.40, .5)))
    stream.send(hand(600, tip=(.40, .5)))
    stream.send(hand(732, tip=(.50, .5)))
    checkpoint = robot.state.position
    goal = driver.control.path.point
    assert robot.s.start[0] < checkpoint[0] < goal[0]
    driver.tick(stream.feed, stream.now + .089)
    continued = robot.state.position
    assert checkpoint[0] < continued[0] <= goal[0]
    assert driver.applied == 8
    driver.tick(stream.feed, stream.now + .255)
    assert robot.state.position == continued and driver.control.enabled
    assert driver.decision.command is None and not robot.robot.walking
    driver.tick(stream.feed, stream.now + .356)
    assert not driver.live and driver.control.enabled and robot.state.position == continued
    stream.now += .36
    stream.send(hand(1200, tip=(.20, .5)))
    linked = stream.send(hand(1300, tip=(.20, .5)))
    assert linked.cursor == continued and robot.state.position == continued
    stream.send(hand(1400, tip=(.25, .5)))
    assert robot.state.position[0] > continued[0]

    assert stream.send(hand(1500, bearing=90, fingers=(3,))).command == "STOP"
    stopped = robot.state.position
    driver.tick(stream.feed, stream.now + .40)
    stream.now += .40
    for ms, x in ((2000, .5), (2100, .55), (2200, .6)):
        stream.send(hand(ms, tip=(x, .5)))
    assert driver.live and not driver.control.enabled and robot.state.position == stopped


def test_pick_and_place_hold_once_even_with_missing_packets(robot):
    robot.move_to((26.4, 15))
    robot.pick = Mock(wraps=robot.pick)
    robot.place = Mock(wraps=robot.place)
    driver = RemoteDriver(robot, InputMode.PATH, .35, recording=None)
    stream = Stream(driver)
    stream.arm()
    for ms in (500, 600, 700, 800):
        decision = stream.send(work(ms, "PICK"))
    assert decision.message == "Cargo picked up"
    # Capture clock gaps exceed release and movement limits, with no observed release.
    for ms in (1000, 1300, 1400, 1500, 1600):
        stream.send(work(ms, "PICK"))
        driver.tick(stream.feed, stream.now + .02)
    robot.pick.assert_called_once()
    robot.move_to((26.4, 34))
    for ms in (1700, 1800, 1900, 2000, 2100):
        decision = stream.send(work(ms, "PLACE"))
    assert decision.message == "Cargo placed"
    robot.place.assert_called_once()


def test_missing_sample_breaks_unfinished_action_hold(robot):
    robot.pick = Mock()
    stream = Stream(RemoteDriver(robot, InputMode.DIRECTION, .35, recording=None))
    stream.arm()
    for ms in (500, 600):
        stream.send(work(ms, "PICK"))
    stream.send(work(800, "PICK"), skipped=1)
    for ms in (900, 1000):
        stream.send(work(ms, "PICK"))
    robot.pick.assert_not_called()
    stream.send(work(1100, "PICK"))
    robot.pick.assert_called_once()
    stream.send(missing(1200))
    for ms in (1300, 1400, 1500, 1600):
        stream.send(work(ms, "PICK"))
    assert robot.pick.call_count == 2


def test_recording_replays_with_no_hand_and_continues_after_sender_restart(robot, tmp_path):
    filename = tmp_path / "recording.json"
    driver = RemoteDriver(robot, InputMode.DIRECTION, .35, filename)
    stream = Stream(driver)
    stream.arm()
    for ms in range(500, 801, 100):
        decision = stream.send(work(ms, "CONFIRM"))
    assert decision.message == "Recording started"
    for ms in range(900, 1501, 100):
        stream.send(hand(ms, bearing=0))
    for ms in range(1600, 1901, 100):
        stream.send(work(ms, "CONFIRM"))
    assert filename.is_file() and driver.control.job.replaying

    initial = robot.state.position
    for ms in range(2000, 2301, 100):
        stream.send(missing(ms))
    assert robot.state.position[0] > initial[0]
    driver.tick(stream.feed, stream.now + .36)
    stopped = robot.state.position
    stream.now += .40
    assert driver.control.job.replaying and driver.control.enabled and not driver.live
    assert filename.is_file() and not robot.robot.walking
    elapsed = driver.control.job._elapsed
    driver.tick(stream.feed, stream.now + 1.)
    assert robot.state.position == stopped and driver.control.job._elapsed == elapsed
    stream.now += 1.

    stream.session, stream.seq = "second", 0
    stream.send(missing(10))
    assert robot.state.position == stopped and driver.control.enabled
    assert driver.live and driver.control.job._elapsed == elapsed
    stream.send(missing(110))
    assert driver.control.job._elapsed > elapsed
    for ms in (210, 310, 410):
        stream.send(work(ms, "CANCEL"))
    assert filename.is_file() and driver.control.job.replaying
    driver.tick(stream.feed, stream.now + .05)
    assert filename.is_file()
    stream.send(work(510, "CANCEL"))
    assert not filename.exists() and not driver.control.job.replaying
    assert driver.control.enabled


def test_new_session_clears_path_and_draft_without_touching_saved_file(robot, tmp_path):
    filename = tmp_path / "recording.json"
    filename.write_text("existing file", encoding="utf-8")
    driver = RemoteDriver(robot, InputMode.PATH, .35, filename)
    stream = Stream(driver)
    stream.arm()
    for ms in range(500, 801, 100):
        stream.send(work(ms, "CONFIRM"))
    for ms, x in [(900, .5), (1000, .5), (1100, .58), (1200, .66)]:
        stream.send(hand(ms, tip=(x, .5)))
    assert driver.control.path.point is not None and driver.control.job.pending
    stopped = robot.state.position
    stream.session, stream.seq = "second", 0
    stream.send(hand(1, tip=(.15, .5)))
    assert driver.control.enabled and driver.control.path.point is None
    assert driver.control.job.record_from is None and not driver.control.job.pending
    assert robot.state.position == stopped
    assert filename.read_text(encoding="utf-8") == "existing file"


def test_fast_reconnect_resets_motion_without_disarming_in_the_same_session(robot):
    driver = RemoteDriver(robot, InputMode.DIRECTION, .35, recording=None)
    stream = Stream(driver)
    stream.arm()
    stream.send(hand(500, bearing=0))
    stream.send(hand(600, bearing=0))
    stream.send(hand(700, bearing=0))
    stopped = robot.state.position
    assert robot.robot.walking
    receipt = stream.feed.receipt
    sample = GestureSample("pi5", stream.session, stream.seq + 1, hand(800, bearing=0), *SIZE, True)
    # The worker saw a failed GET and recovered before the controller could observe an empty feed.
    driver.tick(RemoteFeed(1, GestureReceipt(sample, "after-error", receipt.received_at + .1, 31.)),
                stream.now + .1)
    assert driver.live and driver.control.enabled
    assert driver.sequence == sample.seq and robot.state.position == stopped
    assert not robot.robot.walking


@pytest.mark.parametrize("mode", [InputMode.DIRECTION, InputMode.PATH])
def test_jittered_ten_hz_with_duplicate_and_one_empty_poll_starts_and_moves(robot, mode):
    driver = RemoteDriver(robot, mode, .35, recording=None)
    now = [5000.]
    read = Mock()
    source = MobiusInput(read, "pi5", clock=lambda: now[0])
    poller = RemotePoller(source, 20)
    created = datetime(2026, 12, 17, tzinfo=timezone.utc)
    stored_ms = (0, 94, 203, 295, 409, 502, 611, 700, 805, 910, 1011, 1107, 1205, 1312, 1410, 1517, 1603)
    rows = []
    for seq, stored in enumerate(stored_ms, 1):
        # 15 FPS source, with one or two camera periods between 10 Hz sends.
        capture = 132_000 + (seq - 1) * 99 - (33 if seq % 2 == 0 else 0)
        if seq <= 2 or seq >= 16:
            frame = missing(capture)
        elif seq <= 7:
            frame = hand(capture, fingers=(3,))
        else:
            frame = hand(capture, bearing=0, tip=(.40 + (seq - 8) * .03, .5))
        sample = GestureSample("pi5", "jittered", seq, frame, *SIZE, True)
        rows.append((stored, LatestCIN(str(seq), sample.to_json(), created)))

    arm_hold = None
    for i, window_ms in enumerate(range(0, 1700, 61)):
        now[0] = 5000 + window_ms / 1000
        latest = next(row for stored, row in reversed(rows) if stored <= window_ms)

        def response():
            now[0] += (.031, .046, .032, .038)[i % 4]
            return None if window_ms == 976 else latest

        # The previous query accepted the same CIN, so one empty query supplies no new frame.
        read.side_effect = response
        poller.poll_once()
        driver.tick(poller.feed, now[0])
        if driver.decision.command == "START":
            arm_hold = driver.control.pinky_hold_ms

    assert source.metrics.empty == 1 and source.metrics.duplicate_cins > 0
    assert source.metrics.received == driver.applied and source.metrics.missing_sequences == 0
    assert arm_hold is not None and 240 <= arm_hold <= 330
    assert driver.control.enabled and driver.reason == "pinky_up" and not driver.interruptions
    assert robot.state.position[0] > robot.s.start[0] + 1 and robot.state.position[1] == robot.s.start[1]
    assert not robot.robot.walking
    stopped = robot.state.position
    driver.tick(poller.feed, now[0] + .36)
    assert driver.control.enabled and not driver.live and driver.interruptions["watchdog"] == 1
    assert robot.state.position == stopped


def test_skipped_sequence_restarts_remote_pinky_hold_without_pause(robot):
    stream = Stream(RemoteDriver(robot, InputMode.DIRECTION, .35, recording=None))
    stream.send(missing(0))
    stream.send(hand(66, fingers=(3,)))
    stream.send(hand(198, fingers=(3,)))
    stream.send(hand(264, fingers=(3,)), skipped=1)
    stream.send(hand(396, fingers=(3,)))
    stream.send(hand(462, fingers=(3,)))
    assert stream.driver.control.pinky_hold_ms == 198 and not stream.driver.control.enabled
    assert stream.send(hand(594, fingers=(3,))).command == "START"
    assert stream.driver.controller_sequence_gaps == 1


def test_consecutive_work_hold_uses_capture_time_despite_irregular_sampling(robot):
    robot.pick = Mock()
    stream = Stream(RemoteDriver(robot, InputMode.DIRECTION, .35, recording=None))
    stream.arm()
    for ms in (462, 594, 660):
        stream.send(work(ms, "PICK"))
    robot.pick.assert_not_called()
    stream.send(work(792, "PICK"))
    robot.pick.assert_called_once()
    stream.send(work(858, "PICK"))
    robot.pick.assert_called_once()


def test_explicit_http_error_resets_motion_and_keeps_control_enabled_on_recovery(robot):
    now = [20.]
    read = Mock()
    source = MobiusInput(read, "pi5", clock=lambda: now[0])
    poller = RemotePoller(source, 20)
    driver = RemoteDriver(robot, InputMode.DIRECTION, source.freshness, None)
    created = datetime(2026, 12, 17, tzinfo=timezone.utc)

    def poll(seq, frame):
        now[0] += .1
        read.side_effect = None
        sample = GestureSample("pi5", "pi", seq, frame, *SIZE, True)
        read.return_value = LatestCIN(str(seq), sample.to_json(), created)
        poller.poll_once()

    for seq in range(1, 10):
        poll(seq, missing(seq * 100) if seq <= 2 else hand(seq * 100, fingers=(3,) if seq <= 6 else (0,)))
        driver.tick(poller.feed, now[0])
    assert driver.control.enabled and robot.robot.walking
    read.side_effect = MobiusReadError("disconnected")
    poller.poll_once()
    assert poller.feed.receipt is None and poller.feed.interruption == "http_error"
    poll(10, hand(1000, fingers=(3,)))  # Baseline after reconnect.
    poll(11, hand(1100, fingers=(3,)))
    driver.tick(poller.feed, now[0])
    assert driver.live and driver.control.enabled and not robot.robot.walking
    assert driver.interruptions == {"http_error": 1} and driver.control.pinky_hold_ms == 0


def test_completed_work_gesture_requires_release_after_a_sender_restart(robot):
    robot.pick = Mock()
    driver = RemoteDriver(robot, InputMode.PATH, .35, recording=None)
    stream = Stream(driver)
    stream.arm()
    for ms in (500, 600, 700, 800):
        stream.send(work(ms, "PICK"))
    robot.pick.assert_called_once()
    driver.tick(stream.feed, stream.now + .36)
    stream.now += .36
    stream.session, stream.seq = "second", 0
    for ms in (10, 110, 210, 310):
        stream.send(work(ms, "PICK"))
    robot.pick.assert_called_once()
    stream.send(missing(410))
    stream.send(missing(510))
    for ms in (610, 710, 810, 910):
        stream.send(work(ms, "PICK"))
    assert robot.pick.call_count == 2


def test_switching_to_another_window_does_not_pause_remote_control(robot, monkeypatch):
    overlay = Mock()
    overlay.refresh.side_effect = [(True, True), (True, False), (False, False)]
    overlay.shortcuts.return_value = set()
    session = Mock(error=None)
    poller = Mock(feed=RemoteFeed())
    monkeypatch.setattr("minecraft.camera_control.preview_window", lambda **_: nullcontext(overlay))
    monkeypatch.setattr("minecraft.camera_control.render", Mock())
    monkeypatch.setattr("minecraft.remote_control.RemotePoller", lambda *_args, **_kwargs: nullcontext(poller))
    monkeypatch.setattr("minecraft.remote_control.RemoteSession", lambda *_: nullcontext(session))
    monkeypatch.setattr("minecraft.remote_control._terminal_key", lambda: "")
    monkeypatch.setattr(cv2, "imshow", Mock())
    monkeypatch.setattr(cv2, "waitKey", lambda _: -1)

    run_remote_control(robot, InputMode.PATH, MobiusInput(Mock(), "pi5"), 20)

    session.actions.put.assert_not_called()
    assert [call.args[0] for call in overlay.shortcuts.call_args_list] == [True, False]


def test_shell_accepts_only_mobius_for_gesture_input(robot, monkeypatch, capsys):
    commands = iter(["HELP", "CAMERA", "CAMERA PATH PREVIEW", "CAMERA HUD operator",
                     "MOBIUS DIRECTION", "MOBIUS", "QUIT"])
    remote = Mock()
    preview, hud = Mock(), Mock()
    monkeypatch.setattr("builtins.input", lambda: next(commands))
    monkeypatch.setattr("minecraft.remote_control.run_remote_control", remote)
    monkeypatch.setattr("minecraft.camera_control.run_camera_control", preview)
    monkeypatch.setattr("minecraft.camera_hud.run_camera_hud", hud)
    shell(robot, mobius_origin="test-origin", mobius_diagnostics=True)

    preview.assert_not_called()
    hud.assert_not_called()
    remote.assert_called_once()
    controller, mode, source, hz = remote.call_args.args
    assert controller is robot and mode == InputMode.PATH and source.device_id == "pi5" and hz == 20.
    assert remote.call_args.kwargs["diagnostics"] is True
    assert remote.call_args.kwargs["mobius"].base == "/Mobius/aiot_virtual_robot"
    output = capsys.readouterr().out
    help_line = next(line for line in output.splitlines() if line.startswith("CREATE_WORKSPACE"))
    assert "MOBIUS" in help_line and "CAMERA" not in help_line
    assert output.count("Windows camera control is disabled") == 3
