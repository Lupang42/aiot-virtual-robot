import json
import socket
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import BaseRequestHandler, ThreadingTCPServer
from threading import Event, Thread
from time import sleep
from unittest.mock import Mock

import pytest

from device.control_workspace import InputMode
from device.gesture_wire import GestureSample, decode_sample
from device.mobius_input import LatestCIN, MobiusInput, MobiusReadError, MobiusReader
from device.tas_sender import DELIMITER, LatestSender, TASConnection, TASProtocolError
from minecraft.gesture_control import GestureControl
from minecraft.humanoid_robot import Humanoid
from minecraft.robot_controller import RobotController
from minecraft.workspace import Settings, Workspace
from test_control_preview import SIZE, hand, missing


CREATED = datetime(2026, 12, 17, 10, tzinfo=timezone.utc)


def sample(seq=1, session="first", *, device="pi5", frame=None):
    frame = hand(seq * 100 + 1_000_000, bearing=0) if frame is None else frame
    return GestureSample(device, session, seq, frame, *SIZE, True)


def cin(identifier, seq, session="first", *, device="pi5", no_hand=False, age=None):
    frame = missing(seq * 100 + 1_000_000) if no_hand else None
    return LatestCIN(identifier, sample(seq, session, device=device, frame=frame).to_json(), CREATED, age)


def test_round_trip_world_landmarks_and_unclassified_geometry():
    sent = sample()
    restored = decode_sample(sent.to_json())
    assert restored == sent
    assert len(restored.frame.landmarks) == len(restored.frame.world_landmarks) == 21
    assert restored.frame.hand_detected and restored.frame.command is None
    assert restored.size == SIZE and restored.mirrored and restored.frame.handedness == "Left"


def test_round_trip_no_hand_and_image_only():
    absent = sample(frame=missing(10))
    image_only = sample(frame=hand(11, use_world=False, gesture="Pointing_Up", confidence=.9, command="MOVE"))
    assert decode_sample(absent.to_json()).frame == absent.frame
    assert decode_sample(json.loads(image_only.to_json())) == image_only


@pytest.mark.parametrize("bad", [
    {"v": True}, {"v": 2}, {"device_id": "incorrect id"}, {"seq": 0}, {"seq": False},
    {"capture_ms": -1}, {"height": "480"}, {"mirrored": 1}, {"hand_detected": False},
    {"landmarks": [[0, 0, 0]]}, {"world_landmarks": [[0, 0, float("nan")]] * 21},
    {"landmarks": [[0, 0, float("inf")]] * 21}, {"inference_ms": -1}, {"confidence": 1.1},
    {"status": "No hand"}, {"command": "PLACE"}, {"status": "Recognized", "command": "MOVE"},
])
def test_payload_rejects_malformed_input(bad):
    payload = json.loads(sample().to_json()) | bad
    with pytest.raises(ValueError):
        decode_sample(json.dumps(payload))


def test_payload_rejects_duplicate_keys_and_missing_values():
    encoded = sample().to_json()
    with pytest.raises(ValueError, match="Duplicate"):
        decode_sample('{"v":1,' + encoded[1:])
    data = json.loads(encoded)
    del data["world_landmarks"]
    with pytest.raises(ValueError, match="Incomplete"):
        decode_sample(data)


def test_latest_only_tracks_sequence_and_rejects_repeated_cins_and_frames(timed_input):
    inputs, update, _ = timed_input
    assert update(cin("old", 5)) is None
    assert update(cin("new", 6)).sample.seq == 6
    assert update(cin("new", 6), .025) is None
    assert update(cin("same-frame", 6), .025) is None
    assert update(cin("reordered", 4), .025) is None
    last = update(cin("gap", 8, no_hand=True), .125)
    assert last.sample.seq == 8 and not last.sample.frame.hand_detected
    assert inputs.metrics.duplicate_cins == inputs.metrics.duplicate_frames == inputs.metrics.out_of_order == 1
    assert inputs.metrics.missing_sequences == 1


@pytest.fixture
def timed_input():
    now = [0.]
    reader = Mock()
    inputs = MobiusInput(reader, "pi5", clock=lambda: now[0])

    def update(item, seconds=.1):
        now[0] += seconds
        reader.side_effect = None
        reader.return_value = item
        if isinstance(item, Exception):
            reader.side_effect = item
        return inputs.poll()

    return inputs, update, now


def test_old_session_and_wrong_device_are_discarded(timed_input):
    inputs, update, _ = timed_input
    assert update(cin("one", 3)) is None
    assert update(cin("two", 4)).sample.session_id == "first"
    assert update(cin("foreign", 2, "third", device="other")) is None
    assert update(cin("new-era", 1, "second")).sample.session_id == "second"
    assert update(cin("old-era", 5)) is None
    assert inputs.metrics.retired_sessions == inputs.metrics.other_devices == 1


def test_duplicate_does_not_refresh_watchdog_and_recovery_is_primed(timed_input):
    inputs, update, now = timed_input
    update(cin("a", 1))
    update(cin("b", 2))
    update(cin("b", 2), .2)
    assert inputs.fresh() is not None
    now[0] += .16
    assert inputs.fresh() is None
    # The first new CIN after an outage is an anchor, not an actionable input.
    assert update(cin("c", 7), .01) is None
    assert update(cin("d", 8)).sample.seq == 8
    assert inputs.metrics.expired == 1


def test_read_failure_and_outdated_creation_do_not_reactivate_input(timed_input):
    inputs, update, _ = timed_input
    update(cin("a", 1))
    update(cin("b", 2))
    assert update(MobiusReadError("disconnected")) is None and inputs.fresh() is None
    assert update(cin("previous", 3)) is None
    assert update(cin("old-resource", 4, age=2)) is None
    assert update(cin("new-resource", 5)).sample.seq == 5
    assert inputs.metrics.errors == inputs.metrics.stale == 1


def test_discards_bursty_delayed_sample_using_elapsed_clock_intervals(timed_input):
    inputs, update, _ = timed_input
    update(cin("a", 1))
    assert update(cin("b", 2), .27)
    assert update(cin("late", 3), .29) is None
    assert inputs.fresh() is None and inputs.metrics.stale == 1


def test_receipt_can_be_consumed_by_existing_minecraft_gesture_control(timed_input):
    _, update, _ = timed_input
    workspace = Workspace(Settings.load(), Mock(), Mock())
    workspace.ready = True
    workspace.run = Mock(return_value=["Test passed. Count: 1", "Teleported 25 entities"])
    robot = RobotController(workspace, Humanoid(workspace))
    robot.spawn()
    control = GestureControl(robot, InputMode.DIRECTION)
    control.set_enabled(True)
    update(cin("initial", 1))
    for seq in (2, 4):
        receipt = update(cin(str(seq), seq)).sample
        assert control.update(receipt.frame, receipt.size).sector == "RIGHT"
    assert robot.state.position[0] > robot.s.start[0]
    inactive = update(cin("no-hand", 5, no_hand=True)).sample
    assert control.update(inactive.frame, inactive.size).command is None
    assert robot.state.status == "idle"


@contextmanager
def serve(server):
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    with server:
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def loopback_services(*, ack_delay=0):
    """A small TAS/Mobius stand-in for exercising the actual TCP and HTTP clients."""
    rows = []

    class TASHandler(BaseRequestHandler):
        def handle(self):
            buffer = b""
            while chunk := self.request.recv(8192):
                buffer += chunk
                while DELIMITER in buffer:
                    line, _, buffer = buffer.partition(DELIMITER)
                    envelope = json.loads(line)
                    assert envelope["ctname"] == "telemetry"
                    row = {"ri": str(len(rows) + 1), "con": envelope["con"],
                           "ct": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}
                    rows.append(row)
                    sleep(ack_delay)
                    try:
                        self.request.sendall(b'{"ctname":"telemetry","con":2001}<')
                        self.request.sendall(b'EOF>')
                    except OSError:
                        return

    class HttpHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers["X-M2M-Origin"] == "test-origin"
            assert self.headers["X-M2M-RI"]
            assert self.path == "/Mobius/aiot_virtual_robot/telemetry/la"
            self.send_response(200 if rows else 404)
            self.send_header("X-M2M-RSC", "2000" if rows else "4004")
            self.end_headers()
            if rows:
                self.wfile.write(json.dumps({"m2m:cin": rows[-1]}).encode())

        def log_message(self, *_):
            pass

    with serve(ThreadingTCPServer(("127.0.0.1", 0), TASHandler)) as tcp, \
            serve(ThreadingHTTPServer(("127.0.0.1", 0), HttpHandler)) as http:
        yield tcp, http, rows


def test_real_tcp_delimiter_http_envelope_and_old_cin_on_first_connection():
    with loopback_services() as (tcp, http, _):
        sender = TASConnection("127.0.0.1", tcp, .5)
        reader = MobiusReader(f"http://127.0.0.1:{http}/Mobius/aiot_virtual_robot/telemetry/la", "test-origin")
        inputs = MobiusInput(reader.read, "pi5")
        try:
            assert reader.read() is None
            assert sender.store(sample(1).to_json()) == 2001
            assert inputs.poll() is None
            assert sender.store(sample(2).to_json()) == 2001
            assert inputs.poll().sample == sample(2)
            assert inputs.poll() is None
        finally:
            sender.close()


def test_real_tas_timeout_does_not_mean_the_cin_was_not_written():
    with loopback_services(ack_delay=.07) as (tcp, http, rows):
        sender = TASConnection("127.0.0.1", tcp, .02)
        try:
            with pytest.raises(socket.timeout):
                sender.store(sample(1).to_json())
            assert len(rows) == 1
        finally:
            sender.close()


@pytest.mark.parametrize("ack", [
    b'{"ctname":"other","con":2001}<EOF>',
    b'{"ctname":"telemetry","con":true}<EOF>',
    b'{"ctname":"telemetry","con":2001}<EOF>unexpected',
    b'not-json<EOF>',
])
def test_tas_rejects_invalid_ack(monkeypatch, ack):
    fake_socket = Mock()
    fake_socket.recv.return_value = ack
    monkeypatch.setattr(socket, "create_connection", Mock(return_value=fake_socket))
    sender = TASConnection("127.0.0.1", 3105, .5)
    with pytest.raises(TASProtocolError):
        sender.store(sample().to_json())


def test_worker_drops_backlog_and_never_retries_an_unconfirmed_frame():
    entered, release, finished = Event(), Event(), Event()
    sent = []

    def store(content):
        sent.append(decode_sample(content))
        if len(sent) == 1:
            entered.set()
            assert release.wait(1)
            raise TimeoutError("response lost")
        finished.set()
        return 2001

    client = Mock()
    client.store.side_effect = store
    with LatestSender(client, "pi5", 50., .5) as sender:
        sender.submit(hand(1000), *SIZE, True)
        try:
            assert entered.wait(1)
            for ms in range(1010, 1070, 10):
                sender.submit(hand(ms), *SIZE, True)
        finally:
            release.set()
        assert finished.wait(1)
    assert [item.seq for item in sent] == [1, 2]
    assert [item.frame.timestamp_ms for item in sent] == [1000, 1060]
    assert sender.metrics.stored == sender.metrics.timeouts == 1
    assert sender.metrics.replaced == 5
    assert client.close.call_count == 2
