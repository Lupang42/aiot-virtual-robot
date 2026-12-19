import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import Mock

import pytest

from device.control_workspace import InputMode
from minecraft.camera_control import PREVIEW_SIZE, render
from minecraft.camera_pipeline import control_view
from minecraft.gesture_control import CameraDecision, GestureControl
from minecraft.mobius_jobs import MobiusJobs, MobiusJobsError, WorkshopMobius
from test_control_preview import hand
from test_minecraft_camera import robot


@contextmanager
def mock_mobius():
    rows = {"programs": {}, "robot_status": {}}

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, rsc, cin=None):
            self.send_response(status)
            self.send_header("X-M2M-RSC", rsc)
            self.end_headers()
            if cin:
                self.wfile.write(json.dumps({"m2m:cin": cin}).encode())

        def get_target(self):
            assert self.headers["X-M2M-Origin"] == "test-origin"
            assert self.headers["X-M2M-RI"]
            base, ae, container, *name = self.path.strip("/").split("/")
            assert (base, ae) == ("Mobius", "robot")
            return rows[container], name[0] if name else ""

        def do_POST(self):
            target, _ = self.get_target()
            assert self.headers["Content-Type"].endswith(";ty=4")
            cin = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["m2m:cin"]
            name = cin.get("rn", str(len(target)))
            if name in target:
                self.answer(409, "4105")
            else:
                target[name] = cin
                self.answer(201, "2001")

        def do_GET(self):
            target, name = self.get_target()
            cin = next(reversed(target.values()), None) if name == "la" else target.get(name)
            self.answer(200, "2000", cin) if cin else self.answer(404, "4004")

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield MobiusJobs(f"http://127.0.0.1:{server.server_port}/Mobius/robot/telemetry/la", "test-origin"), rows
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture
def cse():
    with mock_mobius() as mock:
        yield mock


def approve(control):
    control.job.confirm(0)
    control.job.add(240, position=(12, 24))
    control.job.add(330, action="PLACE")
    assert "Repeating" in control.job.confirm(400)
    return control.job.program_id, control.job.document()


def until(condition, update=lambda: None):
    deadline = monotonic() + 2
    while monotonic() < deadline:
        update()
        if condition():
            return
        sleep(.01)
    pytest.fail("Background operation did not complete")


def test_http_named_store_deduplicates_and_reads_cancellation(cse, robot):
    api, rows = cse
    control = GestureControl(robot, InputMode.PATH)
    program_id, job = approve(control)
    api.publish(program_id, job)
    api.publish(program_id, job)
    assert len(rows["programs"]) == 1 and api.latest()["program_id"] == program_id
    with pytest.raises(MobiusJobsError):
        api.publish(program_id, job | {"duration": 401})
    api.cancel(program_id, robot.s.tag)
    api.cancel(program_id, robot.s.tag)
    assert len(rows["programs"]) == 2
    with pytest.raises(MobiusJobsError, match="No approved"):
        api.latest()


def test_approval_read_replay_cancel_and_status_use_existing_controller(cse, robot, tmp_path):
    api, rows = cse
    control = GestureControl(robot, InputMode.PATH, tmp_path / "saved.json")
    control.set_enabled(True)
    with WorkshopMobius(api, control, "pi") as bridge:
        bridge.tick(True)
        program_id, _ = approve(control)
        until(lambda: bridge.message == "Mobius save OK", lambda: bridge.tick(True))
        assert control.job.path.is_file()
        control.job.reset_live()
        bridge.request_load()
        until(lambda: bridge.message == "Mobius read OK / repeating", lambda: bridge.tick(True))
        control.job.update(100)
        control.job.update(340)
        control.job.update(430)
        control.job.update(500)
        assert robot.state.position == (12, 24)
        control.job.delete()
        assert not control.job.replaying and not control.job.path.exists()
        until(lambda: bridge.message == "Mobius cancel OK", lambda: bridge.tick(True))
        assert control.job.cancelled(program_id)
    events = [json.loads(item["con"]) for item in rows["robot_status"].values()]
    assert any(row["event"] == "approved" and row["local_saved"] for row in events)
    assert any(row["event"] == "place" and row["result"] == "skipped" for row in events)
    assert any(row["event"] == "program_read" and row["result"] == "success" for row in events)
    assert any(row["event"] == "cycle_completed" for row in events)
    assert any(row["event"] == "program_cancel" and row["result"] == "success" for row in events)


def test_delayed_read_is_disqualified_by_link_loss_and_failure_is_explicit(robot, tmp_path):
    control = GestureControl(robot, InputMode.PATH, tmp_path / "saved.json")
    control.set_enabled(True)
    program_id, job = approve(control)
    control.job.reset_live()
    released = Event()
    api = Mock()
    api.latest.side_effect = lambda: (released.wait(1), {"program_id": program_id, "job": job})[1]
    with WorkshopMobius(api, control, "pi") as bridge:
        bridge.tick(True)
        bridge.request_load()
        bridge.tick(False)
        released.set()
        until(lambda: bridge.message == "Mobius replay request cleared", lambda: bridge.tick(True))
        assert not control.job.replaying
        api.latest.side_effect = MobiusJobsError("unavailable")
        bridge.request_load()
        until(lambda: bridge.message == "Mobius read failed", lambda: bridge.tick(True))
        assert not control.job.replaying and control.job.path.is_file()
    events = [call.args[0]["event"] for call in api.status.call_args_list]
    assert "link_lost" in events and "link_recovered" in events


def test_cancelling_loaded_mobius_program_keeps_other_local_recording(cse, robot, tmp_path):
    api, _ = cse
    path = tmp_path / "saved.json"
    local = GestureControl(robot, InputMode.PATH, path)
    local_id, _ = approve(local)
    cloud_program = GestureControl(robot, InputMode.PATH)
    cloud_id, document = approve(cloud_program)
    api.publish(cloud_id, document)
    local.job.reset_live()
    local.job.load(api.latest()["job"], program_id=cloud_id)
    local.job.delete()
    restored = GestureControl(robot, InputMode.PATH, path)
    assert restored.job.program_id == local_id and restored.job.cancelled(cloud_id)
    with pytest.raises(ValueError, match="cancelled"):
        restored.job.load(document, program_id=cloud_id)


def test_landmark_only_preview_uses_same_active_and_paused_colors(robot):
    control = GestureControl(robot, InputMode.PATH)
    decision = CameraDecision("MOVE", "Index linked - move fingertip", robot.s.start)
    paused = render(None, hand(), 10., control_view(control, decision), robot.s, remote_size=(640, 360))
    control.set_enabled(True)
    active = render(None, hand(), 10., control_view(control, decision), robot.s, remote_size=(640, 360))
    assert active.shape[:2] == PREVIEW_SIZE[::-1]
    assert (105, 220, 160) in set(map(tuple, active[334:358].reshape(-1, 3)))
    assert (80, 185, 255) in set(map(tuple, paused[334:358].reshape(-1, 3)))
