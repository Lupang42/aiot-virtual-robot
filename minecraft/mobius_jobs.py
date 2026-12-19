"""Use the existing oneM2M containers for approved programs and robot events."""

from __future__ import annotations

import http.client
import json
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from queue import Empty, Full, Queue, SimpleQueue
from threading import Thread
from urllib.parse import urlsplit
from uuid import uuid4

from .job_replay import PROGRAM_ID

MAX_BODY = 4 * 1024 * 1024


class MobiusJobsError(RuntimeError):
    pass


class MobiusJobs:
    def __init__(self, telemetry_url: str, origin: str, timeout: float = .7):
        self.url = urlsplit(telemetry_url)
        self.base = self.url.path.rsplit("/", 2)[0]
        self.origin, self.timeout = origin, timeout

    def _request(self, method: str, path: str, data: dict | None = None) -> tuple[int, str | None, bytes]:
        factory = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        connection = factory(self.url.hostname, self.url.port, timeout=self.timeout)
        headers = {"Accept": "application/json", "X-M2M-Origin": self.origin, "X-M2M-RI": uuid4().hex,
                   "X-M2M-RVI": "2a", "Cache-Control": "no-cache"}
        body = None
        if data is not None:
            headers["Content-Type"] = "application/vnd.onem2m-res+json;ty=4"
            body = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
            if len(body) > MAX_BODY:
                raise MobiusJobsError("CIN exceeds the local size limit")
        try:
            connection.request(method, f"{self.base}/{path}", body, headers)
            response = connection.getresponse()
            body = response.read(MAX_BODY + 1)
            if len(body) > MAX_BODY:
                raise MobiusJobsError("CIN response exceeds the local size limit")
            return response.status, response.getheader("X-M2M-RSC"), body
        except (http.client.HTTPException, OSError) as error:
            raise MobiusJobsError(f"HTTP request failed ({type(error).__name__})") from error
        finally:
            connection.close()

    def _get(self, path: str) -> dict | None:
        status, code, body = self._request("GET", path)
        if status == 404 and code in ("4004", None):
            return None
        if status != 200 or code not in (None, "2000"):
            raise MobiusJobsError(f"GET {status} / {code or 'missing RSC'}")
        try:
            content = json.loads(body)["m2m:cin"]["con"]
            value = json.loads(content) if isinstance(content, str) else content
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            return value
        except (KeyError, TypeError, ValueError, RecursionError) as error:
            raise MobiusJobsError("Invalid Mobius CIN content") from error

    def _store(self, container: str, value: dict, name: str | None = None) -> None:
        encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        cin = {"cnf": "application/json:0", "con": encoded}
        if name:
            cin["rn"] = name
        status, code, _ = self._request("POST", container, {"m2m:cin": cin})
        if status == 201 and code == "2001":
            return
        if name and (status == 409 or code == "4105") and self._get(f"{container}/{name}") == json.loads(encoded):
            return
        raise MobiusJobsError(f"POST {status} / {code or 'missing RSC'}")

    def publish(self, program_id: str, job: dict) -> None:
        self._store("programs", {"v": 1, "program_id": program_id, "approved": True, "job": job},
                    f"program-{program_id}")

    def cancel(self, program_id: str, workspace: str) -> None:
        self._store("programs", {"v": 1, "program_id": program_id, "approved": False, "workspace": workspace},
                    f"cancel-{program_id}")

    def latest(self) -> dict:
        value = self._get("programs/la")
        if not value or value.get("approved") is not True:
            raise MobiusJobsError("No approved latest Mobius program")
        program_id = value.get("program_id")
        if (type(value.get("v")) is not int or value["v"] != 1 or not isinstance(program_id, str)
                or not PROGRAM_ID.fullmatch(program_id) or not isinstance(value.get("job"), dict)
                or value["job"].get("program_id") != program_id):
            raise MobiusJobsError("Invalid Mobius program")
        if self._get(f"programs/cancel-{program_id}") is not None:
            raise MobiusJobsError("Mobius program was cancelled")
        return value

    def status(self, value: dict) -> None:
        self._store("robot_status", value)


@dataclass(frozen=True)
class Result:
    operation: str
    program_id: str | None
    error: str | None = None
    program: dict | None = None


class WorkshopMobius:
    """Bridge one control session to independent program and status HTTP workers."""

    def __init__(self, api: MobiusJobs, control, source: str):
        self.api, self.control, self.source = api, control, source
        self.job = control.job
        self.job.listener = self.event
        self.programs = SimpleQueue()
        self.events = Queue(maxsize=100)
        self.results = SimpleQueue()
        self.workers = (Thread(target=self._program_worker, name="mobius-programs", daemon=True),
                        Thread(target=self._status_worker, name="mobius-status", daemon=True))
        self.last_state = None
        self.link = False
        self.loading: int | None = None
        self.cancelled_ids: set[str] = set()
        self.message = ""
        self.dropped = 0
        self.session_id = uuid4().hex
        self.sequence = 0

    def __enter__(self):
        for worker in self.workers:
            worker.start()
        return self

    def __exit__(self, *_):
        self.job.listener = None
        self.programs.put(None)
        self.workers[0].join(timeout=1.5)
        self.loading = -1
        self._drain_results()
        try:
            self.events.put_nowait(None)
        except Full:
            with suppress(Empty):
                self.events.get_nowait()
                self.dropped += 1
            self.events.put_nowait(None)
        self.workers[1].join(timeout=1.5)
        if self.dropped or any(worker.is_alive() for worker in self.workers):
            print(f"Mobius background delivery incomplete at close (dropped={self.dropped})", flush=True)

    def _program_worker(self):
        while (item := self.programs.get()) is not None:
            operation, program_id, document = item
            try:
                if operation == "save":
                    self.api.publish(program_id, document)
                elif operation == "cancel":
                    self.api.cancel(program_id, document)
                else:
                    self.results.put(Result(operation, None, program=self.api.latest()))
                    continue
                self.results.put(Result(operation, program_id))
            except (MobiusJobsError, ValueError) as error:
                self.results.put(Result(operation, program_id, str(error)))

    def _status_worker(self):
        last_failure = None
        while (value := self.events.get()) is not None:
            try:
                self.api.status(value)
                last_failure = None
            except MobiusJobsError as error:
                if str(error) != last_failure:
                    print(f"Mobius robot_status failed: {error}", flush=True)
                    last_failure = str(error)

    def event(self, event: str, **detail):
        robot = self.control.robot
        self.sequence += 1
        value = {"v": 1, "event": event, "session_id": self.session_id, "seq": self.sequence,
                 "at": datetime.now(timezone.utc).isoformat(), "workspace": robot.s.tag,
                 "input": self.source, "link": self.link, "active": self.control.enabled,
                 "robot": asdict(robot.state), "walking": robot.robot.walking, "job": self.job.label,
                 "program_id": self.job.program_id, "out": robot.belts.delivered if robot.belts else 0,
                 **detail}
        try:
            self.events.put_nowait(value)
        except Full:
            self.dropped += 1
        if event == "approved":
            self.save()
        elif event == "cancelled" and (program_id := detail["cancelled_id"]):
            self.cancelled_ids.add(program_id)
            self.programs.put(("cancel", program_id, robot.s.tag))
            self.message = "Mobius cancellation pending"

    def save(self):
        if not self.job.program_id or self.job.external or not self.job.steps:
            return
        self.programs.put(("save", self.job.program_id, self.job.document()))
        self.message = "Mobius save pending"

    def request_load(self):
        if self.loading is not None:
            return
        if not self.link or not self.control.enabled or self.job.label in ("REC", "LOOP", "RETURN"):
            self.message = "Enable idle control before Mobius replay"
            return
        self.loading = self.job.revision
        self.message = "Reading Mobius program"
        self.programs.put(("read", None, None))

    def tick(self, link: bool):
        robot = self.control.robot
        self.link = link
        if not link or not self.control.enabled:
            # Keep one in-flight request until its result arrives, but disqualify it.
            if self.loading is not None:
                self.loading = -1
        state = (link, self.control.enabled, self.job.label, self.job.program_id, robot.state.cargo,
                 robot.robot.walking, robot.belts.delivered if robot.belts else 0)
        if state != self.last_state:
            previous_link = self.last_state[0] if self.last_state else None
            event = "state_changed"
            if previous_link is not None and previous_link != link:
                event = "link_recovered" if link else "link_lost"
            self.event(event, previous_link=previous_link)
            self.last_state = state
        self._drain_results()

    def _drain_results(self):
        while True:
            try:
                result = self.results.get_nowait()
            except Empty:
                return
            if result.operation == "read":
                self._apply_read(result)
            else:
                self.message = f"Mobius {result.operation} " + ("failed" if result.error else "OK")
                self.event(f"program_{result.operation}", related_program_id=result.program_id,
                           result="failed" if result.error else "success", detail=result.error)
                print(self.message + (f": {result.error}" if result.error else ""), flush=True)

    def _apply_read(self, result: Result):
        current = self.loading == self.job.revision and self.link and self.control.enabled
        self.loading = None
        if not current or self.job.label in ("REC", "LOOP", "RETURN"):
            self.message = "Mobius replay request cleared"
            return
        program = result.program
        try:
            if result.error:
                raise ValueError(result.error)
            program_id = program["program_id"]
            if program_id in self.cancelled_ids:
                raise ValueError("Program was cancelled")
            if (program["job"].get("conveyors") is True) != (self.control.robot.belts is not None):
                raise ValueError("Saved program uses a different workshop layout")
            self.job.load(program["job"], program_id=program_id)
            self.control._stop_motion()
            self.job.start()
        except (KeyError, TypeError, ValueError) as error:
            self.message = "Mobius read failed"
            self.event("program_read", result="failed", detail=str(error))
            print(f"{self.message}: {error}", flush=True)
            return
        self.message = "Mobius read OK / repeating"
        self.event("program_read", result="success")
        print(f"{self.message} {program_id}", flush=True)
