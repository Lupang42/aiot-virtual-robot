"""Display camera recognition in the vanilla client's sidebar and receive /trigger input."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext, suppress
import json
import re
from time import monotonic

from device.control_workspace import InputMode
from device.gesture_recognition import open_camera_frames, parse_args

from .client import ServerError
from .gesture_control import GestureControl
from .job_replay import RECORDING
from .mobius_jobs import WorkshopMobius
from .robot_controller import RobotController
from .status_chat import RobotStatusChat


HUD = "aiot_camera"
HUD_TITLE = "AIoT 카메라"
TRIGGER = "aiot_cam"
ROWS = ("mode", "recognition", "command")
POLL_INTERVAL = 0.4

GESTURES = {
    "Pointing_Up": "검지 위", "Closed_Fist": "주먹", "Open_Palm": "손바닥",
    "Thumb_Up": "엄지 위", "Thumb_Down": "엄지 아래", "Victory": "V자",
}
DIRECTIONS = {
    "UP": "↑", "UP_RIGHT": "↗", "RIGHT": "→", "DOWN_RIGHT": "↘",
    "DOWN": "↓", "DOWN_LEFT": "↙", "LEFT": "←", "UP_LEFT": "↖",
}
MESSAGES = {
    "Cargo picked up": "수거 완료",
    "Cargo placed": "배치 완료",
    "Box is out of pickup range. Move closer.": "상자 가까이 이동",
    "Face the nearby box to pick it up.": "상자를 정면으로 바라보기",
    "Already carrying the box.": "상자 운반 중",
    "The robot is not carrying cargo.": "운반 중인 물품 없음",
    "Move into the green drop station.": "녹색 배치 구역에 접근",
    "Move toward the output belt.": "출력 벨트에 접근",
    "Workspace boundary - stopped": "경계 · 정지",
    "No screen direction - stopped": "방향 불명 · 정지",
    "Movement would overlap the cargo; approach from a nearby position.": "물품 옆으로 이동",
    "Recording started": "동작 기록",
    "Recording deleted": "저장 동작 삭제",
    "Repeating recorded actions": "동작 반복 중",
    "Control ready - lower your pinky": "조작 시작 · 새끼손가락 내리기",
    "Pinky down - control paused": "조작 일시정지",
}


def component(text: str, color: str) -> str:
    # Escape Unicode so the Windows Java console can read it under any code page.
    return json.dumps({"text": text, "color": color}, separators=(",", ":"))


def recognition_rows(result, control, decision) -> tuple[tuple[str, str], ...]:
    mode = "경로"
    live = ("조작 중", "green") if control.enabled else ("대기", "yellow")
    if not result.hand_detected:
        recognition = "손 없음"
    elif result.gesture in (None, "", "None", "Unknown"):
        recognition = "손 감지"
    else:
        recognition = GESTURES.get(result.gesture, "기타 동작")
        if result.confidence is not None:
            recognition += f" {round(result.confidence * 100)}%"

    fallback = (decision.command or "정지") if control.enabled else "새끼손가락 ↑ 시작 · ↓ 일시정지"
    action = MESSAGES.get(decision.message, fallback)
    if control.enabled and decision.message == "Bring cursor onto robot to start":
        dx, dz = (tip - axis for tip, axis in zip(decision.cursor, control.robot.state.position))
        x, z = round(dx, 1), round(dz, 1)
        action = f"검지 맞추기 {x:+.1f}, {z:+.1f}"
    elif control.enabled and decision.sector and action == "MOVE":
        action = f"MOVE {DIRECTIONS[decision.sector]}"
    return ((f"{mode} · {live[0]}", live[1]), (recognition, "white"), (action, "aqua"))


class CameraHud:
    def __init__(self, robot: RobotController, player: str) -> None:
        if re.fullmatch(r"[A-Za-z0-9_]{1,16}", player) is None:
            raise ValueError("The camera HUD needs a Minecraft player name.")
        self.console = robot.workshop.console
        self.player = player
        self.selector = f"@a[name={player},limit=1]"
        self.score = re.compile(rf"(?<!\w){re.escape(player)} has (-?\d+) \[?{TRIGGER}\]?(?!\w)")
        self.next_poll = 0.0
        self.connected = False
        self.rows: tuple[tuple[str, str], ...] = ()

    @contextmanager
    def display(self):
        objectives = self.console.batch(["scoreboard objectives list"])
        listed = next((line.split(" objective(s): ", 1)[1] for line in objectives if " objective(s): " in line), "")
        existing = {HUD if entry == HUD_TITLE else entry for entry in re.findall(r"\[([^\[\]]+)\]", listed)}
        if not any("There are no objectives" in line for line in objectives) and (
            not existing or existing - {HUD, TRIGGER}
        ):
            raise ValueError("An existing scoreboard is in use. Use CAMERA PREVIEW to keep it.")
        if existing:
            self.console.batch([f"scoreboard objectives remove {name}" for name in sorted(existing)])
        created = False
        try:
            # Remove both project-only objectives even if the batch partly succeeds.
            created = True
            self.console.batch([
                f"scoreboard objectives add {HUD} dummy {component(HUD_TITLE, 'aqua')}",
                f"scoreboard objectives add {TRIGGER} trigger",
                f"scoreboard objectives modify {HUD} numberformat blank",
                *(f"scoreboard players set {row} {HUD} {len(ROWS) - i}" for i, row in enumerate(ROWS)),
                f"scoreboard players set {self.player} {TRIGGER} 0",
                f"scoreboard players enable {self.selector} {TRIGGER}",
            ])
            self.show((("카메라 연결 중", "yellow"), ("손 감지 대기", "white"), ("/trigger aiot_cam", "aqua")))
            self.console.batch([f"scoreboard objectives setdisplay sidebar {HUD}"])
            yield
        finally:
            if created:
                with suppress(ServerError):
                    self.console.batch([f"scoreboard objectives remove {TRIGGER}", f"scoreboard objectives remove {HUD}"])

    def show(self, rows: tuple[tuple[str, str], ...]) -> None:
        commands = [
            f"scoreboard players display name {name} {HUD} {component(*value)}"
            for i, (name, value) in enumerate(zip(ROWS, rows))
            if i >= len(self.rows) or self.rows[i] != value
        ]
        if commands:
            self.console.batch(commands)
            self.rows = rows

    def poll(self, control: GestureControl, now: float) -> bool:
        if now < self.next_poll:
            return True
        self.next_poll = now + POLL_INTERVAL
        lines = self.console.batch([
            f"execute if entity {self.selector} run scoreboard players get {self.player} {TRIGGER}",
            f"execute if entity {self.selector} if score {self.player} {TRIGGER} matches 0 "
            f"run scoreboard players enable {self.player} {TRIGGER}",
        ])
        score = next((match for line in lines if (match := self.score.search(line))), None)
        was_connected = self.connected
        self.connected = score is not None
        if score is None:
            if was_connected or control.enabled:
                control.set_enabled(False)
            return True
        value = int(score[1])
        if value:
            self.console.batch([f"scoreboard players set {self.player} {TRIGGER} 0",
                                f"scoreboard players enable {self.player} {TRIGGER}"])
        if value == 1:
            control.set_enabled(not control.enabled)
        elif value == 2:
            control.reset()
        return value != 5


def run_camera_hud(robot: RobotController, mode: InputMode, player: str, *, mobius=None) -> None:
    control = GestureControl(robot, mode, RECORDING)
    status_chat = RobotStatusChat(control)
    hud = CameraHud(robot, player)
    with hud.display(), (WorkshopMobius(mobius, control, "camera") if mobius else nullcontext()) as cloud:
        try:
            with open_camera_frames(parse_args([])) as frames:
                print(f"Camera HUD for {player}. Type /trigger {TRIGGER} in Minecraft to enable.", flush=True)
                next_update = 0.0
                for _, _, frame, result, _ in frames:
                    now = monotonic()
                    update_due = now >= next_update
                    if update_due and not hud.poll(control, now):
                        print("Camera HUD closed by player.", flush=True)
                        break
                    if not hud.connected:
                        if cloud:
                            cloud.tick(False)
                        if update_due:
                            next_update = now + POLL_INTERVAL
                        continue
                    width, height = frame.shape[1], frame.shape[0]
                    decision = control.update(result, (width, height))
                    if cloud:
                        cloud.tick(True)
                    status_chat.update(now)
                    if update_due:
                        hud.show(recognition_rows(result, control, decision))
                        next_update = now + POLL_INTERVAL
        except ServerError:
            raise
        except (RuntimeError, OSError):
            with suppress(ServerError):
                hud.console.batch([f"tellraw {hud.selector} {component('카메라 연결이 끊겨 로봇이 정지했습니다.', 'red')}"])
            raise
        finally:
            control.set_enabled(False)
            if cloud:
                cloud.event("control_closed")
