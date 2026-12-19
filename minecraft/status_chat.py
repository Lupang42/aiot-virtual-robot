"""Announce robot state changes to players near the workshop."""

import json

from .gesture_control import GestureControl
from .workspace import coords


LABELS = {
    "moving": "이동 중",
    "pick": "집기",
    "complete": "놓기",
    "repeating": "반복 중",
    "idle": "정지",
}
STOP_DELAY_S = .3


class RobotStatusChat:
    def __init__(self, control: GestureControl) -> None:
        self.control = control
        self.previous = "idle"
        self.stopped_at: float | None = None

    def update(self, now: float) -> None:
        control = self.control
        robot = control.robot
        if not control.enabled:
            status = "idle"
        elif control.job.replaying:
            status = "repeating"
        elif robot.state.status in ("pick", "complete"):
            status = robot.state.status
        elif robot.robot.walking:
            status = "moving"
        else:
            status = "idle"

        if status == self.previous:
            self.stopped_at = None
            return
        if status == "idle":
            if self.previous not in ("moving", "repeating"):
                self.previous = status
                return
            if self.stopped_at is None:
                self.stopped_at = now
            if now - self.stopped_at < STOP_DELAY_S:
                return

        settings = robot.s
        center = coords(settings.world((settings.size / 2, settings.size / 2)))
        component = json.dumps({"text": f"[로봇] {LABELS[status]}", "color": "gray"}, ensure_ascii=True)
        robot.workshop.run([f"execute positioned {center} run tellraw @a[distance=..{settings.size * 2}] {component}"])
        self.previous = status
        self.stopped_at = None
