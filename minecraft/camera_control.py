"""Stream camera video and recognition in a compact, separate preview."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, suppress
from functools import lru_cache
from pathlib import Path
import os
import sys

import cv2
import numpy as np

from device.control_workspace import InputMode
from device.gesture_recognition import GestureFrame, GestureStatus, draw_hand, landmark_to_pixel, parse_args

from .camera_pipeline import CameraPipeline, CameraView
from .job_replay import RECORDING
from .robot_controller import PICK_DISTANCE, RobotController, heading
from .workspace import Settings


WINDOW = "AIoT Camera"
PREVIEW_SIZE = 444, 417
WAITING = GestureFrame(0, GestureStatus.NO_HAND, None, None, None, (), 0.0)
WAITING_IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)
ACTION_LOG_MESSAGES = {
    "Recording started": ("동작 기록 시작", "Action log started"),
    "Recording deleted": ("저장한 동작 기록 삭제", "Action log deleted"),
    "Start recording before picking up the input box": ("상자를 집기 전에 동작 기록을 시작하세요", "Start the action log before picking up the box"),
    "Could not update saved recording": ("동작 기록을 저장하지 못했습니다", "Could not update the action log"),
}


@lru_cache(maxsize=1)
def korean_font():
    path = (Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "malgun.ttf" if sys.platform == "win32"
            else Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    if path.is_file():
        with suppress(cv2.error):
            return cv2.FontFace(str(path))
    return None


def render(frame, result, fps, view: CameraView, settings: Settings, inference_fps=None, *, remote_size=None):
    width, height = PREVIEW_SIZE
    video_height = 333
    panel = np.full((height, width, 3), (24, 22, 19), dtype=np.uint8)
    if remote_size is None:
        camera = cv2.resize(frame, (width, video_height))
        draw_hand(camera, result)
    else:
        camera = np.full((video_height, width, 3), (34, 31, 28), dtype=np.uint8)
        factor = min(width / remote_size[0], video_height / remote_size[1])
        draw_width, draw_height = (max(1, round(dimension * factor)) for dimension in remote_size)
        origin_x, origin_y = (width - draw_width) // 2, (video_height - draw_height) // 2
        surface = camera[origin_y:origin_y + draw_height, origin_x:origin_x + draw_width]
        draw_hand(surface, result)
    panel[:video_height] = camera
    color = (105, 220, 160) if view.enabled else (80, 185, 255)
    decision = view.decision

    def label(line, x, y, size=0.47, ink=(232, 232, 232)):
        cv2.putText(panel, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)

    def action_log_label(korean, english, x, y, ink=(232, 232, 232)):
        font = korean_font()
        if font is not None:
            cv2.putText(panel, korean, (x, y), ink, font, 16)
        else:
            label(english, x, y, 0.43, ink)

    if view.mode == InputMode.PATH:
        left, top, side = 322, 209, 111
        scale = side / settings.size

        def pixel(point):
            return round(left + point[0] * scale), round(top + point[1] * scale)

        cv2.rectangle(panel, (left, top), (left + side, top + side), (58, 56, 52), -1)
        cv2.rectangle(panel, (left, top), (left + side, top + side), (188, 188, 188))
        for first, second in zip(view.path, view.path[1:]):
            cv2.line(panel, pixel(first), pixel(second), (180, 151, 85), 1, cv2.LINE_AA)
        box = None
        if view.lanes:
            for lane, ink in zip(view.lanes, ((65, 162, 240), (100, 210, 145))):
                _, z = lane.station
                cv2.line(panel, pixel((lane.left, z)), pixel((lane.right, z)), ink, 4)
            if view.output_box is not None:
                cv2.circle(panel, pixel(view.output_box), 3, (190, 235, 205), -1)
            box = view.input_box if view.state.cargo == "ground" else view.state.cargo_position
        elif view.state.cargo != "carrying":
            cv2.circle(panel, pixel(settings.drop), round(settings.drop_radius * scale), (100, 210, 145), 1)
            box = view.state.cargo_position or (settings.pickup if view.state.cargo == "ground" else settings.drop)
        if box is not None:
            cv2.circle(panel, pixel(box), round(min(settings.pick_radius, PICK_DISTANCE * settings.robot_scale) * scale),
                       (70, 180, 250), 1)
            cv2.rectangle(panel, (pixel(box)[0] - 2, pixel(box)[1] - 2),
                          (pixel(box)[0] + 2, pixel(box)[1] + 2), (70, 180, 250), -1)
        forward = tuple(p + d * 3.4 for p, d in zip(view.state.position, heading(view.state.yaw)))
        cv2.line(panel, pixel(view.state.position), pixel(forward), (250, 215, 120), 1, cv2.LINE_AA)
        cv2.circle(panel, pixel(view.state.position), 5, (250, 215, 120), -1)
        if decision.cursor is not None:
            cv2.line(panel, pixel(view.state.position), pixel(decision.cursor), (120, 220, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(panel, pixel(decision.cursor), (120, 220, 255), cv2.MARKER_CROSS, 9, 1)
            if result.index_tip:
                if remote_size is None:
                    tip = landmark_to_pixel(result.index_tip, width, video_height)
                else:
                    tip = landmark_to_pixel(result.index_tip, draw_width, draw_height)
                    if tip is not None:
                        tip = (tip[0] + origin_x, tip[1] + origin_y)
                if tip is not None:
                    cv2.circle(panel, tip, 12, (120, 220, 255), 2, cv2.LINE_AA)
                    cv2.rectangle(panel, (10, 12), (128, 36), (30, 30, 30), -1)
                    label("INDEX LINKED", 17, 29, 0.42, (120, 220, 255))

    mode = "Direction" if view.mode == InputMode.DIRECTION else "Path"
    status = "ACTIVE" if view.enabled else "PAUSED"
    command = decision.command or "--"
    confidence = f" {result.confidence:.0%}" if result.confidence is not None else ""
    gesture = "Detecting..." if result is WAITING else ((result.gesture or "Hand detected") + confidence
                                                       if result.hand_detected else "No hand")
    label(f"{status}  {mode}   {command}  {decision.sector or ''}", 10, 353, 0.56, color)
    cargo = view.state.cargo
    if view.lanes:
        if cargo == "ground":
            cargo = "ready" if view.input_box == view.lanes[0].station else "incoming"
        cargo += f" / Out {view.delivered}"
    label(f"{gesture}   |   Cargo: {cargo}", 10, 373)
    if view.job == "REC":
        action_log_label("동작 기록", "Action log", 326, 353, (100, 220, 255))
    elif view.job:
        label(view.job, 326, 353, 0.53, (100, 220, 255))
    if remote_size is not None:
        label("PI LANDMARKS", 315, 22, 0.43)
        if result.index_tip is not None:
            label(f"Index {result.index_tip.x:.2f}, {result.index_tip.y:.2f}", 10, 57, 0.42)
        if fps is not None:
            label(f"RX {fps:.1f} Hz", 335, 373, 0.39)
            label(f"Pi AI {result.inference_ms:.1f} ms", 315, 41, 0.38)
    elif fps is not None:
        text = f"Cam {fps:.0f}"
        if inference_fps is not None:
            text += f" / AI {inference_fps:.0f}"
        label(text, 330, 373, 0.38)
    if decision.message in ACTION_LOG_MESSAGES:
        action_log_label(*ACTION_LOG_MESSAGES[decision.message], 10, 392)
    else:
        label(decision.message[:55], 10, 392, 0.43)
    if view.cloud_message:
        label(view.cloud_message[:53], 10, 315, 0.40, (100, 220, 255))
    label("Pinky up Start / down Pause    Ctrl+F7 Close" if sys.platform == "win32"
          else "Pinky up Start / down Pause    Q Close", 10, 410, 0.40)
    return panel


def run_camera_control(robot: RobotController, mode: InputMode, camera_index: int = 0,
                       camera_fps: float = 30.0, camera_backend: str | None = None, *, mobius=None) -> None:
    backend = camera_backend or ("dshow" if sys.platform == "win32" else "auto")
    camera_args = parse_args(["--camera", str(camera_index), "--backend", backend])
    camera_args.fps = camera_fps
    camera_args.fourcc = "MJPG" if backend == "dshow" else None
    try:
        # Clear this project's previous in-game display if a HUD session was interrupted.
        robot.workshop.console.batch(["scoreboard objectives remove aiot_cam",
                                      "scoreboard objectives remove aiot_camera"])
        with ExitStack() as resources:
            overlay = resources.enter_context(preview_window())
            pipeline = CameraPipeline(robot, mode, RECORDING, camera_args, focused=not overlay)
            if mobius:
                pipeline.attach_mobius(resources, mobius)
            resources.enter_context(pipeline)
            print("Camera ready and paused. Pinky up to start, down to pause. "
                  + ("Ctrl+F7 closes the preview." if overlay else "Q closes the preview."), flush=True)
            previous = None
            had_focus = False
            while True:
                if pipeline.error is not None:
                    raise pipeline.error
                active = True
                if overlay:
                    opened, active = overlay.refresh()
                    if not opened:
                        break
                    if active != had_focus:
                        pipeline.post("focus" if active else "blur")
                    if not active:
                        previous = None
                    had_focus = active
                    actions = overlay.shortcuts(active)
                    if "close" in actions:
                        break
                    for action in ("start", "reset", "play", "cloud", "upload"):
                        if action in actions:
                            pipeline.post(action)
                image, packet, view = pipeline.image, pipeline.packet, pipeline.view
                current = (image.id if image else None, packet.frame.id if packet else None, view)
                if current != previous and (not overlay or active or not overlay.game):
                    result = packet.result if image and packet and abs(image.at - packet.frame.at) <= .10 else WAITING
                    cv2.imshow(WINDOW, render(image.frame if image else WAITING_IMAGE, result,
                                              image.fps if image else None, view, robot.s, packet.fps if packet else None))
                    previous = current
                key = cv2.waitKey(8) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if not overlay and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 0:
                    break
                action = preview_action(key)
                if action:
                    pipeline.post(action)
            print("Camera preview closed.", flush=True)
    except cv2.error as exc:
        raise RuntimeError(f"OpenCV could not continue camera control: {exc}") from exc


def close_window() -> None:
    with suppress(cv2.error):
        cv2.destroyWindow(WINDOW)


@contextmanager
def preview_window(*, docked: bool = True):
    with ExitStack() as resources:
        overlay = None
        if sys.platform == "win32":
            from .windows_preview import WindowsPreview

            overlay = WindowsPreview(docked=docked)
            resources.callback(overlay.restore)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE if docked else cv2.WINDOW_NORMAL)
        resources.callback(close_window)
        if not docked:
            cv2.resizeWindow(WINDOW, *PREVIEW_SIZE)
        if overlay:
            overlay.attach(WINDOW)
        yield overlay


def preview_action(key: int) -> str | None:
    if key == 32:
        return "start"
    if 0 <= key < 128:
        return {"r": "reset", "c": "clear", "p": "play", "m": "cloud", "u": "upload"}.get(chr(key).lower())
    return None
