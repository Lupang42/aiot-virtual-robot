"""Run the camera and both robot movement modes in a single OpenCV window."""

from __future__ import annotations

import csv
import sys
from contextlib import ExitStack

import cv2
import numpy as np

from .control_validation import FIELDS, ControlTrials
from .control_workspace import ControlFrame, InputMode, Workshop, WorkshopSettings
from .finger_pose import FingerSettings
from .gesture_recognition import (
    CSV_FIELDS, camera_parser, draw_hand, landmark_to_pixel, open_camera_frames,
    open_csv_log, parse_args, write_csv_row,
)


WINDOW = "AIoT Virtual Robot - Control Workbench"
TEXT = (238, 244, 239)
MUTED = (170, 188, 178)
CYAN = (220, 220, 70)
GOLD = (78, 201, 255)
GREEN = (138, 219, 93)
PANEL = (32, 39, 36)


def text(canvas, value, position, scale=0.55, color=TEXT, weight=1):
    cv2.putText(canvas, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def draw_workshop(canvas, workshop: Workshop, state: ControlFrame) -> None:
    columns, rows = workshop.bounds
    scale = min(512 / columns, 440 / rows)
    ox = round(885 - columns * scale / 2)
    oy = round(345 - rows * scale / 2)

    def pixel(point):
        return round(ox + point[0] * scale), round(oy + point[1] * scale)

    end = pixel(workshop.bounds)
    cv2.rectangle(canvas, (ox, oy), end, (37, 47, 42), -1)
    for x in range(1, columns):
        cv2.line(canvas, pixel((x, 0)), pixel((x, rows)), (55, 67, 58), 1)
    for y in range(1, rows):
        cv2.line(canvas, pixel((0, y)), pixel((columns, y)), (55, 67, 58), 1)
    cv2.rectangle(canvas, (ox, oy), end, (107, 126, 113), 1)

    zones = ((workshop.start, "START", MUTED), (workshop.pickup, "ITEM", GOLD), (workshop.target, "DROP", GREEN))
    for point, label, color in zones:
        cx, cy = pixel(point)
        radius = max(7, round(workshop.target_radius * scale))
        cv2.circle(canvas, (cx, cy), radius, color, 1, cv2.LINE_AA)
        text(canvas, label, (cx - 18, cy + radius + 13), 0.36, color)
    cx, cy = pixel(workshop.pickup)
    cv2.rectangle(canvas, (cx - 6, cy - 6), (cx + 6, cy + 6), GOLD, -1)

    for segment in workshop.path.segments[-120:]:
        if len(segment) > 1:
            cv2.polylines(canvas, [np.int32([pixel(p.filtered) for p in segment[-1800:]])], False, (113, 108, 69), 1, cv2.LINE_AA)
    for segment in workshop.trails[-120:]:
        cv2.polylines(canvas, [np.int32([pixel(p) for p in segment[-1800:]])], False, GREEN, 2, cv2.LINE_AA)
    if state.sample is not None:
        cv2.circle(canvas, pixel(state.sample.raw), 6, GOLD, 1, cv2.LINE_AA)

    image_position = pixel(state.position)
    cv2.circle(canvas, image_position, 11, (19, 26, 24), -1, cv2.LINE_AA)
    cv2.circle(canvas, image_position, 8, CYAN, -1, cv2.LINE_AA)
    if state.heading is not None:
        dx, dy = state.heading
        target = round(image_position[0] + dx * 25), round(image_position[1] + dy * 25)
        cv2.arrowedLine(canvas, image_position, target, CYAN, 2, cv2.LINE_AA, tipLength=0.35)


def render(frame, result, state: ControlFrame, workshop: Workshop, trials: ControlTrials, fps):
    height, width = frame.shape[:2]
    draw_hand(frame, result)
    if state.angle is not None:
        mcp = landmark_to_pixel(result.landmarks[5], width, height)
        tip = landmark_to_pixel(result.landmarks[8], width, height)
        if mcp is not None and tip is not None:
            cv2.arrowedLine(frame, mcp, tip, GOLD, 2, cv2.LINE_AA, tipLength=0.28)

    canvas = np.full((752, 1180, 3), (23, 29, 26), dtype=np.uint8)
    cv2.rectangle(canvas, (26, 82), (592, 610), PANEL, -1)
    cv2.rectangle(canvas, (612, 82), (1154, 610), PANEL, -1)
    cv2.rectangle(canvas, (26, 625), (1154, 728), PANEL, -1)
    text(canvas, "Robot Control Workbench", (26, 49), 0.93, TEXT, 2)
    title = "1  PATH DRAWING" if state.mode == InputMode.PATH else "2  DIRECTION CONTROL"
    text(canvas, title, (670, 44), 0.66, CYAN, 2)
    fps_text = f"{fps:.1f}" if fps is not None else "--"
    text(canvas, f"FPS {fps_text}   AI {result.inference_ms:.1f} ms", (962, 44), 0.50, MUTED)
    text(canvas, "CAMERA", (44, 110), 0.52, MUTED)
    text(canvas, "WORKSHOP", (630, 110), 0.52, MUTED)

    fit = min(530 / width, 393 / height)
    resized = cv2.resize(frame, (max(1, round(width * fit)), max(1, round(height * fit))))
    h, w = resized.shape[:2]
    left, top = 44 + (530 - w) // 2, 124 + (393 - h) // 2
    canvas[124:517, 44:574] = (17, 22, 19)
    canvas[top:top + h, left:left + w] = resized
    conf = f"{result.confidence:.2f}" if result.confidence is not None else "--"
    text(canvas, f"AI {result.gesture or '--'}  {conf}   Hand {result.handedness or '--'}", (44, 542), 0.54)
    pose = "extended" if state.pose.index_extended else ("bent" if state.pose.valid else "--")
    isolated = "yes" if state.pose.pointing else "no"
    text(canvas, f"Index {pose}   Isolated {isolated}   Finger aim {state.sector or '--'}", (44, 565), 0.49, MUTED)
    text(canvas, f"Baseline {state.baseline_command or '--'}    Command {state.final_command or '--'}",
         (44, 591), 0.57, GREEN if state.final_command else TEXT, 2)
    draw_workshop(canvas, workshop, state)
    x, y = state.position
    text(canvas, f"Robot ({x:.2f}, {y:.2f})   |   {'Moving' if state.moving else 'Stopped'}",
         (630, 588), 0.51)

    status = f"RECORDING {trials.trial_id}" if trials.active else "PRACTICE"
    text(canvas, f"{status}  |  {trials.scenario_index + 1}/{len(trials.scenarios)}  {trials.scenario.name}  |  Hand {trials.user_hand}",
         (44, 651), 0.58, GOLD if trials.active else CYAN, 2)
    cue = trials.scenario.cue
    if not trials.active and state.reason == "Align cursor with robot to join":
        cue = state.reason
    text(canvas, cue, (44, 675), 0.53)
    text(canvas, state.reason, (740, 675), 0.51, MUTED)
    text(canvas, "1/2 Mode   R Reset   C Clear trails   N/P Scenario   H Hand   Space Start/End   T Transition   X Discard   Q/Esc Quit",
         (44, 709), 0.48, MUTED)
    return canvas


def handle_key(key: int, workshop: Workshop, trials: ControlTrials) -> bool:
    if key == 27:
        return False
    key = chr(key).lower()
    if key == "q":
        return False
    if key == " ":
        trials.toggle()
    elif key == "t":
        trials.transition()
    elif key == "x":
        trials.discard()
    elif not trials.active:
        if key in ("1", "2"):
            mode = InputMode.PATH if key == "1" else InputMode.DIRECTION
            if mode != workshop.mode:
                workshop.set_mode(mode)
                trials.scenario_index = 0
        elif key in ("n", "p"):
            trials.change_scenario(1 if key == "n" else -1)
        elif key == "h":
            trials.change_hand()
        elif key == "r":
            workshop.reset()
        elif key == "c":
            workshop.clear_paths()
    return True


def run_preview(args, workshop: Workshop) -> None:
    with ExitStack() as operations:
        frames = operations.enter_context(open_camera_frames(args))
        out = operations.enter_context(open_csv_log(args.log_dir, "control_trials"))
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        print(f"Control CSV: {out.name}", flush=True)
        trials = ControlTrials(writer, workshop, args.mirror)
        raw_writer = None
        if args.log:
            raw = operations.enter_context(open_csv_log(args.log_dir))
            raw_writer = csv.writer(raw)
            raw_writer.writerow(CSV_FIELDS)
            print(f"Raw gesture CSV: {raw.name}", flush=True)
        if args.display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            operations.callback(cv2.destroyAllWindows)
            cv2.resizeWindow(WINDOW, 1180, 752)

        frame_id = 0
        for frame_id, captured_at, frame, result, fps in frames:
            height, width = frame.shape[:2]
            state = workshop.update(result, (width, height))
            trials.record(frame_id, captured_at, result, state, fps)
            if raw_writer is not None:
                write_csv_row(raw_writer, captured_at, frame_id, result, fps)
            if args.display:
                cv2.imshow(WINDOW, render(frame, result, state, workshop, trials, fps))
                if not handle_key(cv2.waitKey(1) & 0xFF, workshop, trials):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    print(f"Processed {frame_id} frame(s) in {workshop.mode.value} mode.", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = camera_parser(__doc__)
    parser.add_argument("--mode", choices=("path", "direction"), default="path")
    parser.add_argument("--grid-cols", type=int, default=20)
    parser.add_argument("--grid-rows", type=int, default=20)
    parser.add_argument("--speed", type=float, default=5.0, help="direction speed in grid cells per second")
    parser.add_argument("--path-speed", type=float, default=22.0, help="max path-following speed in grid cells per second")
    parser.add_argument("--path-smoothing", type=float, default=0.65, help="current sample weight (1 disables smoothing)")
    parser.add_argument("--angle-hysteresis", type=float, default=7.0, help="additional direction retention in degrees")
    parser.add_argument("--min-projection", type=float, default=0.30, help="projected index length / projected palm scale")
    parser.add_argument("--min-plane-fraction", type=float, default=0.45, help="projected length / depth-aware index length")
    parser.add_argument("--index-bend", type=float, default=35.0, help="maximum index joint deflection in degrees")
    parser.add_argument("--index-reach", type=float, default=0.88, help="minimum index endpoint / chain length")
    parser.add_argument("--curl-bend", type=float, default=45.0, help="minimum curl joint deflection in degrees")
    parser.add_argument("--curl-reach", type=float, default=0.80, help="maximum curled finger endpoint / chain length")
    parser.add_argument("--min-bone-ratio", type=float, default=0.035, help="minimum usable finger bone / palm scale")
    parser.add_argument("--unsupported-confidence", type=float, default=0.70, help="block well-recognized unsupported gestures")
    args = parse_args(argv, parser)
    try:
        settings = WorkshopSettings(
            columns=args.grid_cols, rows=args.grid_rows, speed=args.speed, path_speed=args.path_speed,
            path_smoothing=args.path_smoothing, angle_hysteresis_deg=args.angle_hysteresis,
            min_palm_ratio=args.min_projection, min_plane_fraction=args.min_plane_fraction,
        )
        finger = FingerSettings(args.index_bend, args.index_reach, args.curl_bend, args.curl_reach,
                                args.min_bone_ratio, args.unsupported_confidence)
    except ValueError as exc:
        parser.error(str(exc))
    workshop = Workshop(settings, finger)
    workshop.set_mode(InputMode.DIRECTION if args.mode == "direction" else InputMode.PATH)
    try:
        run_preview(args, workshop)
    except KeyboardInterrupt:
        print("Stopped by user.")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
