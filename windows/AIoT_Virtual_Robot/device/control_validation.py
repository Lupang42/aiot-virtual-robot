"""Manual comparison trials and metrics from completed trial logs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import hypot
from pathlib import Path
from statistics import median

from .control_workspace import ControlFrame, InputMode, Workshop
from .gesture_recognition import GestureFrame


@dataclass(frozen=True)
class Scenario:
    name: str
    cue: str
    command: str = "MOVE"
    direction: str | None = None
    transition: str | None = None
    target: bool = False


PATH_SCENARIOS = (
    Scenario("Horizontal line", "Join at the robot, then draw left / right."),
    Scenario("Vertical line", "Join at the robot, then draw up / down."),
    Scenario("Diagonal line", "Join at the robot, then draw a diagonal."),
    Scenario("L shape", "Join at the robot. Draw down, then right."),
    Scenario("Square", "Join at the robot, then draw a square."),
    Scenario("Curve", "Join at the robot, then draw a smooth curve."),
    Scenario("Reach item", "Draw from the robot to the gold item.", target=True),
)
DIRECTION_SCENARIOS = (
    Scenario("Cardinal directions", "Point up, down, left and right in turn."),
    Scenario("Diagonals", "Point in each diagonal direction."),
    Scenario("Turn while moving", "Keep the index extended and turn while moving."),
    Scenario("L shape", "Drive down, then right."),
    Scenario("Square", "Drive around a square."),
    Scenario("Stop at a spot", "Drive toward a spot, then press T and relax the index.", transition="NONE"),
    Scenario("Reach item", "Drive to the gold item and stop.", target=True),
)
COMMON_SCENARIOS = (
    Scenario("Point up", "Hold the extended index up.", direction="UP"),
    Scenario("Point left", "Hold the extended index left.", direction="LEFT"),
    Scenario("Point right", "Hold the extended index right.", direction="RIGHT"),
    Scenario("Point down", "Hold the extended index down.", direction="DOWN"),
    Scenario("Point up-right", "Hold the extended index up-right.", direction="UP_RIGHT"),
    Scenario("Point at camera", "Point the extended index at the lens.", direction="NONE"),
    Scenario("Hand loss", "Start moving. Press T and take the hand out of frame.", transition="NONE"),
    Scenario("Move to fist", "Point first. Press T and make a fist.", transition="PICK"),
    Scenario("Move to open palm", "Point first. Press T and open your palm.", transition="PLACE"),
    Scenario("Move to thumbs up", "Point first. Press T and show thumbs up.", transition="CONFIRM"),
    Scenario("Move to thumbs down", "Point first. Press T and show thumbs down.", transition="CANCEL"),
    Scenario("Unsupported V", "Hold a V sign with index and middle.", command="NONE"),
)
FIELDS = (
    "timestamp", "timestamp_ms", "frame_id", "trial_id", "event", "scenario", "input_mode", "expected_command",
    "expected_direction", "user_hand", "model_handedness", "camera_mirrored", "hand_detected", "raw_gesture",
    "raw_confidence", "raw_command", "baseline_command", "index_extended", "finger_geometry_valid", "geometry_source",
    "final_command", "index_x", "index_y", "path_raw_x", "path_raw_y", "path_filtered_x", "path_filtered_y",
    "direction_angle", "direction_sector", "robot_x", "robot_y", "moving", "motion_status", "inference_ms", "fps",
    "goal_x", "goal_y", "goal_radius",
)


class ControlTrials:
    def __init__(self, writer, workshop: Workshop, mirrored: bool) -> None:
        self.writer = writer
        self.workshop = workshop
        self.mirrored = mirrored
        self.scenario_index = 0
        self.user_hand = "UNSPECIFIED"
        self.trial_id = 0
        self.active = False
        self.transitioned = False
        self.events: list[str] = []

    @property
    def scenarios(self) -> tuple[Scenario, ...]:
        return (PATH_SCENARIOS if self.workshop.mode == InputMode.PATH else DIRECTION_SCENARIOS) + COMMON_SCENARIOS

    @property
    def scenario(self) -> Scenario:
        return self.scenarios[self.scenario_index]

    def change_scenario(self, amount: int) -> None:
        if not self.active:
            self.scenario_index = (self.scenario_index + amount) % len(self.scenarios)

    def change_hand(self) -> None:
        if not self.active:
            hands = ("UNSPECIFIED", "LEFT", "RIGHT")
            self.user_hand = hands[(hands.index(self.user_hand) + 1) % len(hands)]

    def toggle(self) -> None:
        if self.active:
            self.events.append("end")
        else:
            self.workshop.reset()
            self.trial_id += 1
            self.active = True
            self.transitioned = False
            self.events.append("start")

    def transition(self) -> None:
        if self.active and self.scenario.transition and not self.transitioned:
            self.transitioned = True
            self.events.append("transition")

    def discard(self) -> None:
        if self.active:
            self.events.append("discard")

    def record(self, frame_id, captured_at, frame: GestureFrame, state: ControlFrame, fps) -> None:
        events = self.events or ["frame"]
        for event in events:
            command = self.scenario.transition if self.transitioned else self.scenario.command
            if self.scenario.direction == "NONE" and state.mode == InputMode.DIRECTION:
                command = "NONE"
            tip = frame.index_tip
            raw = state.sample.raw if state.sample else (None, None)
            filtered = state.sample.filtered if state.sample else (None, None)
            goal = (*self.workshop.pickup, self.workshop.target_radius) if self.active and self.scenario.target else (None,) * 3
            self.writer.writerow((
                captured_at.isoformat(timespec="milliseconds"), frame.timestamp_ms, frame_id,
                self.trial_id if self.active else None, event, self.scenario.name if self.active else None,
                state.mode.value, command if self.active else None,
                self.scenario.direction if self.active else None, self.user_hand, frame.handedness,
                int(self.mirrored), int(frame.hand_detected), frame.gesture, frame.confidence, frame.command,
                state.baseline_command, int(state.pose.index_extended), int(state.pose.valid), state.pose.source,
                state.final_command, tip.x if tip else None, tip.y if tip else None, *raw, *filtered,
                state.angle, state.sector, *state.position, int(state.moving), state.reason, frame.inference_ms, fps, *goal,
            ))
        if "end" in events or "discard" in events:
            self.active = False
        self.events.clear()


def summarize_trials(path: Path) -> list[dict]:
    blocks = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Expected a Phase 1.2 control_trials CSV.")
        for row in reader:
            if row["trial_id"]:
                blocks[row["trial_id"]].append(row)

    outcomes = []
    for trial_id, block in blocks.items():
        start, finish = block[0], block[-1]
        if start["event"] != "start" or finish["event"] != "end":
            continue
        move = [row for row in block if row["expected_command"] == "MOVE"]
        nonmove = [row for row in block if row["expected_command"] != "MOVE"]
        wrong_move = sum(row["final_command"] == "MOVE" for row in nonmove)
        accepted = [row["final_command"] == "MOVE" for row in move]
        sector = start["expected_direction"]
        valid_direction = sum(row["direction_sector"] == ("" if sector == "NONE" else sector) for row in block)
        end_distance = goal_time = None
        if start["goal_x"]:
            goal = float(start["goal_x"]), float(start["goal_y"])
            distances = [hypot(float(row["robot_x"]) - goal[0], float(row["robot_y"]) - goal[1]) for row in block]
            end_distance = distances[-1]
            goal_time = next((int(row["timestamp_ms"]) - int(start["timestamp_ms"])
                              for row, distance in zip(block, distances) if distance <= float(start["goal_radius"])), None)

        transition = next((row for row in block if row["event"] == "transition"), None)
        transition_delay = None
        if transition:
            command = transition["expected_command"]
            switched_at = int(transition["timestamp_ms"])
            transition_delay = next((int(row["timestamp_ms"]) - switched_at for row in block
                                     if int(row["timestamp_ms"]) >= switched_at
                                     and (row["final_command"] or "NONE") == command
                                     and (command != "NONE" or row["moving"] == "0")
                                     and (start["scenario"] != "Hand loss" or row["hand_detected"] == "0")), None)
        fps = [float(row["fps"]) for row in block if row["fps"]]
        outcomes.append({
            "trial_id": int(trial_id), "mode": start["input_mode"], "scenario": start["scenario"], "hand": start["user_hand"],
            "frames": len(block), "valid_move": [sum(accepted), len(move)], "unintended_move": [wrong_move, len(nonmove)],
            "unintended_motion": [sum(row["moving"] == "1" for row in nonmove), len(nonmove)],
            "interruptions": sum(a and not b for a, b in zip(accepted, accepted[1:])),
            "longest_move_ms": max((_span(run) for good, run in groupby(zip(move, accepted), key=lambda pair: pair[1]) if good), default=0),
            "expected_direction": [valid_direction, len(block)] if sector else None,
            "direction_changes": sum(a["direction_sector"] != b["direction_sector"] for a, b in zip(block, block[1:])
                                     if a["direction_sector"] and b["direction_sector"]),
            "target_reached": goal_time is not None if start["goal_x"] else None,
            "final_target_distance": end_distance, "goal_reached_ms": goal_time,
            "transition": transition["expected_command"] if transition else None, "transition_ms": transition_delay,
            "work_command_while_moving": sum(row["final_command"] in ("PICK", "PLACE", "CONFIRM", "CANCEL") and row["moving"] == "1" for row in block),
            "movement_without_hand": sum(row["hand_detected"] == "0" and row["moving"] == "1" for row in block),
            "median_fps": median(fps) if fps else None,
            "median_inference_ms": median(float(row["inference_ms"]) for row in block),
        })
    return outcomes


def _span(run) -> int:
    timestamps = [int(row["timestamp_ms"]) for row, _ in run]
    return timestamps[-1] - timestamps[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize_trials(args.csv_path), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
