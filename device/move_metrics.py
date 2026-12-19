"""Summarize scheduled intent and paired commands from a MOVE trial CSV."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
from statistics import median

from .move_validation import COMPARISON_FIELDS, GRACE_CANDIDATES_MS, GRACE_COLUMNS, TRIALS


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize_move_segment(rows: list[dict[str, str]], column: str) -> dict:
    valid = [row[column] == "MOVE" and row["input_coordinate_valid"] == "1" for row in rows]
    groups = groupby(zip(rows, valid), key=lambda pair: pair[1])
    durations = []
    for accepted, group in groups:
        if accepted:
            run = [int(row["timestamp_ms"]) for row, _ in group]
            durations.append(run[-1] - run[0])
    return {
        "frames": len(rows), "valid_move_frames": sum(valid),
        "valid_move_ratio": ratio(sum(valid), len(rows)),
        "longest_move_ms": max(durations, default=0),
        "move_interruptions": sum(before and not after for before, after in zip(valid, valid[1:])),
    }


def summarize_variant(blocks: dict, column: str) -> dict:
    move = {}
    nonmove = {}
    transitions = {}
    for (trial_id, segment, expected), rows in blocks.items():
        label = f"{trial_id}/{segment}"
        if expected == "MOVE":
            move[label] = summarize_move_segment(rows, column)
            continue
        false_move = sum(row[column] == "MOVE" for row in rows)
        nonmove[label] = {"frames": len(rows), "move_frames": false_move, "rate": ratio(false_move, len(rows))}
        if expected != "NONE":
            first = next((int(row["segment_elapsed_ms"]) for row in rows if row[column] == expected), None)
            transitions[expected] = first

    move_frames = sum(item["frames"] for item in move.values())
    valid_move = sum(item["valid_move_frames"] for item in move.values())
    nonmove_frames = sum(item["frames"] for item in nonmove.values())
    false_move = sum(item["move_frames"] for item in nonmove.values())
    return {
        "valid_move_frames": valid_move, "move_frames": move_frames,
        "valid_move_ratio": ratio(valid_move, move_frames),
        "longest_move_ms": max((item["longest_move_ms"] for item in move.values()), default=0),
        "move_interruptions": sum(item["move_interruptions"] for item in move.values()),
        "false_move_frames": false_move, "nonmove_frames": nonmove_frames,
        "false_move_rate": ratio(false_move, nonmove_frames), "transition_cue_to_command_ms": transitions,
        "move_by_segment": move, "nonmove_by_segment": nonmove,
    }


def summarize(rows: list[dict[str, str]]) -> dict:
    labels = [row for row in rows if row["session_state"] == "trial"]
    blocks = {}
    for row in labels:
        key = (int(row["trial_id"]), row["segment"], row["expected_command"])
        blocks.setdefault(key, []).append(row)
    expected_blocks = {
        (trial_id, segment.name, segment.expected)
        for trial_id, trial in enumerate(TRIALS, start=1)
        for segment in trial.segments
    }
    missing = [f"{trial_id}/{segment}" for trial_id, segment, _ in sorted(expected_blocks - blocks.keys())]
    complete = any(row["session_state"] == "completed" for row in rows) and not missing
    variants = {
        "baseline": "baseline_command", "stabilized": "stabilized_command",
        **{f"grace_{ms}_ms": column for ms, column in zip(GRACE_CANDIDATES_MS, GRACE_COLUMNS)},
    }
    missed = [row for row in rows if row["hand_detected"] == "0"]
    other = {"PICK", "PLACE", "CONFIRM", "CANCEL"}
    timing_rows = labels or rows
    timing = {}
    for key in ("fps", "inference_ms", "comparison_ms"):
        data = [float(row[key]) for row in timing_rows if row[key]]
        timing[key] = median(data) if data else None
    return {
        "frames": len(rows), "scheduled_frames": len(labels), "protocol_timing_complete": complete,
        "missing_segments": missing, "scheduled_frames_with_detected_hand": sum(row["hand_detected"] == "1" for row in labels),
        "missing_hand_frames": len(missed),
        "lost_hand_with_coordinate": sum(
            row["coordinate_valid"] == "1" or bool(row["index_x"] or row["index_y"]) for row in missed
        ),
        "other_command_disagreements": sum(
            row["baseline_command"] != row["stabilized_command"]
            and bool({row["baseline_command"], row["stabilized_command"]} & other)
            for row in rows
        ),
        "timing_medians": timing,
        "variants": {variant: summarize_variant(blocks, column) for variant, column in variants.items()},
    }


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not set(COMPARISON_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Expected a Phase 1.1 move_trials CSV.")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("The CSV contains an incomplete or malformed frame row.")
    times = [int(row["timestamp_ms"]) for row in rows]
    if any(current <= previous for previous, current in zip(times, times[1:])):
        raise ValueError("Frame timestamps must be strictly increasing.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    try:
        summary = summarize(load_rows(args.csv_path))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
