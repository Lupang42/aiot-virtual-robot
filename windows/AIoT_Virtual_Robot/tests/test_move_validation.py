import csv
from datetime import datetime, timezone

import pytest

from device.gesture_recognition import COMMANDS, GestureFrame, GestureStatus, Landmark
from device.move_metrics import load_rows, summarize
from device.move_stabilization import MoveSettings, MoveStabilizer
from device.move_validation import COMPARISON_FIELDS, MoveExperiment, Segment, Trial, TrialGuide


def frame(ms, score=0.8, gesture="Pointing_Up", tip=Landmark(0.4, 0.5, -0.1)):
    command = COMMANDS.get(gesture) if score is not None and score >= 0.7 else None
    landmarks = (tip,) * 21 if tip is not None else ()
    status = GestureStatus.RECOGNIZED if command else GestureStatus.LOW_CONFIDENCE
    return GestureFrame(ms, status, gesture, score, command, landmarks, 8.0)


def test_move_start_and_hold_use_different_thresholds_and_current_coordinates():
    stabilizer = MoveStabilizer(MoveSettings(start_confidence=0.75, hold_confidence=0.55))
    assert stabilizer.update(frame(10, 0.74)).command is None
    assert stabilizer.update(frame(40, 0.75)).command == "MOVE"
    new_tip = Landmark(0.7, 0.6, -0.2)
    held = stabilizer.update(frame(70, 0.55, tip=new_tip))
    assert (held.command, held.coordinate) == ("MOVE", new_tip)


@pytest.mark.parametrize("gesture,score", [("Pointing_Up", 0.49), ("None", 0.99), (None, None)])
def test_grace_allows_recovery_but_invalid_frame_never_emits(gesture, score):
    stabilizer = MoveStabilizer(MoveSettings(grace_ms=75))
    assert stabilizer.update(frame(100)).command == "MOVE"
    gap = stabilizer.update(frame(115, score, gesture))
    assert gap.command is None and gap.coordinate is None
    assert stabilizer.update(frame(175, 0.52)).command == "MOVE"


@pytest.mark.parametrize("grace_ms,gap_ms,expected", [(0, 40, None), (75, 76, None), (150, 148, "MOVE")])
def test_recovery_is_timed_from_last_valid_frame_regardless_of_frame_spacing(grace_ms, gap_ms, expected):
    stabilizer = MoveStabilizer(MoveSettings(grace_ms=grace_ms))
    stabilizer.update(frame(100))
    for timestamp in (101, 111, 129):
        assert stabilizer.update(frame(timestamp, 0.35)).command is None
    assert stabilizer.update(frame(100 + gap_ms, 0.55)).command == expected
    assert stabilizer.update(frame(300)).command == "MOVE"
    for timestamp in (300, 299):
        with pytest.raises(ValueError, match="strictly increasing"):
            stabilizer.update(frame(timestamp))


@pytest.mark.parametrize(
    "gesture,command", [("Closed_Fist", "PICK"), ("Open_Palm", "PLACE"),
                        ("Thumb_Up", "CONFIRM"), ("Thumb_Down", "CANCEL")],
)
def test_other_commands_preserve_threshold_and_cancel_move_immediately(gesture, command):
    stabilizer = MoveStabilizer()
    assert stabilizer.update(frame(10, 0.69, gesture)).command is None
    stabilizer.update(frame(20))
    decision = stabilizer.update(frame(40, 0.7, gesture))
    assert (decision.command, decision.coordinate) == (command, None)
    assert stabilizer.update(frame(50, 0.6)).command is None


def test_no_hand_and_offscreen_tip_clear_state_and_never_return_old_coordinates():
    stabilizer = MoveStabilizer()
    stabilizer.update(frame(10))
    lost = stabilizer.update(frame(20, None, None, None))
    assert lost.command is None and lost.coordinate is None
    assert stabilizer.update(frame(30, 0.6)).command is None
    stabilizer.update(frame(40))
    offscreen = stabilizer.update(frame(50, tip=Landmark(1.01, 0.5, 0.0)))
    assert offscreen.command is None and offscreen.coordinate is None
    assert stabilizer.update(frame(60, 0.6)).command is None


@pytest.mark.parametrize("gesture", ["Victory", "ILoveYou"])
def test_unsupported_pose_cannot_start_move_or_keep_it_active(gesture):
    stabilizer = MoveStabilizer(MoveSettings(grace_ms=150))
    assert stabilizer.update(frame(10, 0.99, gesture)).command is None
    stabilizer.update(frame(20))
    assert stabilizer.update(frame(30, 0.4, gesture)).command is None
    assert stabilizer.update(frame(40, 0.65)).command is None


def test_paired_log_records_intended_segments_and_unusable_frames(tmp_path):
    segments = (
        Segment("move", "Point", 200, "MOVE"),
        Segment("target", "Fist", 70, "PICK"),
    )
    experiment = MoveExperiment(tmp_path, MoveSettings(), 0.7, TrialGuide(trials=(Trial("Test", segments),)))
    sequence = (
        frame(1000), frame(1020, 0.4), frame(5020), frame(5050, 0.45), frame(5080, 0.6),
        frame(5110, tip=None, gesture=None, score=None), frame(5230, 0.8, "Closed_Fist"),
        frame(5300, 0.8, "Closed_Fist"), frame(8300, 0.8, "Closed_Fist"),
    )
    with experiment:
        for i, result in enumerate(sequence, start=1):
            experiment.record(datetime(2026, 12, 7, tzinfo=timezone.utc), i, result, 30.0)
            if i == 1:
                experiment.handle_key(ord(" "), result.timestamp_ms)
        assert experiment.finished
    (path,) = tmp_path.glob("move_trials_*.csv")
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == list(COMPARISON_FIELDS)
        ready, prep, start, gap, recovered, lost, target, complete, _ = list(reader)
    assert ready["session_state"] == "ready" and not ready["expected_command"]
    assert prep["session_state"] == "prep" and not prep["expected_command"]
    assert (start["trial_id"], start["expected_command"], start["segment_elapsed_ms"]) == ("1", "MOVE", "0")
    assert start["baseline_command"] == start["stabilized_command"] == "MOVE"
    assert gap["coordinate_valid"] == "0" and gap["input_coordinate_valid"] == "1"
    assert recovered["stabilized_command"] == recovered["grace_150_command"] == "MOVE"
    assert recovered["coordinate_valid"] == "1" and not recovered["baseline_command"]
    assert not recovered["grace_0_command"]
    assert (lost["hand_detected"], lost["coordinate_valid"], lost["index_x"], lost["index_y"]) == ("0", "0", "", "")
    assert target["segment"] == "target" and target["expected_command"] == target["stabilized_command"] == "PICK"
    assert complete["session_state"] == "completed" and not complete["expected_command"]
    stats = summarize(load_rows(path))
    assert not stats["protocol_timing_complete"]
    assert stats["lost_hand_with_coordinate"] == 0
    assert stats["variants"]["baseline"]["valid_move_ratio"] == 0.25
    assert stats["variants"]["stabilized"]["valid_move_ratio"] == 0.5
    assert stats["variants"]["stabilized"]["move_interruptions"] == 2
    assert stats["variants"]["stabilized"]["transition_cue_to_command_ms"] == {"PICK": 0}


def test_full_timed_guide_sequences_all_eleven_trials_from_automatic_start():
    guide = TrialGuide(auto_start_ms=2000)
    assert guide.cue(100).state == "ready"
    now = 2100
    trials_seen = []
    while True:
        cue = guide.cue(now)
        if cue.state == "completed":
            break
        if cue.segment:
            trials_seen.append((cue.trial_id, cue.segment.expected, cue.segment.expected_hand))
        now += cue.remaining_ms
    assert sorted({trial_id for trial_id, *_ in trials_seen}) == list(range(1, 12))
    assert [target for _, target, _ in trials_seen if target != "MOVE"] == [
        "PICK", "PLACE", "CONFIRM", "CANCEL", "NONE", "NONE", "NONE",
    ]
    assert [hand for trial, _, hand in trials_seen if trial == 10] == [True, False]


def test_metrics_do_not_connect_runs_across_trials_and_detect_false_moves():
    def row(ms, trial, expected, command, elapsed):
        return {
            "timestamp_ms": str(ms), "session_state": "trial", "trial_id": str(trial), "segment": "target",
            "expected_command": expected, "hand_detected": "1", "index_x": "0.4", "index_y": "0.5",
            "coordinate_valid": "1", "input_coordinate_valid": "1", "segment_elapsed_ms": str(elapsed),
            "fps": "30", "inference_ms": "10", "comparison_ms": "0.01",
            "baseline_command": command, "stabilized_command": command,
            "grace_0_command": command, "grace_75_command": command, "grace_150_command": command,
        }

    rows = [row(10, 1, "MOVE", "MOVE", 0), row(35, 1, "MOVE", "MOVE", 25),
            row(100, 2, "MOVE", "MOVE", 0), row(155, 2, "MOVE", "MOVE", 55),
            row(170, 6, "PICK", "MOVE", 0), row(210, 6, "PICK", "PICK", 40)]
    stats = summarize(rows)["variants"]["baseline"]
    assert stats["longest_move_ms"] == 55
    assert stats["move_interruptions"] == 0
    assert stats["false_move_rate"] == 0.5
    assert stats["transition_cue_to_command_ms"] == {"PICK": 40}
