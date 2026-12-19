from dataclasses import replace
from unittest.mock import Mock

import pytest

from minecraft.humanoid_robot import Humanoid
from minecraft.job_replay import JobReplay
from minecraft.robot_controller import RobotController
from minecraft.workspace import Settings, Workspace


@pytest.fixture
def factory():
    world = Workspace(Settings.load(), Mock(), Mock(), conveyors=True)
    world.ready = True
    world.run = Mock(return_value=["Test passed. Count: 8", "Teleported 8 entities"])
    robot = RobotController(world, Humanoid(world))
    robot.spawn()
    return robot


def advance_belts(robot, ticks=30):
    for _ in range(ticks):
        robot.belts.advance(.15)


def approach(robot):
    robot.replay_point((26.4, 24))
    robot.replay_point((26.4, 15))
    robot.replay_point((26.4, 15.8))
    robot.replay_point((25.4, 15))
    robot.replay_point((26.4, 15))


def test_belts_are_inside_workspace_and_keep_track_surface_when_clearing_path(factory):
    world = factory.workshop
    feed, output = world.lanes
    assert feed.left > 0 and output.right < world.settings.size
    assert world.palette((29, 15)) == "black_concrete"
    assert world.palette((29, 34)) == "black_concrete"
    assert world.palette((30, 34)) == "iron_block"
    assert world.palette((29, 32)) == "polished_deepslate"
    assert world.palette((26, 34)) == "white_concrete"
    assert world.palette((26, 15)) == "white_concrete"
    assert world.palette((28, 16)) == "iron_block"
    assert world.palette((28, 17)) == "polished_deepslate"
    assert world.palette((28, 18)) == "white_concrete"
    assert world.palette((27, 13)) == "orange_concrete"
    assert world.palette((27, 32)) == "lime_concrete"
    assert len(feed.rows) == len(output.rows) == 5
    for x in range(feed.left, feed.right):
        for z in feed.rows:
            assert world.palette((x, z)).replace("orange_", "lime_") == world.palette((x, z + 19))
    assert world.path_commands({(32, 15), (32, 34)}, False) == []


def test_only_approved_work_is_painted_after_return_and_pause_keeps_it(factory, tmp_path):
    robot = factory
    world = robot.workshop
    world.run.reset_mock()
    robot.replay_point((23, 24))
    robot.replay_point((10, 20))
    path = tmp_path / "recording.json"
    job = JobReplay(robot, path)
    job.confirm(0)
    for time, point in ((100, (17, 20)), (200, (21, 20))):
        robot.replay_point(point)
        job.add(time, position=point)
    job.confirm(300)
    assert job.label == "RETURN" and not robot._cells
    assert not any("light_blue_concrete" in command for call in world.run.call_args_list for command in call.args[0])
    for now in range(0, 2500, 100):
        job.update(now)
        if job.label == "LOOP":
            break
    assert job.label == "LOOP"
    expected = world.replay_cells(((10, 20), (17, 20), (21, 20)))
    assert robot._cells == expected and (23, 24) not in robot._cells
    assert (15, 20) in robot._cells and (20, 20) in robot._cells
    job.pause()
    assert robot._cells == expected
    job.reset_live()
    assert not robot._cells and path.exists()
    restored = JobReplay(robot, path)
    restored.start()
    assert restored.label == "RETURN" and not robot._cells
    restored.update(100)
    assert restored.label == "LOOP" and robot._cells == expected
    expected_restore = world.path_commands(expected, False)
    restored.delete()
    assert robot._cells == set() and world.run.call_args.args[0] == expected_restore


def test_feed_stops_at_pickup_and_output_carries_box_from_where_it_was_placed(factory):
    robot = factory
    belts = robot.belts
    approach(robot)
    initial = belts.input_position
    with pytest.raises(ValueError, match="orange input belt"):
        robot.pick()
    advance_belts(robot, 2)
    assert belts.input_position[0] < initial[0]
    advance_belts(robot)
    assert belts.input_ready and belts.input_position == robot.s.pickup
    robot.pick()
    assert belts.input_position is None
    robot.replay_point((25.8, 34.4))
    robot.replay_point((26.4, 34.4))
    robot.place()
    assert belts.output_position == pytest.approx((28.8, 34.4))
    assert robot.state.position == (26.4, 34.4)
    assert not belts.input_ready
    advance_belts(robot, 4)
    assert belts.output_position == pytest.approx((31.8, 34.4))
    advance_belts(robot)
    assert belts.output_position is None and belts.delivered == 1 and belts.input_ready


def test_larger_crate_is_centered_and_can_travel_on_the_widened_belt(factory):
    robot = factory
    world = robot.workshop
    belts = robot.belts

    def root_display(tag):
        return next(command for call in world.run.call_args_list for command in call.args[0]
                    if command.startswith("summon") and tag in command and "minecraft:spruce_planks" in command)

    floor_transform = "translation:[-0.87000f,0.02000f,-0.87000f],scale:[1.74000f,1.74000f,1.74000f]"
    assert floor_transform in root_display(belts.input_tag + "_root")
    advance_belts(robot)
    approach(robot)
    robot.pick()
    carried = root_display(robot.robot.cargo_tag + "_pending_root")
    assert "translation:[-0.79500f,2.60000f,0.68000f],scale:[1.59000f,1.59000f,1.59000f]" in carried

    robot.replay_point((25.8, 36.1))
    robot.replay_point((26.4, 36.1))
    robot.place()
    assert belts.output_position == pytest.approx((28.8, 36.1))
    assert floor_transform in root_display(belts.output_tag + "_root")
    advance_belts(robot)
    assert belts.delivered == 1 and belts.output_position is None


def test_placing_beside_the_output_belt_keeps_the_box_available_for_repickup(factory):
    robot = factory
    advance_belts(robot)
    approach(robot)
    robot.pick()
    robot.replay_point((26.4, 31.7))
    robot.state = replace(robot.state, yaw=-90)
    assert robot.place().cargo == "placed"
    assert robot.belts.input_position is None and robot.belts.output_position is None
    assert robot.pick().cargo == "carrying"


def test_conveyor_recording_replays_with_fresh_boxes_and_no_rig_respawn(factory, tmp_path):
    robot = factory
    advance_belts(robot)
    recording = tmp_path / "job.json"
    job = JobReplay(robot, recording)
    assert job.confirm(100) == "Recording started"
    for at, point in enumerate(((26.4, 24), (25.4, 15), (26.4, 15)), 2):
        robot.replay_point(point)
        job.add(at * 100, position=point)
    robot.pick()
    job.add(550, action="PICK")
    for at, point in enumerate(((25.4, 15), (25.4, 34), (26.4, 34)), 6):
        robot.replay_point(point)
        job.add(at * 100, position=point)
    robot.place()
    job.add(950, action="PLACE")
    robot.workshop.run.reset_mock()
    assert job.confirm(1100) == "Repeating recorded actions"
    assert robot.state.position == (26.4, 34)
    assert JobReplay(robot, recording).conveyor_job
    for now in range(1150, 35_000, 150):
        robot.belts.advance(.15)
        job.update(now)
        if robot.belts.delivered == 3:
            break
    assert robot.belts.delivered == 3
    calls = [command for call in robot.workshop.run.call_args_list for command in call.args[0]]
    assert not any(cmd == f"kill {robot.robot.crate_selector(robot.robot.robot_tag)}" for cmd in calls)
    assert sum(f"{robot.belts.output_tag}_root" in cmd for cmd in calls) == 2
    job.delete()
    assert not job.replaying and not recording.exists()


def test_empty_conveyor_demo_does_not_replace_saved_program(factory, tmp_path):
    recording = tmp_path / "job.json"
    recording.write_text("previous recording", encoding="utf-8")
    job = JobReplay(factory, recording)
    job.confirm(0)
    assert job.confirm(250) == "No robot actions recorded"
    assert recording.read_text(encoding="utf-8") == "previous recording"


def test_return_uses_the_recorded_path_through_the_next_box(factory):
    robot = factory
    advance_belts(robot)
    job = JobReplay(robot)
    job.confirm(100)
    for at, point in ((200, (26, 24)), (300, (25.4, 15)), (400, (26.4, 15))):
        robot.replay_point(point)
        job.add(at, position=point, yaw=robot.state.yaw)
    robot.pick()
    job.add(500, action="PICK")
    for at, point in ((600, robot.s.pickup), (700, (32, 15)), (800, (32, 25)),
                      (900, (25.4, 34)), (1000, (26.4, 34))):
        robot.replay_point(point)
        job.add(at, position=point, yaw=robot.state.yaw)
    robot.place()
    job.add(1100, action="PLACE")
    assert job.confirm(1250) == "Repeating recorded actions"
    crossed_during_return = False
    for now in range(1350, 45_000, 150):
        robot.belts.advance(.15)
        job.update(now)
        if job.label == "RETURN" and robot.state.position == robot.s.pickup and robot.belts.input_ready:
            crossed_during_return = True
        if robot.belts.delivered == 3:
            break
    assert crossed_during_return and robot.belts.delivered == 3


def test_move_only_loop_keeps_its_waypoints_and_leaves_the_box_alone(factory, tmp_path):
    robot = factory
    recording = tmp_path / "job.json"
    job = JobReplay(robot, recording)
    job.confirm(0)
    job.add(100, position=robot.s.pickup)
    job.add(250, position=(32, 15))
    assert job.confirm(300) == "Repeating recorded actions"
    advance_belts(robot)
    loaded = JobReplay(robot, recording)
    assert loaded.start() == "Repeating recorded actions"
    for now in (400, 500, 600):
        loaded.update(now)
    assert robot.state.position == robot.s.pickup
    loaded.update(750)
    assert robot.state.position == (32, 15) and robot.belts.input_ready
    assert robot.state.cargo == "ground" and robot.belts.delivered == 0


@pytest.mark.parametrize("input_ready", [False, True])
def test_loop_advances_after_recorded_pick_and_place_cannot_be_applied(factory, input_ready):
    robot = factory
    if input_ready:
        advance_belts(robot)
    initial_box = robot.belts.input_position
    job = JobReplay(robot)
    job.confirm(0)
    job.add(100, action="PICK")  # The robot is too far away, including when the box has arrived.
    job.add(150, position=(11, 24))
    job.add(250, action="PLACE")
    job.add(300, position=(12, 24))
    job.confirm(350)
    job.start()
    job.update(400)
    job.update(450)
    assert job.update(550).startswith("PICK skipped")
    job.update(600)
    assert robot.state.position == (11, 24)
    assert job.update(700).startswith("PLACE skipped")
    job.update(750)
    assert robot.state.position == (12, 24) and job.replaying
    assert robot.belts.input_position == initial_box and robot.belts.output_position is None


def test_busy_output_does_not_hold_the_movement_sequence(factory):
    robot = factory
    robot.state = replace(robot.state, position=(26.4, 34), yaw=-90, cargo="carrying")
    robot.belts.output_position = robot.s.drop
    job = JobReplay(robot)
    job.confirm(0)
    job.add(100, action="PLACE")
    job.add(200, position=(27.1, 34))
    job.confirm(250)
    job.start()
    job.update(300)
    assert job.update(400).startswith("PLACE skipped - Output belt busy")
    job.update(500)
    assert robot.state.position == (27.1, 34) and robot.state.cargo == "carrying"
