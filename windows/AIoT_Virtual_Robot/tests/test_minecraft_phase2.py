from dataclasses import replace
from math import dist
from unittest.mock import Mock

import pytest

from minecraft.client import PiClient, ServerError, entity_count
from minecraft.humanoid_robot import Humanoid, PARTS
from minecraft.manual_control import probe_blocks
from minecraft.robot_controller import DIRECTIONS, PICK_DISTANCE, RobotController
from minecraft.workspace import Settings, Workspace, entity_coords


@pytest.fixture
def setup_robot():
    settings = Settings.load()
    world = Workspace(settings, Mock(), Mock())
    world.ready = True
    world.run = Mock(return_value=["Test passed. Count: 1", "Teleported 25 entities to 10.0, 20.0, 30.0"])
    rig = Humanoid(world)
    controller = RobotController(world, rig)
    controller.spawn()
    world.run.reset_mock()
    return controller, world


def test_world_axis_and_footprint_limits():
    config = Settings.load()
    assert config.screen((10, 10)) == (24, 24)
    assert config.world((24, 24)) == (792, 225, 792)
    assert config.world((25, 23)) == (793, 225, 791)
    assert config.contains((2.45, 2.45)) and not config.contains((2.44, 24))
    assert not config.contains((46, 46))
    assert config.tag == "aiot_phase2_768_224_768_48"


def test_floor_write_is_bounded_and_clears_to_its_original_material():
    world = Workspace(Settings.load(), Mock(), Mock())
    world.change_path({(1, 1), (10, 24), (0, 0)}, True)
    world.change_path({(1, 1), (10, 24), (0, 0)}, False)
    commands = [call.args[0] for call in world.console.batch.call_args_list]
    assert commands == [["execute in minecraft:overworld run setblock 769 224 769 minecraft:light_blue_concrete"],
                        ["execute in minecraft:overworld run setblock 769 224 769 minecraft:white_concrete"]]
    with pytest.raises(ValueError, match="outside"):
        world.change_path({(0, 48)}, False)
    assert world.console.batch.call_count == 2


def test_workspace_air_check_precedes_any_block_write_and_blocks_conflict():
    world = Workspace(Settings.load(), Mock(), Mock())
    world.console.batch.return_value = ["Test failed"]
    world.pi.require_air.side_effect = ServerError("not empty")
    with pytest.raises(ServerError, match="not empty"):
        world.create()
    assert not world.ready
    assert sum("setblock" in str(call) or "fill " in str(call) for call in world.console.batch.call_args_list) == 0
    world.pi.require_air.assert_called_once_with((768, 224, 768), (815, 233, 815))


def test_scoped_workshop_creation_then_reuse_without_air_check():
    world = Workspace(Settings.load(), Mock(), Mock())
    world.console.batch.side_effect = [[], ["Test failed"], [], [], ["Test passed, count: 1"], [], ["Test passed"]]
    world.create()
    world.create()
    assert world.ready
    assert world.pi.require_air.call_count == 1
    floor = world.console.batch.call_args_list[2].args[0]
    assert all(command.startswith("execute in minecraft:overworld run ") for command in floor)
    assert any("orange_concrete" in command for command in floor)
    assert any("lime_concrete" in command for command in floor)


@pytest.mark.parametrize("direction,yaw", list(zip(DIRECTIONS, (180, -135, -90, -45, 0, 45, 90, 135))))
def test_all_directions_move_equal_distance_and_face_motion(setup_robot, direction, yaw):
    controller, _ = setup_robot
    start = controller.state.position
    controller.begin_motion()
    moved = controller.move_direction(direction, 10, .1)
    assert dist(start, moved.position) == pytest.approx(1)
    assert (moved.yaw - yaw + 180) % 360 - 180 == pytest.approx(0)


def test_stop_pause_and_near_wall_dont_continue_or_slide(setup_robot):
    c, _ = setup_robot
    c.begin_motion()
    first = c.move_direction("RIGHT", 4, 10)
    assert first.position == (11, 24)
    c.stop()
    assert c.move_direction("RIGHT", 4, .1) == first
    assert c.move_to((13, 24), arm=False) == first
    c.state = replace(c.state, position=(45.3, 24.0))
    c.begin_motion()
    near = c.move_direction("DOWN_RIGHT", 8, .2)
    assert near.position == pytest.approx((45.55, 24.25))
    assert c.move_direction("DOWN_RIGHT", 8, .2) == near
    with pytest.raises(ValueError, match="waypoints"):
        c.follow_path([(45.9, 0)])


def test_ground_cargo_blocks_overlap_and_rejects_pick_or_place_outside_range(setup_robot):
    c, _ = setup_robot
    with pytest.raises(ValueError, match="out of pickup range"):
        c.pick()
    with pytest.raises(ValueError, match="not carrying"):
        c.place()
    c.state = replace(c.state, position=(26.4, 15.0))
    c.begin_motion()
    with pytest.raises(ValueError, match="overlap"):
        c.move_direction("RIGHT", 10, .2)
    assert c.state.position == (26.4, 15.0)


@pytest.mark.parametrize(("yaw", "offset"), [(0, (0, 2.4)), (90, (-2.4, 0)), (180, (0, -2.4)),
                                             (-90, (2.4, 0)), (-45, (2.4 * 0.5**.5, 2.4 * 0.5**.5))])
def test_place_lands_directly_ahead_and_leaves_robot_at_its_position(setup_robot, yaw, offset):
    c, _ = setup_robot
    position = c.s.drop[0] + 1, c.s.drop[1] - 1
    c.state = replace(c.state, position=position, cargo="carrying", yaw=yaw)
    placed = c.place()
    assert placed.position == position
    assert placed.cargo_position == pytest.approx(tuple(a + b for a, b in zip(position, offset)))
    assert placed.cargo_yaw == yaw
    c.restore(placed)
    assert c.state.cargo_position == placed.cargo_position and c.state.cargo_yaw == yaw


def test_pick_move_place_and_reset_keep_one_cargo(setup_robot):
    c, world = setup_robot
    c.state = replace(c.state, position=(26.4, 15.0), yaw=-90)
    assert c.pick().cargo == "carrying"
    with pytest.raises(ValueError, match="Already carrying"):
        c.pick()
    with pytest.raises(ValueError, match="drop station"):
        c.place()
    c.begin_motion()
    c.move_direction("DOWN", 8, .2)
    commands = [cmd for args, _ in world.run.call_args_list for cmd in args[0]]
    assert any(f"tag={c.robot.robot_tag}]" in cmd and cmd.startswith("tp ") for cmd in commands)
    assert any(cmd.endswith(f"add {c.robot.robot_tag}") for cmd in commands)
    c.state = replace(c.state, position=(26.4, 34.0))
    assert c.place().cargo == "placed"
    with pytest.raises(ValueError, match="not carrying"):
        c.place()
    c.reset()
    assert c.state.cargo == "ground" and c.state.position == c.s.start and c.state.yaw == 180
    assert c.path == [c.s.start]


def test_cargo_creation_is_checked_before_existing_display_is_removed(setup_robot):
    c, world = setup_robot
    c.state = replace(c.state, position=(26.4, 15.0), yaw=-90)
    world.run.side_effect = [[], ["Test failed"]]
    with pytest.raises(ServerError, match="kept the previous display"):
        c.pick()
    assert c.state.cargo == "ground" and not c.spawned
    assert not any(f"tag={c.robot.cargo_tag}]" in cmd for args, _ in world.run.call_args_list for cmd in args[0])


def test_pick_requires_box_in_front_close_by_and_allows_repick(setup_robot):
    c, _ = setup_robot
    c.state = replace(c.state, position=(c.s.pickup[0] - PICK_DISTANCE - .1, c.s.pickup[1]), yaw=-90)
    with pytest.raises(ValueError, match="out of pickup range"):
        c.pick()
    c.state = replace(c.state, position=(26.4, 15), yaw=90)
    with pytest.raises(ValueError, match="Face the nearby box"):
        c.pick()
    c.state = replace(c.state, yaw=0)
    with pytest.raises(ValueError, match="Face the nearby box"):
        c.pick()
    c.state = replace(c.state, yaw=-90)
    assert c.pick().cargo == "carrying"
    c.state = replace(c.state, position=(26.4, 34))
    assert c.place().cargo_position == pytest.approx((28.8, 34))
    assert c.pick().cargo == "carrying" and c.floor_cargo_position() is None


def test_quick_tracking_stops_at_box_contact_without_skipping_small_locations(setup_robot, monkeypatch):
    c, world = setup_robot
    monkeypatch.setattr("minecraft.humanoid_robot.monotonic", lambda: c.robot._last_animation)
    c.state = replace(c.state, position=(25, 15), yaw=-90)
    c.track_point((25.1, 15))
    assert c.state.position == (25.1, 15.0)
    assert len(world.run.call_args.args[0]) <= 3
    c.track_point((31, 15))
    assert 2.35 < dist(c.state.position, c.s.pickup) < PICK_DISTANCE
    assert c.pick().cargo == "carrying"


def test_backend_disconnect_stops_motion_and_keeps_last_known_state(setup_robot):
    c, world = setup_robot
    state = c.state
    world.run.side_effect = ServerError("socket closed")
    c.begin_motion()
    with pytest.raises(ServerError, match="socket closed"):
        c.move_direction("UP", 8, .2)
    assert c.state == state and not c.spawned
    with pytest.raises(ValueError, match="spawn"):
        c.move_direction("UP", 8, .2)


def test_path_switch_restores_colors_but_retains_waypoints_until_clear(setup_robot):
    c, world = setup_robot
    c.begin_motion()
    c.move_direction("UP", 10, .25)
    path = c.path.copy()
    assert len(path) == 2
    c.show_path(False)
    c.show_path(True)
    assert c.path == path
    c.clear_path()
    assert c.path == [c.state.position]
    assert all("768" not in cmd for args, _ in world.run.call_args_list for cmd in args[0] if cmd.startswith("setblock"))


def test_loopback_socket_failure_becomes_helpful_error(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("connection refused")
    monkeypatch.setattr("minecraft.client.socket.create_connection", unavailable)
    with pytest.raises(ServerError, match="127.0.0.1:4711"):
        with PiClient(4711, (96, 64, 16)):
            pytest.fail("connection should not succeed")


def test_entity_count_accepts_installed_minecraft_console_format():
    assert entity_count(["[Server thread/INFO]: Test passed. Count: 25"]) == 25
    assert entity_count(["Test failed"]) is None


def test_block_probe_runs_before_a_player_joins():
    world = Workspace(Settings.load(), Mock(), Mock())
    world.console.players.return_value = ()
    world.pi.block.side_effect = [0, 1, 0]
    probe_blocks(world)
    world.pi.player_ids.assert_not_called()
    assert [call.args[-1] for call in world.pi.set_block.call_args_list] == [1, 0]


def test_unconfirmed_render_never_advances_logical_robot(setup_robot):
    controller, world = setup_robot
    before = controller.state
    controller.begin_motion()
    world.run.return_value = ["No entity was found"]
    with pytest.raises(ServerError, match="did not confirm"):
        controller.move_direction("UP", 9, .1)
    assert controller.state == before and not controller.spawned


def test_views_apply_controlled_top_and_oblique_pitch():
    world = Workspace(Settings.load(), Mock(), Mock())
    world.console.players.return_value = ("Player",)
    top = world.set_view("Player", "top")
    oblique = world.set_view("Player", "oblique")
    assert top == (792, 265, 792)
    assert oblique == pytest.approx((792, 263.65, 830))
    assert "180 90.000" in world.console.batch.call_args_list[0].args[0][1]
    with pytest.raises(ServerError, match="not connected"):
        world.set_view("SomeoneElse")


def test_humanoid_contains_distinct_original_body_parts_and_project_tags(setup_robot):
    c, _ = setup_robot
    assert len(PARTS) == 24
    assert any(name == "black_concrete" and position[1] > 5 for name, position, _ in PARTS)
    for material, offset, size in PARTS:
        assert all(value > 0 for value in size)
        command = c.robot.display(c.s.start, material, offset, size, (c.robot.robot_tag,), -45)
        assert command.startswith("summon minecraft:block_display 778.0000 225.0000 792.0000 ")
        assert f'block_state:"minecraft:{material}"' in command
    assert entity_coords((768, 224, 768)) == "768.0000 224.0000 768.0000"
