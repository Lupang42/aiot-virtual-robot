"""Repeatable Phase 2 pickup and delivery smoke scenario."""

from __future__ import annotations

from dataclasses import asdict
import json
from time import perf_counter, sleep

from .client import ServerError, entity_count
from .robot_controller import RobotController


def verify_cargo(controller: RobotController, carried: bool) -> None:
    robot = controller.robot
    sensor = f"@e[type=minecraft:block_display,tag={robot.cargo_tag}]"
    if not carried and controller.belts and controller.state.cargo == "ground":
        sensor = f"@e[type=minecraft:block_display,tag={controller.belts.input_tag}_root]"
    lines = controller.workshop.run([f"execute if entity {sensor}"])
    if entity_count(lines) != 1:
        raise ServerError("Expected exactly one cargo display on the live server: " + " | ".join(lines))
    if carried:
        selector = f"@e[type=minecraft:block_display,tag={robot.cargo_tag},tag={robot.robot_tag},limit=1]"
        if not any("Test passed" in line for line in controller.workshop.run([f"execute if entity {selector}"])):
            raise ServerError("Cargo is missing from the moving humanoid rig.")


def run_demo(c: RobotController, player: str | None = None, reset_after: bool = False) -> dict:
    s = c.s
    started = perf_counter()
    c.reset()
    if player:
        c.workshop.set_view(player, "top")
    c.render_times_ms.clear()
    clearance = 2.35 * s.robot_scale
    pickup_offset = (clearance + s.pick_radius) / 2
    drop_offset = 2.6 * s.robot_scale if c.belts else (clearance + s.drop_radius) / 2
    pickup = (s.pickup[0] - pickup_offset, s.pickup[1])
    drop = (s.drop[0] - drop_offset, s.drop[1])
    approach = (max(s.margin, pickup[0] - 4), pickup[1])
    corners = [(approach[0], s.start[1]), approach, pickup]
    if abs(s.start[1] - pickup[1]) >= 2 and approach[0] + 2 <= pickup[0]:
        side = -1 if s.start[1] < pickup[1] else 1
        corners = [(approach[0], s.start[1]), (approach[0], pickup[1] + side * 2),
                   (approach[0] + 2, pickup[1]), pickup]
    print("DEMO approaching pickup", flush=True)
    c.follow_path(corners)
    if c.belts:
        wait_for_belt(c, lambda: c.belts.input_ready)
    c.pick()
    verify_cargo(c, carried=True)
    print("DEMO cargo on humanoid", flush=True)
    c.follow_path([(approach[0], pickup[1]), (approach[0], drop[1]), drop])
    verify_cargo(c, carried=True)
    c.place()
    verify_cargo(c, carried=False)
    print("DEMO cargo placed", flush=True)
    if c.belts:
        wait_for_belt(c, lambda: c.belts.delivered == 1)
        print("DEMO output belt delivered one box", flush=True)
    result = {**c.measurements(), "seconds": round(perf_counter() - started, 2), "placed": asdict(c.get_state())}
    if reset_after:
        c.reset()
        verify_cargo(c, carried=False)
        result["reset"] = asdict(c.get_state())
    print("DEMO_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def wait_for_belt(c: RobotController, condition) -> None:
    timeout = perf_counter() + 20
    while not condition():
        if c.belts.error:
            raise c.belts.error
        if perf_counter() >= timeout:
            raise ServerError("Timed out waiting for the conveyor.")
        sleep(.1)
