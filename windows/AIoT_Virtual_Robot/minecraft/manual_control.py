"""Start the original Minecraft server and control the Phase 2 humanoid from this terminal."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import json
from math import isfinite
import os
from pathlib import Path
import re
import shlex
from threading import Thread
from zipfile import ZIP_DEFLATED, ZipFile

from .client import PiClient, ServerConsole, ServerError, entity_count, loopback_open, read_spawn
from .demo import run_demo, verify_cargo
from .humanoid_robot import CRATE, Humanoid
from .robot_controller import RobotController
from .workspace import SETTINGS_PATH, Settings, Workspace, coords


LOGS = Path(__file__).resolve().parents[1] / "logs"
HELP = ("CREATE_WORKSPACE, SPAWN_ROBOT, MOVE <direction> [distance], MOVE_TO <x> <z>, "
        "FOLLOW_PATH <x> <z> [<x> <z> ...], STOP, PICK, PLACE, RESET, CLEAR_PATH, PATH ON|OFF, "
        "SET_VIEW TOP|OBLIQUE [player], MOBIUS, "
        "MEASURE, PLAYERS, API_PLAYER_PROBE, DEMO [RESET], BELTS, STATUS, QUIT")


def create_backup(directory: Path, level: str, output: Path) -> None:
    sources = [level, level + "_nether", level + "_the_end", "server.properties",
               "bukkit.yml", "spigot.yml", "plugins/RaspberryJuice/config.yml"]
    with ZipFile(output, "x", ZIP_DEFLATED, compresslevel=3) as archive:
        for name in sources:
            path = directory / name
            members = path.rglob("*") if path.is_dir() else [path]
            for member in members:
                if member.is_file() and not member.is_symlink():
                    archive.write(member, member.relative_to(directory))
    verify_backup(output, level)


def verify_backup(path: Path, level: str) -> None:
    with ZipFile(path) as archive:
        if f"{level}/level.dat" not in archive.namelist() or "server.properties" not in archive.namelist() or archive.testzip():
            raise ServerError("World backup is incomplete or damaged.")


def properties(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
                if "=" in line and not line.lstrip().startswith("#"))


def verify_local_config(directory: Path, settings: Settings) -> tuple[str, tuple[int, int, int]]:
    props = properties(directory / "server.properties")
    level = props.get("level-name", "world")
    if not re.fullmatch(r"[\w.-]+", level) or level in (".", ".."):
        raise ServerError("The current level-name does not identify a direct server directory.")
    if int(props.get("server-port", "25565")) != settings.game_port:
        raise ServerError("game_port does not match the existing server.properties.")
    loc = (directory / "plugins" / "RaspberryJuice" / "config.yml").read_text(encoding="utf-8")
    port = re.search(r"(?m)^port:\s*(\d+)\s*$", loc)
    if not port or int(port[1]) != settings.api_port:
        raise ServerError("api_port does not match the existing RaspberryJuice configuration.")
    origin = settings.api_origin
    if origin is None:
        origin = (0, 0, 0) if re.search(r"(?m)^location:\s*ABSOLUTE\b", loc) else read_spawn(directory / level / "level.dat")
    return level, origin


def probe_blocks(workshop: Workspace) -> None:
    x, y, z = workshop.settings.origin
    point = x + 1, y + 1, z + 1
    pi = workshop.pi
    if pi.block(point) != 0:
        raise ServerError("The reserved RaspberryJuice test block is occupied.")
    try:
        pi.set_block(point, 1)
        if pi.block(point) != 1:
            raise ServerError("RaspberryJuice did not return the newly placed stone block.")
    finally:
        pi.set_block(point, 0)
    if pi.block(point) != 0:
        raise ServerError("The API test block could not be restored to air.")
    # RaspberryJuice 1.12.1 responds with Fail to the ID lookup when the world has no players.
    ids = pi.player_ids() if workshop.console.players() else []
    print(f"API stone placement, query and cleanup verified at {point}; connected entity IDs: {ids}", flush=True)
    pi.chat("AIoT Phase 2 workspace API check completed.")


def probe_player(workshop: Workspace) -> None:
    pi = workshop.pi
    if len(workshop.console.players()) != 1:
        raise ServerError("Exactly one connected player is required for the move-and-restore probe.")
    ids = pi.player_ids()
    if len(ids) != 1:
        raise ServerError("Exactly one connected player is required for the move-and-restore probe.")
    entity = ids[0]
    initial = pi.player_position(entity)
    point = workshop.settings.world(workshop.settings.start, 4)
    try:
        # Only teleport to the reserved site, then restore the recorded original position.
        pi.set_player_position(entity, point)
        moved = pi.player_position(entity)
        if any(abs(a - b) > .25 for a, b in zip(point, moved)):
            raise ServerError(f"Player move did not match the reserved test position: {moved}")
    finally:
        pi.set_player_position(entity, initial)
    print(f"Player API get/set/restore verified: {pi.player_position(entity)}", flush=True)


def server_verification(c: RobotController) -> None:
    robot = c.robot
    expected = c.s.tag + "_robot"
    indicator = f"@e[type=minecraft:block_display,tag={robot.status_tag},limit=1]"
    lines = c.workshop.run([f"execute if entity @e[type=minecraft:block_display,tag={expected}]",
                            f"data get entity {indicator} Pos", f"data get entity {indicator} block_state"])
    if entity_count(lines) != 25:
        raise ServerError("Humanoid display count is unexpected: " + " | ".join(lines))
    if not any("entity data" in line and "minecraft:light_blue_concrete" in line for line in lines):
        raise ServerError("The live humanoid is missing its expected display material: " + " | ".join(lines))
    if c.belts:
        if entity_count(c.workshop.run([f"execute if entity {robot.crate_selector(c.belts.input_tag)}"])) != len(CRATE):
            raise ServerError("The input conveyor is missing its initial box.")
    else:
        verify_cargo(c, carried=False)
    print("LIVE_RIG " + " | ".join(line for line in lines if "Test passed" in line or "entity data" in line), flush=True)


def shell(c: RobotController, *, mobius_url: str | None = None, mobius_origin: str | None = None,
          mobius_device_id: str = "pi5", mobius_poll_hz: float = 20., mobius_diagnostics: bool = False) -> None:
    worker: Thread | None = None

    def run_motion(action, *args):
        try:
            action(*args, arm=False)
            print("STATE " + json.dumps(asdict(c.get_state())), flush=True)
        except (ValueError, ServerError, KeyError) as exc:
            print(f"Error: {exc}", flush=True)

    print("Ready for game connection. Type HELP for commands.", flush=True)
    try:
        for line in iter(input, "QUIT"):
            fields = shlex.split(line)
            if not fields:
                continue
            operation, arguments = fields[0].upper(), fields[1:]
            if operation == "QUIT":
                break
            try:
                if operation == "STOP":
                    c.stop()
                    if worker:
                        worker.join()
                elif operation == "STATUS":
                    print("STATE " + json.dumps(asdict(c.get_state())), flush=True)
                elif operation == "BELTS" and c.belts:
                    print(f"BELTS input={c.belts.input_position} ready={c.belts.input_ready} "
                          f"output={c.belts.output_position} delivered={c.belts.delivered}", flush=True)
                elif operation == "HELP":
                    print(HELP, flush=True)
                elif worker and worker.is_alive():
                    print("Movement is running. Use STOP or wait for STATE.", flush=True)
                elif operation in ("MOVE", "MOVE_TO", "FOLLOW_PATH"):
                    if operation == "MOVE" and 1 <= len(arguments) <= 2:
                        action, parameters = c.go, (arguments[0], float(arguments[1]) if len(arguments) == 2 else 2.0)
                    elif operation == "MOVE_TO" and len(arguments) == 2:
                        action, parameters = c.move_to, (tuple(map(float, arguments)),)
                    elif operation == "FOLLOW_PATH" and arguments and len(arguments) % 2 == 0:
                        action, parameters = c.follow_path, ([tuple(map(float, arguments[i:i + 2])) for i in range(0, len(arguments), 2)],)
                    else:
                        raise ValueError("Invalid movement arguments. Type HELP.")
                    c.begin_motion()
                    worker = Thread(target=run_motion, args=(action, *parameters))
                    worker.start()
                elif operation == "CREATE_WORKSPACE":
                    c.workshop.create()
                elif operation == "SPAWN_ROBOT":
                    c.spawn()
                elif operation in ("PICK", "PLACE", "RESET", "CLEAR_PATH"):
                    {"PICK": c.pick, "PLACE": c.place, "RESET": c.reset, "CLEAR_PATH": c.clear_path}[operation]()
                    print("STATE " + json.dumps(asdict(c.get_state())), flush=True)
                elif operation == "PATH" and len(arguments) == 1 and arguments[0].upper() in ("ON", "OFF"):
                    c.show_path(arguments[0].upper() == "ON")
                elif operation == "CAMERA":
                    print("Windows camera control is disabled. Use MOBIUS with the Raspberry Pi camera.", flush=True)
                elif operation == "MOBIUS":
                    from device.control_workspace import InputMode
                    from device.mobius_input import DEFAULT_URL, IDENTIFIER, MobiusInput, MobiusReader

                    from .mobius_jobs import MobiusJobs
                    from .remote_control import run_remote_control

                    if arguments and [arg.upper() for arg in arguments] != ["PATH"]:
                        raise ValueError("Use MOBIUS for Path Drawing.")
                    if not mobius_origin:
                        raise ValueError("Set MOBIUS_ORIGIN or pass --mobius-origin when launching the shell.")
                    if not IDENTIFIER.fullmatch(mobius_device_id):
                        raise ValueError("Invalid --mobius-device-id.")
                    reader = MobiusReader(mobius_url or DEFAULT_URL, mobius_origin)
                    try:
                        run_remote_control(c, InputMode.PATH, MobiusInput(reader.read, mobius_device_id), mobius_poll_hz,
                                           diagnostics=mobius_diagnostics, mobius=MobiusJobs(reader.url.geturl(), reader.origin))
                    except ServerError:
                        raise
                    except (RuntimeError, OSError) as exc:
                        print(f"Mobius control error: {exc}", flush=True)
                    print("STATE " + json.dumps(asdict(c.get_state())), flush=True)
                elif operation == "PLAYERS":
                    print(f"Players: {', '.join(c.workshop.console.players()) or '(none)'}", flush=True)
                elif operation == "SET_VIEW" and 1 <= len(arguments) <= 2:
                    online = c.workshop.console.players()
                    player = arguments[1] if len(arguments) == 2 else (online[0] if len(online) == 1 else "")
                    print("VIEW " + coords(c.workshop.set_view(player, arguments[0].lower())), flush=True)
                elif operation == "API_PLAYER_PROBE":
                    probe_player(c.workshop)
                elif operation == "MEASURE":
                    print("STATS " + json.dumps(c.measurements()), flush=True)
                elif operation == "DEMO":
                    online = c.workshop.console.players()
                    run_demo(c, online[0] if len(online) == 1 else None, reset_after="RESET" in [a.upper() for a in arguments])
                else:
                    print("Unknown command or invalid arguments. Type HELP.", flush=True)
            except (ValueError, ServerError, KeyError) as exc:
                print(f"Error: {exc}", flush=True)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        c.stop()
        if worker and worker.is_alive():
            worker.join()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-dir", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=SETTINGS_PATH)
    parser.add_argument("--java", default="java")
    parser.add_argument("--mobius-origin", default=os.environ.get("MOBIUS_ORIGIN"))
    parser.add_argument("--mobius-url", help="Latest CIN URL for MOBIUS (default: local telemetry/la)")
    parser.add_argument("--mobius-device-id", default="pi5")
    parser.add_argument("--mobius-poll-hz", type=float, default=20.)
    parser.add_argument("--mobius-diagnostics", action="store_true",
                        help="report Mobius transport and gesture timing once per second in remote mode")
    parser.add_argument("--backup", type=Path, help="use a verified backup made while the server was stopped")
    parser.add_argument("--classic", action="store_true", help="use the original floor pickup and placement stations")
    parser.add_argument("--demo", action="store_true", help="run the scenario after starting and validating the live server")
    parser.add_argument("--reset-after", action="store_true", help="reset at the end of the automatic demo")
    parser.add_argument("--exit-after", action="store_true", help="stop server after preparation or demo")
    args = parser.parse_args(argv)
    if not isfinite(args.mobius_poll_hz) or not 0 < args.mobius_poll_hz <= 60:
        parser.error("--mobius-poll-hz must be greater than zero and no more than 60.")
    try:
        config = Settings.load(args.settings)
        directory = args.server_dir.resolve(strict=True)
        level, origin = verify_local_config(directory, config)
        if loopback_open(config.game_port) or loopback_open(config.api_port):
            raise ServerError("The configured server ports already have a listener.")
        LOGS.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = args.backup or LOGS / f"minecraft_before_phase2_{stamp}.zip"
        if args.backup:
            verify_backup(backup, level)
        else:
            create_backup(directory, level, backup)
        print(f"BACKUP {backup}", flush=True)
        log = LOGS / f"minecraft_server_{stamp}.log"
        print(f"SERVER_LOG {log}", flush=True)
        with ServerConsole(directory, args.java, config.jar, config.game_port, config.api_port, log) as console:
            print(f"SERVER_READY game=127.0.0.1:{config.game_port} api={config.api_port} origin={origin}", flush=True)
            with PiClient(config.api_port, origin) as pi:
                workshop = Workspace(config, console, pi, conveyors=not args.classic)
                workshop.create()
                probe_blocks(workshop)
                controller = RobotController(workshop, Humanoid(workshop))
                if args.classic:
                    workshop.run([f"kill {controller.robot.crate_selector(config.tag + '_belt_' + lane)}"
                                  for lane in ("input", "output")])
                controller.spawn()
                server_verification(controller)
                with controller.belts.running() if controller.belts else nullcontext():
                    if args.demo:
                        run_demo(controller, reset_after=args.reset_after)
                    if not args.exit_after:
                        shell(controller, mobius_url=args.mobius_url, mobius_origin=args.mobius_origin,
                              mobius_device_id=args.mobius_device_id,
                              mobius_poll_hz=args.mobius_poll_hz, mobius_diagnostics=args.mobius_diagnostics)
    except (ServerError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
