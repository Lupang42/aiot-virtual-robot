"""Reserved Minecraft floor, screen mapping, and bounded workspace writes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from .client import PiClient, ServerConsole, ServerError


Point = tuple[float, float]
Cell = tuple[int, int]
SETTINGS_PATH = Path(__file__).resolve().parents[1] / "config" / "minecraft_settings.json"
CONVEYOR_WIDTH = 5
CRATE_SCALE = 1.5
FLOOR_CRATE_SIDE = 1.16 * CRATE_SCALE


@dataclass(frozen=True)
class Settings:
    jar: str
    game_port: int
    api_port: int
    api_origin: tuple[int, int, int] | None
    origin: tuple[int, int, int]
    size: int
    logical_extent: float
    start: Point
    pickup: Point
    drop: Point
    pick_radius: float
    drop_radius: float
    robot_scale: float
    speed: float
    render_hz: float
    observer_height: float
    observer_offset: float
    observer_oblique_height: float | None = None

    @classmethod
    def load(cls, file: Path = SETTINGS_PATH) -> Settings:
        values = json.loads(file.read_text(encoding="utf-8"))
        for key in ("origin", "api_origin", "start", "pickup", "drop"):
            if values[key] is not None:
                values[key] = tuple(values[key])
        return cls(**values)

    def __post_init__(self) -> None:
        expected = (self.logical_extent, self.pick_radius, self.drop_radius, self.robot_scale,
                    self.speed, self.render_hz, self.observer_height, self.observer_offset)
        if self.observer_oblique_height is not None:
            expected += (self.observer_oblique_height,)
        if not all(math.isfinite(n) and n > 0 for n in expected) or not 24 <= self.size <= 56:
            raise ValueError("Invalid workspace dimensions or motion settings.")
        if len(self.origin) != 3 or any(type(v) is not int for v in self.origin) or not -63 <= self.origin[1] <= 300:
            raise ValueError("Workspace origin requires three block coordinates inside build height.")
        if any(len(p) != 2 or not all(self.margin + 2 <= v <= self.size - self.margin - 2 for v in p)
               for p in (self.start, self.pickup, self.drop)):
            raise ValueError("Configured station cannot fit safely in the workspace.")
        if any(math.dist(a, b) <= 6 for a, b in ((self.start, self.pickup), (self.start, self.drop), (self.pickup, self.drop))):
            raise ValueError("Keep the three workspace stations separated.")
        if not (2.35 * self.robot_scale < self.pick_radius and 2.35 * self.robot_scale < self.drop_radius):
            raise ValueError("PICK and PLACE radii must exceed cargo clearance.")

    @property
    def margin(self) -> float:
        return 2.45 * self.robot_scale

    @property
    def tag(self) -> str:
        return "aiot_phase2_" + "_".join(str(v).replace("-", "m") for v in (*self.origin, self.size))

    def world(self, point: Point, height: float = 1) -> tuple[float, float, float]:
        return self.origin[0] + point[0], self.origin[1] + height, self.origin[2] + point[1]

    def screen(self, point: Point) -> Point:
        scale = self.size / self.logical_extent
        return point[0] * scale, point[1] * scale

    def contains(self, point: Point) -> bool:
        return all(self.margin <= v <= self.size - self.margin for v in point)


def coords(values) -> str:
    return " ".join(f"{value:.4f}".rstrip("0").rstrip(".") if not isinstance(value, int) else str(value) for value in values)


def entity_coords(values) -> str:
    """Decimal X/Z prevent vanilla entity commands from snapping to block centers."""
    return " ".join(f"{value:.4f}" for value in values)


def inside_overworld(command: str) -> str:
    return f"execute in minecraft:overworld run {command}"


@dataclass(frozen=True)
class ConveyorLane:
    station: Point
    left: int
    right: int
    color: str

    @property
    def rows(self) -> range:
        first = math.floor(self.station[1]) - CONVEYOR_WIDTH // 2
        return range(first, first + CONVEYOR_WIDTH)

    @property
    def end(self) -> Point:
        # Include the bands and label when allowing a diagonally facing crate to clear the end.
        return self.right - .54 * FLOOR_CRATE_SIDE * math.sqrt(2), self.station[1]

    def accepts(self, point: Point) -> bool:
        x, z = point
        rows = self.rows
        return self.left + 0.65 <= x <= self.right - 1.35 and rows.start + .65 <= z <= rows.stop - .65

    def material(self, cell: Cell) -> str | None:
        x, z = cell
        rows = self.rows
        if not (self.left <= x < self.right and z in rows):
            return None
        if z in (rows.start, rows.stop - 1):
            return f"{self.color}_concrete" if (x - self.left) % 3 == 0 else "polished_deepslate"
        return "iron_block" if x % 2 == 0 else "black_concrete"


class Workspace:
    def __init__(self, settings: Settings, console: ServerConsole, pi: PiClient, *, conveyors: bool = False) -> None:
        self.settings, self.console, self.pi = settings, console, pi
        self.ready = False
        self._tag = settings.tag + "_workspace"
        self.lanes: tuple[ConveyorLane, ConveyorLane] | None = None
        if conveyors:
            def lane(station: Point, color: str) -> ConveyorLane:
                left = math.floor(station[0]) - 2
                right = min(math.floor(settings.size - settings.margin), math.floor(station[0]) + 14)
                if left < 1 or right - station[0] < 4:
                    raise ValueError("The conveyor station needs room to its right inside the workspace.")
                return ConveyorLane(station, left, right, color)

            feed, output = lane(settings.pickup, "orange"), lane(settings.drop, "lime")
            if abs(feed.rows.start - output.rows.start) < CONVEYOR_WIDTH:
                raise ValueError(f"Leave at least {CONVEYOR_WIDTH} rows between conveyor stations.")
            self.lanes = feed, output

    def run(self, commands: list[str]) -> list[str]:
        return self.console.batch([inside_overworld(command) for command in commands])

    def cell_world(self, cell: Cell) -> tuple[int, int, int]:
        x, z = cell
        if not (0 <= x < self.settings.size and 0 <= z < self.settings.size):
            raise ValueError("Floor change is outside the owned workspace.")
        ox, y, oz = self.settings.origin
        return ox + x, y, oz + z

    def palette(self, cell: Cell) -> str:
        x, z = cell
        end = self.settings.size - 1
        if x in (0, end) or z in (0, end):
            return "polished_deepslate"
        for lane in self.lanes or ():
            material = lane.material(cell)
            if material is not None:
                return material
        center = self.settings.size // 2
        if z in (1, 2, 3) and abs(x - center) <= 3 - z:
            return "cyan_concrete"
        stations = [(self.settings.start, "blue")]
        if self.lanes is None:
            stations.extend(((self.settings.pickup, "orange"), (self.settings.drop, "lime")))
        for point, color in stations:
            if max(abs(x - int(point[0])), abs(z - int(point[1]))) <= 3:
                return f"{color}_concrete" if max(abs(x - int(point[0])), abs(z - int(point[1]))) == 3 else f"{color}_terracotta"
        return "light_gray_concrete" if x % 8 == 0 or z % 8 == 0 else "white_concrete"

    def floor_commands(self) -> list[str]:
        commands = []
        size = self.settings.size
        for z in range(size):
            start = 0
            color = self.palette((0, z))
            for x in range(1, size + 1):
                next_color = self.palette((x, z)) if x < size else None
                if next_color != color:
                    a, b = coords(self.cell_world((start, z))), coords(self.cell_world((x - 1, z)))
                    commands.append(f"setblock {a} minecraft:{color}" if a == b else f"fill {a} {b} minecraft:{color}")
                    start, color = x, next_color
        return commands

    def create(self) -> None:
        s = self.settings
        start = self.cell_world((0, 0))
        far = self.cell_world((s.size - 1, s.size - 1))
        self.run([f"forceload add {start[0]} {start[2]} {far[0]} {far[2]}"])
        check = f"execute if entity @e[type=minecraft:marker,tag={self._tag},limit=1]"
        if any("Test passed" in line for line in self.run([check])):
            if not self.ready:
                self.run(self.floor_commands())
            self.ready = True
            return
        # Verify the complete writable/rendered prism before creating its first block.
        self.pi.require_air(start, (far[0], far[1] + math.ceil(7 * s.robot_scale) + 2, far[2]))
        self.run(self.floor_commands())
        marker_position = coords(s.world((0.5, 0.5)))
        self.run([f'summon minecraft:marker {marker_position} {{Tags:["{self._tag}"]}}'])
        if not any("Test passed" in line for line in self.run([check])):
            raise ServerError("The workspace ownership marker could not be verified.")
        self.ready = True

    def path_color(self, cell: Cell, visible: bool) -> str | None:
        self.cell_world(cell)
        old = self.palette(cell)
        return ("light_blue_concrete" if visible else old) if old in ("white_concrete", "light_gray_concrete") else None

    def path_commands(self, cells: set[Cell], visible: bool) -> list[str]:
        commands = []
        runs: list[tuple[int, int, int, str]] = []
        for x, z in sorted(cells, key=lambda cell: (cell[1], cell[0])):
            material = self.path_color((x, z), visible)
            if material is None:
                continue
            if runs and runs[-1][0] == z and runs[-1][2] == x - 1 and runs[-1][3] == material:
                row, first, _, old = runs[-1]
                runs[-1] = row, first, x, old
            else:
                runs.append((z, x, x, material))
        for z, first, last, material in runs:
            a = coords(self.cell_world((first, z)))
            if first == last:
                commands.append(f"setblock {a} minecraft:{material}")
            else:
                b = coords(self.cell_world((last, z)))
                commands.append(f"fill {a} {b} minecraft:{material}")
        return commands

    def change_path(self, cells: set[Cell], visible: bool) -> None:
        commands = self.path_commands(cells, visible)
        if commands:
            self.run(commands)

    def replay_cells(self, points: tuple[Point, ...]) -> set[Cell]:
        if not points:
            return set()
        cells = {(math.floor(points[0][0]), math.floor(points[0][1]))}
        for (x, z), (end_x, end_z) in zip(points, points[1:]):
            dx, dz = end_x - x, end_z - z
            count = max(1, math.ceil(2 * max(abs(dx), abs(dz))))
            cells.update((math.floor(x + dx * i / count), math.floor(z + dz * i / count))
                         for i in range(1, count + 1))
        return {cell for cell in cells if self.path_color(cell, True) is not None}

    def replace_path(self, erase: set[Cell], show: set[Cell]) -> None:
        commands = self.path_commands(erase, False) + self.path_commands(show, True)
        if commands:
            self.run(commands)

    def set_view(self, player: str, view: str = "top") -> tuple[float, float, float]:
        if player not in self.console.players():
            raise ServerError(f"Player '{player}' is not connected.")
        if view not in ("top", "oblique"):
            raise ValueError("View must be 'top' or 'oblique'.")
        s = self.settings
        offset = 0 if view == "top" else s.observer_offset
        oblique_height = s.observer_oblique_height if s.observer_oblique_height is not None else s.observer_height * 0.65
        height = s.observer_height if view == "top" else oblique_height
        position = s.world((s.size / 2, s.size / 2 + offset), height)
        pitch = math.degrees(math.atan2(height, offset))
        self.run([f"gamemode spectator {player}", f"tp {player} {entity_coords(position)} 180 {pitch:.3f}"])
        return position
