"""Original black/white humanoid assembled from vanilla block displays."""

from __future__ import annotations

from math import cos, dist, radians, sin
from time import monotonic

from .client import ServerError
from .workspace import CRATE_SCALE, FLOOR_CRATE_SIDE, Point, Workspace, entity_coords


# Each part has its own local offset. The robot faces +Z at yaw zero.
PARTS = (
    ("white_concrete", (-.52, 5.33, -.40), (1.04, 1.04, .80)),  # head
    ("black_concrete", (-.47, 5.57, .40), (.94, .51, .045)),     # visor
    ("gray_concrete", (-.24, 4.97, -.25), (.48, .40, .50)),     # neck
    ("white_concrete", (-.86, 3.61, -.43), (1.72, 1.36, .86)),  # chest
    ("black_concrete", (-.58, 3.18, -.32), (1.16, .45, .64)),   # waist
    ("light_gray_concrete", (-.69, 2.85, -.36), (1.38, .40, .72)),
    *((material, (side * x - width / 2, y, z), (width, length, depth))
      for side in (-1, 1)
      for material, x, y, z, width, length, depth in (
          ("white_concrete", 1.04, 4.45, -.40, .48, .52, .80),
          ("white_concrete", 1.18, 3.64, -.29, .42, .85, .58),
          ("gray_concrete", 1.18, 3.40, -.26, .37, .27, .52),
          ("white_concrete", 1.16, 2.53, -.19, .37, .90, .52),
          ("black_concrete", 1.17, 2.35, -.03, .32, .29, .43),
          ("white_concrete", .43, 1.65, -.32, .55, 1.22, .64),
          ("gray_concrete", .43, 1.37, -.29, .49, .30, .58),
          ("white_concrete", .43, .30, -.31, .49, 1.10, .61),
          ("black_concrete", .43, .00, -.35, .56, .30, .98),
      )),
)
STATUS_COLOR = {"idle": "light_blue", "moving": "yellow", "pick": "orange", "carrying": "orange", "place": "lime", "complete": "lime"}
CRATE = (
    ("spruce_planks", (0, 0, 0), (1, 1, 1)),
    ("dark_oak_planks", (-.025, .03, -.025), (1.05, .13, 1.05)),
    ("dark_oak_planks", (-.025, .84, -.025), (1.05, .14, 1.05)),
    ("birch_planks", (.16, -.012, -.035), (.12, 1.03, 1.07)),
    ("birch_planks", (.72, -.012, -.035), (.12, 1.03, 1.07)),
    ("white_concrete", (.33, 1.01, .33), (.34, .015, .27)),
    ("black_concrete", (.39, 1.026, .39), (.22, .01, .045)),
    ("yellow_concrete", (.42, .52, -.04), (.16, .18, .026)),
)


def _floats(values) -> str:
    return "[" + ",".join(f"{value:.5f}f" for value in values) + "]"


def transformation(offset, scale, rotation=0.0) -> str:
    quaternion = sin(rotation / 2), 0.0, 0.0, cos(rotation / 2)
    return (f"{{translation:{_floats(offset)},scale:{_floats(scale)},"
            f"left_rotation:{_floats(quaternion)},right_rotation:[0f,0f,0f,1f]}}")


class Humanoid:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self.s = workspace.settings
        self.robot_tag = self.s.tag + "_robot"
        self.status_tag = self.s.tag + "_signal"
        self.cargo_tag = self.s.tag + "_cargo"
        self.crate_tag = self.s.tag + "_crate"
        self.walking = False
        self._phase = 0.0
        self._last_point = self.s.start
        self._last_animation = 0.0
        self._swing = 0.0
        self._carrying = False

    def display(self, point: Point, material: str, offset, scale, tags, yaw: float = 0, duration: int = 2) -> str:
        tag_list = ",".join(f'"{tag}"' for tag in tags)
        return (f"summon minecraft:block_display {entity_coords(self.s.world(point))} "
                f'{{Tags:[{tag_list}],Rotation:[{yaw:.2f}f,0f],view_range:5f,teleport_duration:{duration},'
                f'interpolation_duration:3,block_state:"minecraft:{material}",'
                f'transformation:{transformation(offset, scale)}}}')

    def part_tag(self, index: int) -> str:
        return f"{self.robot_tag}_{index}"

    def spawn(self, point: Point, yaw: float) -> None:
        commands = [f"kill @e[type=minecraft:block_display,tag={self.robot_tag}]"]
        scale = self.s.robot_scale
        for index, (material, offset, size) in enumerate(PARTS):
            commands.append(self.display(point, material, tuple(v * scale for v in offset),
                                         tuple(v * scale for v in size), (self.robot_tag, self.part_tag(index)), yaw))
        commands.append(self.display(point, "light_blue_concrete", (-.24 * scale, 4.44 * scale, .43 * scale),
                                     (.48 * scale, .16 * scale, .074 * scale), (self.robot_tag, self.status_tag), yaw))
        self.workspace.run(commands)
        self.walking, self._phase, self._last_point = False, 0.0, point
        self._last_animation = monotonic()
        self._swing = 0.0

    def limb_pose(self, swing: float) -> list[str]:
        commands = []
        scale = self.s.robot_scale
        for index, (_, (x, y, z), size) in enumerate(PARTS[6:], 6):
            side, part = divmod(index - 6, 9)
            arm = part < 5
            pivot_y = 4.60 if arm else 2.88
            amplitude = radians(22 if arm else 27)
            angle = amplitude * swing * (-1 if (side == 0) == arm else 1)
            if arm and self._carrying:
                angle = radians(-20)
            dy = y - pivot_y
            rotated = (x, pivot_y + cos(angle) * dy - sin(angle) * z, sin(angle) * dy + cos(angle) * z)
            transform = transformation(tuple(v * scale for v in rotated), tuple(v * scale for v in size), angle)
            selector = f"@e[type=minecraft:block_display,tag={self.part_tag(index)},limit=1]"
            commands.append(f"data merge entity {selector} {{start_interpolation:0,transformation:{transform}}}")
        return commands

    def pose(self, point: Point, yaw: float, status: str | None = None,
             trail: list[str] | None = None, quick: bool = False) -> None:
        commands = [f"tp @e[type=minecraft:block_display,tag={self.robot_tag}] {entity_coords(self.s.world(point))} {yaw:.3f} 0"]
        if status:
            commands.append(self.signal(status))
        phase = self._phase + dist(self._last_point, point) * 1.42
        animate = not quick or monotonic() - self._last_animation >= .18
        if animate:
            swing = sin(phase)
            commands.extend(self.limb_pose(swing))
        if trail:
            commands.extend(trail)
        lines = self.workspace.run(commands)
        if not any("Teleported " in line for line in lines):
            raise ServerError("Minecraft did not confirm the rig teleport.")
        if animate:
            self._last_animation = monotonic()
            self._swing = swing
        self._phase, self._last_point, self.walking = phase, point, True

    def settle(self, status: str) -> None:
        commands = [self.signal(status)] if status != "carrying" else []
        if self._swing:
            commands.extend(self.limb_pose(0.0))
        if commands:
            self.workspace.run(commands)
        self._swing = 0.0
        self.walking = False

    def signal(self, status: str) -> str:
        color = STATUS_COLOR[status]
        return (f'data merge entity @e[type=minecraft:block_display,tag={self.status_tag},limit=1] '
                f'{{block_state:"minecraft:{color}_concrete"}}')

    def cargo(self, point: Point, yaw: float, phase: str, status: str) -> None:
        scale = self.s.robot_scale
        # Each command set updates a single project-tagged object. Validate the replacement before discarding the old display.
        pending = self.cargo_tag + "_pending"
        root = pending + "_root"
        if phase == "carrying":
            side = 1.06 * CRATE_SCALE * scale
            shapes = self.crate_shapes(point, yaw, pending, root, (-side / 2, 2.60 * scale, .68 * scale), side, 2)
        else:
            shapes = self.crate_shapes(point, yaw, pending, root, duration=2)
        self.workspace.run([f"kill @e[type=minecraft:block_display,tag={pending}]", *shapes])
        result = self.workspace.run([f"execute if entity @e[type=minecraft:block_display,tag={pending},limit=1]"])
        if not any("Test passed" in line for line in result):
            raise ServerError("New cargo display could not be verified; kept the previous display.")
        tags = (self.crate_tag, self.robot_tag) if phase == "carrying" else (self.crate_tag,)
        self._carrying = phase == "carrying"
        self.workspace.run([
            f"kill @e[type=minecraft:block_display,tag={self.crate_tag}]",
            f"kill @e[type=minecraft:block_display,tag={self.cargo_tag}]",
            f"tag @e[type=minecraft:block_display,tag={root},tag={pending}] add {self.cargo_tag}",
            *(f"tag @e[type=minecraft:block_display,tag={pending}] add {tag}" for tag in tags),
            f"tag @e[type=minecraft:block_display,tag={root}] remove {root}",
            f"tag @e[type=minecraft:block_display,tag={pending}] remove {pending}",
            self.signal(status), *self.limb_pose(0.0),
        ])
        self.walking = False
        self._swing = 0.0

    def crate_shapes(self, point: Point, yaw: float, tag: str, root: str,
                     offset=(-FLOOR_CRATE_SIDE / 2, .02, -FLOOR_CRATE_SIDE / 2),
                     side=FLOOR_CRATE_SIDE, duration=3) -> list[str]:
        return [self.display(point, material, tuple(a + side * b for a, b in zip(offset, position)),
                             tuple(side * v for v in size), (tag, root) if i == 0 else (tag,), yaw, duration)
                for i, (material, position, size) in enumerate(CRATE)]

    @staticmethod
    def crate_selector(tag: str) -> str:
        return f"@e[type=minecraft:block_display,tag={tag}]"

    def clear_cargo(self, status: str) -> None:
        self._carrying = False
        self.workspace.run([f"kill {self.crate_selector(self.crate_tag)}", self.signal(status), *self.limb_pose(0)])
        self.walking = False
        self._swing = 0.0
