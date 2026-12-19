"""Orientation-independent pointing pose from the recognizer's current hand."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .gesture_recognition import COMMANDS, LANDMARK_COUNT, GestureFrame
from .move_stabilization import MoveDecision, usable_tip


@dataclass(frozen=True)
class FingerSettings:
    index_bend_deg: float = 35.0
    index_reach: float = 0.88
    curled_bend_deg: float = 45.0
    curled_reach: float = 0.80
    min_bone_ratio: float = 0.035
    unsupported_confidence: float = 0.7

    def __post_init__(self) -> None:
        if not (
            0 < self.index_bend_deg < self.curled_bend_deg < 180
            and 0 < self.curled_reach < self.index_reach <= 1
            and 0 < self.min_bone_ratio < 1 and 0 <= self.unsupported_confidence <= 1
        ):
            raise ValueError("Set separated straight/curled thresholds and valid relative lengths.")


@dataclass(frozen=True)
class FingerPose:
    valid: bool = False
    index_extended: bool = False
    others_curled: bool = False
    source: str | None = None
    palm_open: bool = False
    pointing_relaxed: bool = False
    index_bend: float = 0.0
    index_reach: float = 0.0
    index_tucked: bool = False
    thumb_up: bool = False
    pinky_vertical: str | None = None
    index_mcp_bend: float = 0.0
    other_extension: tuple[float, ...] = ()

    @property
    def pointing(self) -> bool:
        return self.valid and self.index_extended and self.others_curled


def finger_pose(
    frame: GestureFrame, width: int, height: int, settings: FingerSettings = FingerSettings(),
) -> FingerPose:
    if width <= 0 or height <= 0 or len(frame.landmarks) != LANDMARK_COUNT:
        return FingerPose()
    image = np.asarray([(p.x * width, p.y * height, p.z * width) for p in frame.landmarks])
    if not np.isfinite(image).all() or usable_tip(frame) is None:
        return FingerPose()

    source = "world" if frame.world_landmarks else "image"
    points = image if source == "image" else np.asarray([(p.x, p.y, p.z) for p in frame.world_landmarks])
    if points.shape != (LANDMARK_COUNT, 3) or not np.isfinite(points).all():
        return FingerPose()
    scale = max(np.linalg.norm(points[9] - points[0]), np.linalg.norm(points[17] - points[5]))
    if scale < 1e-8:
        return FingerPose()

    bones = np.diff(points[5:21].reshape(4, 4, 3), axis=1)
    lengths = np.linalg.norm(bones, axis=2)
    if np.any(lengths < scale * settings.min_bone_ratio):
        return FingerPose()
    units = bones / lengths[:, :, None]
    angles = np.arccos(np.clip((units[:, :-1] * units[:, 1:]).sum(axis=2), -1, 1))
    bend = np.degrees(angles).max(axis=1)
    reach = np.linalg.norm(bones.sum(axis=1), axis=1) / lengths.sum(axis=1)
    extended = bend[0] <= settings.index_bend_deg and reach[0] >= settings.index_reach
    curled = (bend[1:] >= settings.curled_bend_deg) | (reach[1:] <= settings.curled_reach)
    # A relaxed open hand may have slight PIP/DIP bend. Thumb-out keeps it
    # separated from a closed fist with only the thumb raised.
    long_fingers_open = np.all((bend <= 49) & (reach >= 0.82))
    thumb_out = np.linalg.norm(points[4] - points[5]) >= scale * 0.50
    # Helps an established MOVE survive a slight bend without allowing a palm or V sign.
    relaxed_index = bend[0] <= 48 and reach[0] >= 0.83
    relaxed_other_fingers = np.all((bend[1:] >= 37) | (reach[1:] <= 0.86))
    bases = points[[5, 9, 13, 17]]
    palm_rays = bases - points[0]
    palm_rays /= np.maximum(np.linalg.norm(palm_rays, axis=1, keepdims=True), 1e-8)
    extension = (bones.sum(axis=1) * palm_rays).sum(axis=1) / scale
    index_mcp_bend = np.degrees(np.arccos(np.clip(units[0, 0] @ palm_rays[0], -1, 1)))
    index_tucked = extension[0] < -.08
    bent_fingers = (bend >= settings.curled_bend_deg) | (reach <= settings.curled_reach)
    tucked = (extension <= .13) | (bent_fingers & (extension < .38))
    index_not_pointing = not extended or extension[0] < -.035
    thumb_up = tucked.all() and index_not_pointing and _raised_thumb(points, image)
    pinky = None
    if (tucked[:3].all() and index_not_pointing and bend[3] <= settings.index_bend_deg
            and reach[3] >= settings.index_reach and extension[3] >= .27
            and np.linalg.norm(points[4] - points[5]) <= .64 * scale):
        pinky = _pinky_vertical(image)
    return FingerPose(True, bool(extended), bool(curled.all()), source, bool(long_fingers_open and thumb_out),
                      bool(relaxed_index and relaxed_other_fingers), float(bend[0]), float(reach[0]),
                      bool(index_tucked), bool(thumb_up), pinky, float(index_mcp_bend), tuple(map(float, extension[1:])))


def _pinky_vertical(image: np.ndarray) -> str | None:
    planar = image[:, :2]
    palm = max(np.linalg.norm(planar[9] - planar[0]), np.linalg.norm(planar[17] - planar[5]))
    pinky = planar[20] - planar[17]
    length = np.linalg.norm(pinky)
    if palm > 1e-8 and length >= .35 * palm and abs(pinky[1]) >= .78 * length:
        return "UP" if pinky[1] < 0 else "DOWN"
    return None


def _raised_thumb(points: np.ndarray, image: np.ndarray) -> bool:
    """Require an extended thumb above the tucked fingertips in image coordinates."""
    chord = np.linalg.norm(points[4] - points[2])
    thumb_length = np.linalg.norm(np.diff(points[2:5], axis=0), axis=1).sum()
    if thumb_length <= 1e-8 or chord < .88 * thumb_length:
        return False
    planar = image[:, :2]
    palm = max(np.linalg.norm(planar[9] - planar[0]), np.linalg.norm(planar[17] - planar[5]))
    thumb = planar[4] - planar[2]
    length = np.linalg.norm(thumb)
    return bool(palm > 1e-8 and length >= .42 * palm and -thumb[1] >= .72 * length
                and planar[5, 1] - planar[4, 1] >= .22 * palm
                and np.min(planar[[8, 12, 16, 20], 1] - planar[4, 1]) >= .18 * palm
                and np.linalg.norm(planar[4] - planar[5]) >= .42 * palm)


def geometry_command(frame: GestureFrame, finger: FingerPose, settings: FingerSettings) -> MoveDecision:
    if not finger.valid:
        return MoveDecision()
    if frame.command is not None and frame.command != "MOVE":
        return MoveDecision(frame.command)
    label = frame.gesture
    unsupported = label not in COMMANDS and label not in (None, "", "None", "Unknown")
    if unsupported and frame.confidence is not None and frame.confidence >= settings.unsupported_confidence:
        return MoveDecision()
    if finger.pointing:
        tip = usable_tip(frame)
        if tip is not None:
            return MoveDecision("MOVE", tip)
    return MoveDecision()
