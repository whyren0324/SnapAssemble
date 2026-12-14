"""Beat-synced Shorts director: geometric classification, 5-pick-3 tricks, drive-off, and HUD overlay."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audio_beats import BeatPlan

ALL_SHORT_TRICKS: tuple[str, ...] = (
    "snap_bounce",
    "bullet_time",
    "beat_closeup",
    "xray_flash",
    "wheel_spin_stamp",
)


@dataclass
class WheelInfo:
    """Geometrically detected wheel metadata for rolling and spin-in animations."""

    part_index: int
    center: np.ndarray
    radius: float


@dataclass
class AssemblyGroup:
    """A beat-synced batch of parts (often symmetric pairs) landing on one musical hit."""

    part_indices: list[int]
    snap_time: float
    fly_start_time: float
    fly_vecs: dict[int, np.ndarray]
    is_wheel_group: bool
    is_top_stamp: bool
    cluster_center: np.ndarray
    cluster_size: float


@dataclass
class ShortPlan:
    """Complete frame-by-frame choreography plan for a 20-30s beat-synced Short."""

    fps: int
    total_frames: int
    total_duration: float
    seed: int
    tricks: list[str]
    drop_time: float
    bullet_start: float
    bullet_end: float
    assembly_end: float
    drive_start: float
    wheel_map: dict[int, WheelInfo]
    groups: list[AssemblyGroup]
    part_to_group: dict[int, int]
    xray_windows: list[tuple[float, float]]
    closeup_windows: list[tuple[float, float, np.ndarray, float]]
    beat_times: list[float]
    snap_times: list[float]


def get_font_path() -> Path:
    """Locate bundled Tilt Warp TTF font across source and PyInstaller execution."""
    import sys

    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    cand = base / "assets" / "fonts" / "TiltWarp-Regular.ttf"
    if cand.is_file():
        return cand
    win_arial = Path(r"C:\Windows\Fonts\arialbd.ttf")
    return win_arial


def classify_wheels(parts: list[Any], mn: np.ndarray, mx: np.ndarray) -> dict[int, WheelInfo]:
    """Detect wheel parts purely from geometry (ground contact + circular X-Z profile)."""
    total_h = float(mx[2] - mn[2])
    ground_tol = max(0.004, total_h * 0.08)
    wheels: dict[int, WheelInfo] = {}

    for idx, p in enumerate(parts):
        dx, dy, dz = float(p.size[0]), float(p.size[1]), float(p.size[2])
        if dx < 1e-4 or dz < 1e-4:
            continue
        if float(p.bounds_min[2]) > ground_tol:
            continue
        aspect_xz = dx / dz
        if not (0.78 <= aspect_xz <= 1.28):
            continue
        # Wheel thickness along lateral Y must be smaller than wheel diameter
        if dy > max(dx, dz) * 0.92:
            continue
        radius = 0.25 * (dx + dz)
        wheels[idx] = WheelInfo(
            part_index=idx,
            center=np.asarray(p.center, dtype=np.float64),
            radius=float(max(radius, 1e-4)),
        )
    return wheels


def _pair_symmetric_parts(
    ordered_indices: list[int],
    parts: list[Any],
    center: np.ndarray,
    size: float,
) -> list[list[int]]:
    """Pair left-right symmetric parts along Y so matching sides assemble together."""
    tol_pos = size * 0.045
    tol_dim = size * 0.04
    used: set[int] = set()
    units: list[list[int]] = []

    for idx in ordered_indices:
        if idx in used:
            continue
        p = parts[idx]
        used.add(idx)
        pair_idx: int | None = None
        if abs(float(p.center[1] - center[1])) > tol_pos * 0.6:
            target_y = 2.0 * float(center[1]) - float(p.center[1])
            best_score = float("inf")
            for cand in ordered_indices:
                if cand in used:
                    continue
                q = parts[cand]
                pos_err = math.hypot(float(q.center[0] - p.center[0]), float(q.center[2] - p.center[2]))
                y_err = abs(float(q.center[1]) - target_y)
                dim_err = float(np.linalg.norm(q.size - p.size))
                if pos_err <= tol_pos and y_err <= tol_pos and dim_err <= tol_dim:
                    score = pos_err + y_err + dim_err
                    if score < best_score:
                        best_score = score
                        pair_idx = cand
        if pair_idx is not None:
            used.add(pair_idx)
            units.append([idx, pair_idx])
        else:
            units.append([idx])
    return units


def build_short_plan(
    parts: list[Any],
    mn: np.ndarray,
    mx: np.ndarray,
    beat_plan: BeatPlan,
    fps: int = 30,
    seed: int | None = None,
    forced_tricks: list[str] | None = None,
    part_roles: dict[str, str] | None = None,
) -> ShortPlan:
    """Create a 5-pick-3 beat-synced Short choreography plan driven by BeatPlan."""
    actual_seed = seed if seed is not None else random.SystemRandom().randint(1000, 999999)
    rng = random.Random(actual_seed)

    if forced_tricks:
        tricks = [t for t in forced_tricks if t in ALL_SHORT_TRICKS][:3]
        while len(tricks) < 3:
            cand = rng.choice(ALL_SHORT_TRICKS)
            if cand not in tricks:
                tricks.append(cand)
    else:
        tricks = rng.sample(list(ALL_SHORT_TRICKS), 3)

    center = (mn + mx) * 0.5
    size = float(max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]))
    roles = part_roles or {}
    explicit_wheels = {
        idx: WheelInfo(
            part_index=idx,
            center=np.asarray(p.center, dtype=np.float64),
            radius=float(max(0.25 * (float(p.size[0]) + float(p.size[2])), 1e-4)),
        )
        for idx, p in enumerate(parts)
        if roles.get(p.name) in ("wheel_rubber", "wheel_wood")
    }
    wheel_map = explicit_wheels if explicit_wheels else classify_wheels(parts, mn, mx)

    # Order non-base parts using existing peel schedule order (start_frame ascending)
    non_base = [i for i, p in enumerate(parts) if not p.is_base]
    ordered = sorted(non_base, key=lambda i: (parts[i].start_frame, float(parts[i].center[2])))

    units = _pair_symmetric_parts(ordered, parts, center, size)

    drop_time = beat_plan.drop_time
    use_bullet = "bullet_time" in tricks

    # Reserve ~2.7s at the end for finished lock-in + drive-off across tabletop
    drive_reserve = 2.75
    bullet_delay = 1.15 if use_bullet else 0.45
    asm_earliest = drop_time + bullet_delay
    asm_latest = max(asm_earliest + 4.0, beat_plan.duration - drive_reserve)

    # Collect beats in [asm_earliest, asm_latest] for crisp assembly snaps
    asm_beats = [bt for bt in beat_plan.beat_times if asm_earliest <= bt <= asm_latest]
    if len(asm_beats) < 8:
        step = (asm_latest - asm_earliest) / 14.0
        asm_beats = [asm_earliest + k * step for k in range(15)]

    # Cap to 12..18 dramatic beat-synced assembly hits (using every beat or grouping cleanly)
    if len(asm_beats) > 18:
        # Subsample evenly while preserving exact beat hits
        idxs = np.linspace(0, len(asm_beats) - 1, 16, dtype=int)
        asm_beats = [asm_beats[int(i)] for i in sorted(set(idxs.tolist()))]

    n_groups = min(len(asm_beats), max(1, len(units)))
    batched_units = np.array_split(np.arange(len(units)), n_groups)

    fly_dist = size * 1.02
    use_wheel_stamp = "wheel_spin_stamp" in tricks
    top_cut = float(mn[2] + (mx[2] - mn[2]) * 0.62)

    groups: list[AssemblyGroup] = []
    part_to_group: dict[int, int] = {}
    snap_times: list[float] = []

    for g_idx, u_slice in enumerate(batched_units):
        snap_t = float(asm_beats[g_idx])
        prev_t = float(asm_beats[g_idx - 1]) if g_idx > 0 else (drop_time + 0.35)
        flight_dur = max(0.22, min(0.42, (snap_t - prev_t) * 0.78))
        fly_start = max(drop_time + 0.25, snap_t - flight_dur)

        p_indices: list[int] = []
        for ui in u_slice:
            p_indices.extend(units[int(ui)])

        is_wheel_grp = any(pi in wheel_map for pi in p_indices) and all(pi in wheel_map for pi in p_indices)
        g_mn = np.min([parts[pi].bounds_min for pi in p_indices], axis=0)
        g_mx = np.max([parts[pi].bounds_max for pi in p_indices], axis=0)
        g_center = (g_mn + g_mx) * 0.5
        g_size = float(max(np.max(g_mx - g_mn), size * 0.24))
        is_top_grp = float(g_center[2]) >= top_cut and not is_wheel_grp

        fly_vecs: dict[int, np.ndarray] = {}
        for pi in p_indices:
            part_to_group[pi] = g_idx
            orig = parts[pi].fly_vec
            if use_wheel_stamp and pi in wheel_map:
                # Slide laterally out along axle (+/-Y) so wheel spins into axle
                side = 1.0 if float(parts[pi].center[1] - center[1]) >= 0.0 else -1.0
                v = np.array([0.0, side * fly_dist * 0.85, size * 0.10], dtype=np.float64)
            elif use_wheel_stamp and is_top_grp:
                # Stamp vertically downward from above (+Z)
                v = np.array([0.0, 0.0, fly_dist * 0.95], dtype=np.float64)
            elif orig is not None and float(np.linalg.norm(orig)) > 1e-6:
                v = np.asarray(orig, dtype=np.float64)
                # Clamp z upward so exploded parts float cleanly above tabletop
                if v[2] < 0.0:
                    v[2] = abs(v[2]) * 0.45 + size * 0.15
                v = (v / float(np.linalg.norm(v))) * fly_dist
            else:
                d = parts[pi].center - center + np.array([0.0, 0.0, size * 0.35])
                v = (d / max(float(np.linalg.norm(d)), 1e-6)) * fly_dist
            fly_vecs[pi] = v

        groups.append(
            AssemblyGroup(
                part_indices=p_indices,
                snap_time=snap_t,
                fly_start_time=fly_start,
                fly_vecs=fly_vecs,
                is_wheel_group=is_wheel_grp,
                is_top_stamp=is_top_grp,
                cluster_center=g_center,
                cluster_size=g_size,
            )
        )
        snap_times.append(snap_t)

    assembly_end = snap_times[-1] if snap_times else asm_latest
    # Drive-off starts on the next beat (or +0.40s after final snap)
    post_beats = [bt for bt in beat_plan.beat_times if bt >= assembly_end + 0.25]
    drive_start = float(post_beats[0]) if post_beats else (assembly_end + 0.42)
    total_duration = max(beat_plan.duration, drive_start + 2.2)
    total_frames = int(round(total_duration * fps))

    bullet_start = drop_time + 0.30
    bullet_end = (drop_time + bullet_delay) if use_bullet else bullet_start

    # Trick windows: xray_flash (2 brief blueprint pulses during mid-assembly)
    xray_windows: list[tuple[float, float]] = []
    if "xray_flash" in tricks and len(groups) >= 6:
        idx_a = len(groups) // 3
        idx_b = (len(groups) * 2) // 3
        for idx_x in (idx_a, idx_b):
            t0 = groups[idx_x].snap_time - 0.12
            xray_windows.append((t0, t0 + 0.52))

    # Trick windows: beat_closeup (prioritize user-tagged hero groups, then distributed slots)
    closeup_windows: list[tuple[float, float, np.ndarray, float]] = []
    if "beat_closeup" in tricks and len(groups) >= 5:
        hero_slots = [
            gi for gi, grp in enumerate(groups)
            if any(roles.get(parts[pi].name) == "hero" for pi in grp.part_indices)
        ]
        default_slots = [max(1, len(groups) // 4), len(groups) // 2, max(2, (len(groups) * 3) // 4)]
        pick_slots: list[int] = list(hero_slots[:3])
        for ds in default_slots:
            if len(pick_slots) >= 3:
                break
            if ds not in pick_slots:
                pick_slots.append(ds)
        pick_slots.sort()
        for slot in pick_slots:
            grp = groups[slot]
            t0 = max(drop_time + 0.5, grp.fly_start_time - 0.10)
            t1 = min(drive_start - 0.25, grp.snap_time + 0.65)
            if t1 > t0 + 0.35:
                closeup_windows.append((t0, t1, grp.cluster_center, grp.cluster_size))

    return ShortPlan(
        fps=fps,
        total_frames=total_frames,
        total_duration=total_duration,
        seed=actual_seed,
        tricks=tricks,
        drop_time=drop_time,
        bullet_start=bullet_start,
        bullet_end=bullet_end,
        assembly_end=assembly_end,
        drive_start=drive_start,
        wheel_map=wheel_map,
        groups=groups,
        part_to_group=part_to_group,
        xray_windows=xray_windows,
        closeup_windows=closeup_windows,
        beat_times=beat_plan.beat_times,
        snap_times=snap_times,
    )


def render_hud_overlay(
    width: int,
    height: int,
    part_count: int,
    brand_text: str = "SnapAssemble Studio",
) -> bytes:
    """Render an RGBA HUD overlay (top-left parts badge + top-right brand watermark)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = get_font_path()
    scale = min(width, height) / 1080.0
    brand_size = max(20, int(round(48.0 * scale)))
    badge_size = max(16, int(round(32.0 * scale)))
    try:
        font_brand = ImageFont.truetype(str(font_path), brand_size)
        font_badge = ImageFont.truetype(str(font_path), badge_size)
    except OSError:
        font_brand = ImageFont.load_default()
        font_badge = ImageFont.load_default()

    is_portrait = width < height
    margin_x = int(round(width * (0.055 if is_portrait else 0.035)))
    margin_y = int(round(height * (0.055 if is_portrait else 0.050)))

    # 1. Top-left pill badge: "74 PCS • 0 GLUE"
    badge_text = f"{part_count} PCS  \u2022  0 GLUE"
    tb = draw.textbbox((0, 0), badge_text, font=font_badge)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x = int(round(18 * scale))
    pad_y = int(round(10 * scale))
    pill_box = (
        margin_x,
        margin_y,
        margin_x + tw + pad_x * 2,
        margin_y + th + pad_y * 2,
    )
    draw.rounded_rectangle(
        pill_box,
        radius=int(round(14 * scale)),
        fill=(34, 30, 27, 205),
        outline=(255, 255, 255, 65),
        width=max(1, int(round(2 * scale))),
    )
    draw.text(
        (margin_x + pad_x - tb[0], margin_y + pad_y - tb[1]),
        badge_text,
        font=font_badge,
        fill=(250, 246, 238, 245),
    )

    # 2. Top-right (or safe top) brand watermark: "CyndiMelody DIY"
    clean_brand = brand_text.strip()
    if clean_brand:
        bb = draw.textbbox((0, 0), clean_brand, font=font_brand)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        bx = width - margin_x - bw - bb[0]
        by = margin_y + max(0, (pill_box[3] - pill_box[1] - bh) // 2) - bb[1]
        # Subtle warm drop-shadow + crisp dark ink for readability on warm light desk
        draw.text((bx + max(1, int(2 * scale)), by + max(1, int(2 * scale))), clean_brand, font=font_brand, fill=(255, 255, 255, 165))
        draw.text((bx, by), clean_brand, font=font_brand, fill=(38, 33, 28, 230))

    return img.tobytes()


def render_title_overlay(
    width: int,
    height: int,
    car_name: str,
) -> bytes:
    """Render bottom-safe-zone car name banner in Tilt Warp for the finished reveal."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    clean_name = car_name.strip()
    if not clean_name:
        return img.tobytes()

    draw = ImageDraw.Draw(img)
    font_path = get_font_path()
    scale = min(width, height) / 1080.0
    title_size = max(26, int(round(62.0 * scale)))
    try:
        font_title = ImageFont.truetype(str(font_path), title_size)
    except OSError:
        font_title = ImageFont.load_default()

    tb = draw.textbbox((0, 0), clean_name, font=font_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    is_portrait = width < height
    center_y = int(round(height * (0.815 if is_portrait else 0.86)))
    tx = (width - tw) // 2 - tb[0]
    ty = center_y - th // 2 - tb[1]

    pad_x = int(round(32 * scale))
    pad_y = int(round(14 * scale))
    pill = (
        (width - tw) // 2 - pad_x,
        center_y - th // 2 - pad_y,
        (width + tw) // 2 + pad_x,
        center_y + th // 2 + pad_y,
    )
    draw.rounded_rectangle(
        pill,
        radius=int(round(20 * scale)),
        fill=(255, 252, 246, 215),
        outline=(55, 45, 36, 95),
        width=max(2, int(round(2.5 * scale))),
    )
    draw.text((tx, ty), clean_name, font=font_title, fill=(34, 28, 24, 245))
    return img.tobytes()


def _mat4_translate(v: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = float(v[0])
    m[1, 3] = float(v[1])
    m[2, 3] = float(v[2])
    return m


def _mat4_rotate_y(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def _mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-8)
    u0 = up / max(float(np.linalg.norm(up)), 1e-8)
    if abs(float(np.dot(f, u0))) > 0.995:
        u0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    s = np.cross(f, u0)
    s = s / max(float(np.linalg.norm(s)), 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _mat4_perspective(vfov_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(vfov_rad * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def compute_short_frame_state(
    plan: ShortPlan,
    parts: list[Any],
    center: np.ndarray,
    size: float,
    width: int,
    height: int,
    frame_1based: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[Any, np.ndarray]], float, float, float]:
    """Compute camera, part transforms, X-ray pulse, drive offset, and title alpha for one Short frame."""
    t = float(frame_1based - 1) / float(plan.fps)
    is_portrait = width < height
    aspect = float(width) / float(height)
    use_snap_bounce = "snap_bounce" in plan.tricks
    use_bullet = "bullet_time" in plan.tricks
    use_wheel_stamp = "wheel_spin_stamp" in plan.tricks

    # 1. Camera orbit + closeup punch + impact shake + drive chase
    dist_base = size * (2.55 if is_portrait else 2.05)
    if t < plan.drop_time:
        # Hook phase: hero push-in
        u = t / max(plan.drop_time, 1e-4)
        azim = math.radians(-42.0 + 18.0 * u)
        elev = math.radians(22.0 - 4.0 * u)
        cam_dist = dist_base * (1.06 - 0.14 * u)
        cam_target = center.copy()
        lens = 52.0
    elif t < plan.bullet_end:
        # Explosion + bullet-time dramatic high orbit
        u = (t - plan.drop_time) / max(plan.bullet_end - plan.drop_time, 1e-4)
        azim = math.radians(-24.0 + 55.0 * u)
        elev = math.radians(18.0 + 18.0 * math.sin(u * math.pi * 0.5))
        cam_dist = dist_base * (0.96 + 0.34 * _smoothstep(0.0, 0.35, u))
        cam_target = center + np.array([0.0, 0.0, size * 0.10 * u], dtype=np.float64)
        lens = 48.0
    elif t < plan.drive_start:
        # Assembly phase: smooth orbit around car
        u = (t - plan.bullet_end) / max(plan.drive_start - plan.bullet_end, 1e-4)
        azim = math.radians(31.0 - 95.0 * u)
        elev = math.radians(26.0 - 8.0 * math.sin(u * math.pi))
        cam_dist = dist_base * (1.16 - 0.16 * u)
        cam_target = center.copy()
        lens = 52.0

        # Blend in beat_closeup punch if active
        for c_t0, c_t1, c_tgt, c_sz in plan.closeup_windows:
            if c_t0 <= t <= c_t1:
                blend = math.sin(((t - c_t0) / max(c_t1 - c_t0, 1e-4)) * math.pi)
                blend = min(1.0, blend * 1.35)
                c_dist = max(c_sz * (2.65 if is_portrait else 2.05), dist_base * 0.54)
                cam_target = cam_target * (1.0 - blend) + c_tgt * blend
                cam_dist = cam_dist * (1.0 - blend) + c_dist * blend
                lens = lens * (1.0 - blend) + 64.0 * blend
                break
    else:
        # Drive-off outro: low 3/4 hero tracking camera watching the car roll across tabletop +X
        u = (t - plan.drive_start) / max(plan.total_duration - plan.drive_start, 1e-4)
        azim = math.radians(-58.0 + 22.0 * u)
        elev = math.radians(16.0)
        cam_dist = dist_base * (0.98 + 0.18 * u)
        cam_target = center + np.array([size * 0.45 * u, 0.0, 0.0], dtype=np.float64)
        lens = 50.0

    cam_dir = np.array(
        [
            math.cos(elev) * math.cos(azim),
            math.cos(elev) * math.sin(azim),
            math.sin(elev),
        ],
        dtype=np.float64,
    )
    eye64 = cam_target + cam_dir * cam_dist

    # Apply crisp camera shake impulse on drop and snap hits
    shake_amp = 0.0
    if abs(t - plan.drop_time) < 0.25 and t >= plan.drop_time:
        shake_amp = max(shake_amp, size * 0.032 * math.exp(-(t - plan.drop_time) * 18.0))
    if use_snap_bounce:
        for st in plan.snap_times:
            if st <= t < st + 0.16:
                shake_amp = max(shake_amp, size * 0.016 * math.exp(-(t - st) * 26.0))
    if shake_amp > 1e-6:
        eye64 = eye64 + np.array(
            [
                shake_amp * math.sin(t * 145.0),
                shake_amp * math.cos(t * 173.0),
                shake_amp * math.sin(t * 197.0 + 1.1),
            ],
            dtype=np.float64,
        )

    view_m = _mat4_look_at(eye64, cam_target, np.array([0.0, 0.0, 1.0]))
    vfov = 2.0 * math.atan((18.0 * float(height) / float(width)) / lens)
    proj_m = _mat4_perspective(vfov, aspect, size * 0.03, size * 60.0)

    # 2. X-ray pulse strength
    xray = 0.0
    for xt0, xt1 in plan.xray_windows:
        if xt0 <= t <= xt1:
            xray = math.sin(((t - xt0) / max(xt1 - xt0, 1e-4)) * math.pi)
            break

    # 3. Drive-off displacement and wheel roll angle
    drive_dx = 0.0
    if t >= plan.drive_start:
        dt_drv = t - plan.drive_start
        drive_dx = size * 0.52 * (dt_drv ** 1.85)

    # 3b. Bottom car name fade-in at final reveal
    title_alpha = _smoothstep(plan.assembly_end - 0.15, plan.assembly_end + 0.25, t) if t >= plan.assembly_end - 0.15 else 0.0

    # 4. Compute per-part transforms
    visible_parts: list[tuple[Any, np.ndarray]] = []
    if t < plan.drop_time:
        for p in parts:
            visible_parts.append((p, np.eye(4, dtype=np.float32)))
        return eye64.astype(np.float32), view_m, proj_m, visible_parts, xray, drive_dx, title_alpha

    dt_drop = t - plan.drop_time
    burst_u = min(1.0, dt_drop / 0.30)
    burst_ease = 1.0 - (1.0 - burst_u) ** 3
    hover_drift = 0.0
    if use_bullet and t >= plan.bullet_start:
        hover_u = min(1.0, (t - plan.bullet_start) / max(plan.bullet_end - plan.bullet_start, 1e-4))
        hover_drift = 0.14 * hover_u

    for pi, p in enumerate(parts):
        if p.is_base:
            if t >= plan.drive_start:
                visible_parts.append((p, _mat4_translate(np.array([drive_dx, 0.0, 0.0]))))
            else:
                visible_parts.append((p, np.eye(4, dtype=np.float32)))
            continue

        g_idx = plan.part_to_group.get(pi)
        if g_idx is None:
            visible_parts.append((p, np.eye(4, dtype=np.float32)))
            continue

        grp = plan.groups[g_idx]
        fvec = grp.fly_vecs[pi]

        if t < grp.fly_start_time:
            mult = burst_ease * (1.0 + hover_drift)
            bob = size * 0.015 * math.sin(t * 4.5 + pi * 0.7) if dt_drop > 0.25 else 0.0
            off = fvec * mult + np.array([0.0, 0.0, bob], dtype=np.float64)
            model_m = _mat4_translate(off)
        elif t < grp.snap_time:
            u = (t - grp.fly_start_time) / max(grp.snap_time - grp.fly_start_time, 1e-4)
            ease = 1.0 - (1.0 - u) ** 2.4
            off = fvec * (1.0 + hover_drift) * (1.0 - ease)
            if use_wheel_stamp and pi in plan.wheel_map:
                w = plan.wheel_map[pi]
                spin_rad = (1.0 - ease) * 4.0 * math.pi
                tp = _mat4_translate(w.center + off)
                tn = _mat4_translate(-w.center)
                model_m = tp @ _mat4_rotate_y(spin_rad) @ tn
            else:
                model_m = _mat4_translate(off)
        else:
            off = np.zeros(3, dtype=np.float64)
            if use_snap_bounce:
                dt_snap = t - grp.snap_time
                if 0.0 <= dt_snap <= 0.12:
                    bounce = -math.sin(dt_snap * math.pi / 0.12) * math.exp(-dt_snap * 18.0) * 0.035
                    off = fvec * bounce

            if t >= plan.drive_start and pi in plan.wheel_map:
                w = plan.wheel_map[pi]
                roll_rad = drive_dx / w.radius
                tp = _mat4_translate(w.center + np.array([drive_dx, 0.0, 0.0]) + off)
                tn = _mat4_translate(-w.center)
                model_m = tp @ _mat4_rotate_y(roll_rad) @ tn
            else:
                model_m = _mat4_translate(np.array([drive_dx, 0.0, 0.0]) + off)

        visible_parts.append((p, model_m))

    return eye64.astype(np.float32), view_m, proj_m, visible_parts, xray, drive_dx, title_alpha
