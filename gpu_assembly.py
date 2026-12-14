"""Real-time GPU assembly video generator using ModernGL (OpenGL 3.3 Core) + FFmpeg NVENC.

Invoked via:
  python gpu_assembly.py params.json
"""
from __future__ import annotations

import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import audio_beats
import short_director

# Request NVIDIA discrete GPU on Windows Optimus laptops before OpenGL context creation.
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")

import moderngl
import numpy as np
from PIL import Image
import trimesh

FPS = 24

AXES: dict[str, np.ndarray] = {
    "+X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-X": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "+Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-Z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
}

# Material presets: (dark_rgb, base_rgb, light_rgb, specular, roughness)
WOODS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float, float]] = {
    "light_wood": ((0.110, 0.075, 0.040), (0.420, 0.310, 0.185), (0.560, 0.440, 0.290), 0.20, 0.55),
    "oak":        ((0.070, 0.028, 0.010), (0.290, 0.140, 0.052), (0.420, 0.235, 0.100), 0.20, 0.50),
    "walnut":     ((0.020, 0.008, 0.0035), (0.085, 0.038, 0.016), (0.140, 0.070, 0.032), 0.15, 0.55),
    "black_oak":  ((0.0005, 0.0004, 0.0003), (0.0022, 0.0017, 0.0013), (0.0120, 0.0090, 0.0060), 0.02, 0.75),
    "birch":      ((0.180, 0.130, 0.085), (0.550, 0.450, 0.330), (0.680, 0.580, 0.450), 0.22, 0.52),
}


def log(msg: str) -> None:
    """Print an ASCII-safe log line and flush immediately for UI streaming."""
    print(msg, flush=True)


def get_resource_path(rel_path: str) -> Path:
    """Resolve resource path across normal execution and PyInstaller bundles."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / rel_path


@dataclass
class PartMesh:
    """Container for a single rigid mesh part and its assembly animation curve."""
    name: str
    vertices: np.ndarray        # (N, 3) float32 in oriented world space (t=0 rest pose)
    normals: np.ndarray         # (N, 3) float32
    colors: np.ndarray          # (N, 3) float32 sRGB-converted linear base color fallback
    uvs: np.ndarray             # (N, 2) float32
    indices: np.ndarray         # (M,) uint32
    bounds_min: np.ndarray      # (3,) float64
    bounds_max: np.ndarray      # (3,) float64
    center: np.ndarray          # (3,) float64
    size: np.ndarray            # (3,) float64
    tint: float                 # per-part wood brightness multiplier (0.80..1.05)
    is_base: bool = False
    start_frame: int = 1
    end_frame: int = 1
    fly_vec: np.ndarray | None = None
    texture_rgba: np.ndarray | None = None
    base_color_rgba: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0)
    roughness: float = 0.5
    metallic: float = 0.0
    vao: moderngl.VertexArray | None = None
    shadow_vao: moderngl.VertexArray | None = None
    tex: moderngl.Texture | None = None


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear RGB."""
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build a standard OpenGL column-major look-at view matrix (4x4 float32)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    up_vec = up / np.linalg.norm(up)
    if abs(float(np.dot(f, up_vec))) > 0.995:
        up_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    s = np.cross(f, up_vec)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def mat4_perspective(vfov_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Build a standard OpenGL perspective projection matrix (4x4 float32)."""
    f = 1.0 / math.tan(vfov_rad * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    """Build an orthographic projection matrix (4x4 float32) for directional shadow mapping."""
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def mat4_translate(v: np.ndarray) -> np.ndarray:
    """Build a 4x4 translation matrix."""
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = float(v[0])
    m[1, 3] = float(v[1])
    m[2, 3] = float(v[2])
    return m


def mat4_rotate_y(angle_rad: float) -> np.ndarray:
    """Build a 4x4 Y-axis rotation matrix."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def mat4_rotate_z(angle_rad: float) -> np.ndarray:
    """Build a 4x4 Z-axis rotation matrix."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 1] = -s
    m[1, 0] = s
    m[1, 1] = c
    return m


def rotation_matrix_from_vectors(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix rotating unit vector vec_a onto unit vector vec_b."""
    a = vec_a / np.linalg.norm(vec_a)
    b = vec_b / np.linalg.norm(vec_b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree rotation around an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis = axis / np.linalg.norm(axis)
        k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        return np.eye(3, dtype=np.float64) + 2.0 * (k @ k)
    s = np.linalg.norm(v)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - c) / (s * s))


def compute_orient_matrix(front_axis: str, ground_face: str) -> np.ndarray:
    """Compute 3x3 rotation matrix aligning ground_face to -Z and front_axis to +X."""
    f = AXES[front_axis].copy()
    g = AXES[ground_face].copy()
    if abs(float(np.dot(f, g))) > 0.95:
        raise ValueError("front_axis and ground_face point along the same axis; cannot orient model.")

    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r1 = rotation_matrix_from_vectors(g, down)
    f1 = r1 @ f
    f1[2] = 0.0
    norm = np.linalg.norm(f1)
    if norm < 1e-6:
        raise ValueError("front_axis is parallel to ground_face; cannot orient model.")
    f1 /= norm
    angle = math.atan2(float(f1[1]), float(f1[0]))
    c, s = math.cos(-angle), math.sin(-angle)
    r2 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return r2 @ r1


def extract_visual_props(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray | None, tuple[float, float, float, float], float, float]:
    """Extract vertex colors, optional base color texture, material factor, roughness, and metallic."""
    n_verts = len(mesh.vertices)
    default_col = np.ones((n_verts, 3), dtype=np.float32)
    tex_rgba: np.ndarray | None = None
    base_factor = (0.8, 0.8, 0.8, 1.0)
    roughness = 0.5
    metallic = 0.0

    visual = getattr(mesh, "visual", None)
    kind = getattr(visual, "kind", None)
    if kind == "texture" and hasattr(visual, "material"):
        mat = visual.material
        if hasattr(mat, "baseColorFactor") and mat.baseColorFactor is not None:
            bcf = np.asarray(mat.baseColorFactor, dtype=np.float32)
            if bcf.max() > 1.0:
                bcf = bcf / 255.0
            base_factor = (float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3]) if len(bcf) > 3 else 1.0)
        if hasattr(mat, "roughnessFactor") and mat.roughnessFactor is not None:
            roughness = float(mat.roughnessFactor)
        if hasattr(mat, "metallicFactor") and mat.metallicFactor is not None:
            metallic = float(mat.metallicFactor)
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if img is not None:
            rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
            tex_rgba = np.ascontiguousarray(rgba)
    elif kind in ("vertex", "face"):
        try:
            vc = np.asarray(visual.vertex_colors, dtype=np.float32)
            if len(vc) == n_verts and vc.shape[1] >= 3:
                rgb = vc[:, :3] / 255.0
                default_col = srgb_to_linear(rgb).astype(np.float32)
                base_factor = (1.0, 1.0, 1.0, 1.0)
        except Exception:
            pass

    return default_col, tex_rgba, base_factor, roughness, metallic


def load_and_orient_parts(
    model_path: Path,
    front_axis: str,
    ground_face: str,
) -> tuple[list[PartMesh], np.ndarray, np.ndarray]:
    """Load a 3D model, split into parts, and orient to (+X front, -Z ground, z_min=0)."""
    ext = model_path.suffix.lower()
    if ext == ".fbx":
        raise ValueError("GPU engine does not support .fbx natively; please convert to .glb/.obj or switch to Blender EEVEE.")

    loaded = trimesh.load(str(model_path), force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        scene = trimesh.Scene({"part_0": loaded})
    elif isinstance(loaded, trimesh.Scene):
        scene = loaded
    else:
        raise ValueError(f"Unsupported model data loaded from: {model_path.name}")

    # Collect world-space meshes from scene graph nodes
    raw_meshes: list[tuple[str, trimesh.Trimesh]] = []
    nodes = getattr(scene.graph, "nodes_geometry", None)
    if nodes:
        for node_name in nodes:
            transform, geom_name = scene.graph.get(node_name)
            geom = scene.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            m = geom.copy()
            m.apply_transform(transform)
            raw_meshes.append((str(node_name), m))
    else:
        for geom_name, geom in scene.geometry.items():
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                raw_meshes.append((str(geom_name), geom.copy()))

    if not raw_meshes:
        raise ValueError("No valid triangle meshes found in the model.")

    # Split single merged mesh into loose parts if needed
    if len(raw_meshes) == 1:
        name, single = raw_meshes[0]
        split_parts = single.split(only_watertight=False)
        if len(split_parts) > 1:
            raw_meshes = [(f"{name}_{idx}", p) for idx, p in enumerate(split_parts)]
            log(f"[parts] Split single mesh into {len(raw_meshes)} loose parts")

    if len(raw_meshes) < 2:
        raise ValueError("Model contains only 1 part; assembly animation requires multiple parts.")

    # Blender's glTF importer converts glTF (+Y up) to Blender (+Z up) via +90 deg around X.
    if ext in (".glb", ".gltf"):
        gltf_to_zup = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        for _, m in raw_meshes:
            m.apply_transform(gltf_to_zup)

    rot3 = compute_orient_matrix(front_axis, ground_face)
    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, :3] = rot3

    # Rotate all parts and compute global bounding box
    mn = np.array([float("inf")] * 3, dtype=np.float64)
    mx = np.array([float("-inf")] * 3, dtype=np.float64)
    for _, m in raw_meshes:
        m.apply_transform(rot4)
        b = m.bounds
        mn = np.minimum(mn, b[0])
        mx = np.maximum(mx, b[1])

    offset = np.array([-(mn[0] + mx[0]) * 0.5, -(mn[1] + mx[1]) * 0.5, -mn[2]], dtype=np.float64)
    trans4 = np.eye(4, dtype=np.float64)
    trans4[:3, 3] = offset

    parts: list[PartMesh] = []
    g_mn = np.array([float("inf")] * 3, dtype=np.float64)
    g_mx = np.array([float("-inf")] * 3, dtype=np.float64)

    for idx, (name, m) in enumerate(raw_meshes):
        m.apply_transform(trans4)
        # Ensure flat/smooth normals exist and index buffer is clean uint32
        verts = np.asarray(m.vertices, dtype=np.float32)
        faces = np.asarray(m.faces, dtype=np.uint32)
        if verts.size == 0 or faces.size == 0:
            continue

        # Compute normals cleanly via trimesh
        norms = np.asarray(m.vertex_normals, dtype=np.float32)
        if norms.shape != verts.shape:
            m.fix_normals()
            norms = np.asarray(m.vertex_normals, dtype=np.float32)

        n_verts = len(verts)
        visual = getattr(m, "visual", None)
        if visual is not None and hasattr(visual, "uv") and visual.uv is not None and len(visual.uv) == n_verts:
            uvs = np.asarray(visual.uv, dtype=np.float32)
        else:
            uvs = np.zeros((n_verts, 2), dtype=np.float32)

        v_cols, tex_rgba, b_factor, rough, metal = extract_visual_props(m)

        b = m.bounds
        b_min = np.asarray(b[0], dtype=np.float64)
        b_max = np.asarray(b[1], dtype=np.float64)
        g_mn = np.minimum(g_mn, b_min)
        g_mx = np.maximum(g_mx, b_max)

        # Deterministic per-part tint in [0.80, 1.05] matching Blender ObjectInfo Random feel
        h_val = ((idx * 2654435761) & 0xFFFF) / 65535.0
        tint = 0.80 + 0.25 * h_val

        parts.append(
            PartMesh(
                name=name,
                vertices=np.ascontiguousarray(verts),
                normals=np.ascontiguousarray(norms),
                colors=np.ascontiguousarray(v_cols),
                uvs=np.ascontiguousarray(uvs),
                indices=np.ascontiguousarray(faces.ravel()),
                bounds_min=b_min,
                bounds_max=b_max,
                center=(b_min + b_max) * 0.5,
                size=(b_max - b_min),
                tint=tint,
                texture_rgba=tex_rgba,
                base_color_rgba=b_factor,
                roughness=rough,
                metallic=metal,
            )
        )

    log(
        f"[orient] front={front_axis} ground={ground_face} -> "
        f"size {g_mx[0]-g_mn[0]:.4f} x {g_mx[1]-g_mn[1]:.4f} x {g_mx[2]-g_mn[2]:.4f} m, z_min={g_mn[2]:.4f}"
    )
    return parts, g_mn, g_mx


def _build_collision_proxies(
    parts: list[PartMesh],
    shrink: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute shrunk triangle and unique-edge AABB proxies for fast mesh overlap tests."""
    proxies = []
    for p in parts:
        sv = p.vertices - p.normals * shrink
        tris_idx = p.indices.reshape(-1, 3)
        tris = sv[tris_idx]
        edges_idx = np.unique(
            np.sort(np.vstack([tris_idx[:, [0, 1]], tris_idx[:, [1, 2]], tris_idx[:, [2, 0]]]), axis=1),
            axis=0,
        )
        edges = sv[edges_idx]
        proxies.append(
            (
                p.bounds_min + shrink,
                p.bounds_max - shrink,
                tris,
                tris.min(axis=1),
                tris.max(axis=1),
                edges,
                edges.min(axis=1),
                edges.max(axis=1),
            )
        )
    return proxies


def _segs_hit_tris(
    edges: np.ndarray,
    e_mn: np.ndarray,
    e_mx: np.ndarray,
    off_e: np.ndarray,
    tris: np.ndarray,
    t_mn: np.ndarray,
    t_mx: np.ndarray,
    off_t: np.ndarray,
    box_e_mn: np.ndarray,
    box_e_mx: np.ndarray,
    box_t_mn: np.ndarray,
    box_t_mx: np.ndarray,
) -> bool:
    """Test whether any edge segment intersects any triangle using vectorized Moller-Trumbore."""
    em_keep = np.all(e_mx + off_e > box_t_mn, axis=1) & np.all(e_mn + off_e < box_t_mx, axis=1)
    tm_keep = np.all(t_mx + off_t > box_e_mn, axis=1) & np.all(t_mn + off_t < box_e_mx, axis=1)
    if not np.any(em_keep) or not np.any(tm_keep):
        return False
    es = edges[em_keep] + off_e
    em0, em1 = e_mn[em_keep] + off_e, e_mx[em_keep] + off_e
    ts = tris[tm_keep] + off_t
    tm0, tm1 = t_mn[tm_keep] + off_t, t_mx[tm_keep] + off_t
    ei, ti = np.nonzero(np.all(em1[:, None, :] > tm0[None, :, :], axis=2) & np.all(em0[:, None, :] < tm1[None, :, :], axis=2))
    if ei.size == 0:
        return False
    p0 = es[ei, 0]
    d = es[ei, 1] - p0
    v0 = ts[ti, 0]
    e1 = ts[ti, 1] - v0
    e2 = ts[ti, 2] - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-9
    if not np.any(ok):
        return False
    f = 1.0 / a[ok]
    s = p0[ok] - v0[ok]
    u = f * np.einsum("ij,ij->i", s, h[ok])
    ok2 = (u >= 0.0) & (u <= 1.0)
    if not np.any(ok2):
        return False
    q = np.cross(s[ok2], e1[ok][ok2])
    v = f[ok2] * np.einsum("ij,ij->i", d[ok][ok2], q)
    ok3 = (v >= 0.0) & (u[ok2] + v <= 1.0)
    if not np.any(ok3):
        return False
    t = f[ok2][ok3] * np.einsum("ij,ij->i", e2[ok][ok2][ok3], q[ok3])
    return bool(np.any((t > 1e-6) & (t < 1.0 - 1e-6)))


def _meshes_overlap(proxies: list[Any], i: int, off_i: np.ndarray, j: int, off_j: np.ndarray) -> bool:
    """Return True if translated part meshes i and j intersect."""
    b0_i, b1_i, tri_i, tmn_i, tmx_i, edg_i, emn_i, emx_i = proxies[i]
    b0_j, b1_j, tri_j, tmn_j, tmx_j, edg_j, emn_j, emx_j = proxies[j]
    bi0, bi1 = b0_i + off_i, b1_i + off_i
    bj0, bj1 = b0_j + off_j, b1_j + off_j
    if not (np.all(bi0 < bj1) and np.all(bj0 < bi1)):
        return False
    return _segs_hit_tris(edg_i, emn_i, emx_i, off_i, tri_j, tmn_j, tmx_j, off_j, bi0, bi1, bj0, bj1) or _segs_hit_tris(
        edg_j, emn_j, emx_j, off_j, tri_i, tmn_i, tmx_i, off_i, bj0, bj1, bi0, bi1
    )


def build_assembly_schedule(
    parts: list[PartMesh],
    center: np.ndarray,
    max_dim: float,
    fly_mult: float,
    stagger: int,
    frames_per_part: int,
) -> int:
    """Compute a collision-free disassembly peel order and space-time assembly schedule."""
    t_plan = time.time()
    n = len(parts)
    heights = [float(p.center[2]) for p in parts]
    low, high = min(heights), max(heights)
    cut = low + (high - low) / 3.0
    base_cands = [i for i, p in enumerate(parts) if p.center[2] <= cut] or list(range(n))
    base_idx = max(base_cands, key=lambda i: float(parts[i].size[0] * parts[i].size[1]))

    base = parts[base_idx]
    base.is_base = True
    base.start_frame = 1
    base.end_frame = 1
    base.fly_vec = np.zeros(3, dtype=np.float64)

    shrink = max_dim * 0.0025
    joint_clear = max_dim * 0.055
    fly = max_dim * fly_mult
    zero = np.zeros(3, dtype=np.float64)
    proxies = _build_collision_proxies(parts, shrink)

    # Identify resting joint neighbors so press-fit tabs can slide out of their own slots
    rest_neighbors: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if _meshes_overlap(proxies, i, zero, j, zero):
                rest_neighbors[i].add(j)
                rest_neighbors[j].add(i)

    cand_dirs: list[tuple[int, np.ndarray]] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                v = np.array([dx, dy, dz], dtype=np.float64)
                v /= np.linalg.norm(v)
                if v[2] < -0.6:
                    continue
                cand_dirs.append((abs(dx) + abs(dy) + abs(dz), v))

    part_dirs: dict[int, list[np.ndarray]] = {}
    for idx in range(n):
        if idx == base_idx:
            continue
        hint = parts[idx].center - center
        norm = float(np.linalg.norm(hint))
        hint = hint / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
        ordered = sorted(
            cand_dirs,
            key=lambda item: float(np.dot(item[1], hint)) * 1.5
            + (0.35 if item[1][2] > 0.2 else (-0.4 if item[1][2] < -0.2 else 0.0))
            - 0.08 * item[0],
            reverse=True,
        )[:12]
        part_dirs[idx] = [d for _, d in ordered]

    step_fracs = [0.02, 0.045, 0.085, 0.15, 0.28, 0.50, 0.80]
    blocker_cache: dict[tuple[int, int], set[int]] = {}

    def get_blockers(idx: int, d_idx: int) -> set[int]:
        key = (idx, d_idx)
        if key in blocker_cache:
            return blocker_cache[key]
        end_off = part_dirs[idx][d_idx] * fly
        b0_i, b1_i = proxies[idx][0], proxies[idx][1]
        blk: set[int] = set()
        for frac in step_fracs:
            off = end_off * frac
            dist = float(np.linalg.norm(off))
            bi0, bi1 = b0_i + off, b1_i + off
            for o in range(n):
                if o == idx or o in blk:
                    continue
                if o in rest_neighbors[idx] and dist <= joint_clear:
                    continue
                if np.all(bi0 < proxies[o][1]) and np.all(proxies[o][0] < bi1):
                    if _meshes_overlap(proxies, idx, off, o, zero):
                        blk.add(o)
        blocker_cache[key] = blk
        return blk

    # Phase 1: Sequential peel-the-onion disassembly (base always remains as static obstacle)
    remaining = {i for i in range(n) if i != base_idx}
    order_cands = sorted(
        remaining,
        key=lambda i: float(np.linalg.norm(parts[i].center - center)) + float(parts[i].center[2]),
        reverse=True,
    )
    disassembly: list[tuple[int, np.ndarray]] = []
    fallbacks = 0
    while remaining:
        found = False
        active_obs = remaining | {base_idx}
        for idx in order_cands:
            if idx not in remaining:
                continue
            for d_idx, dvec in enumerate(part_dirs[idx]):
                if not (get_blockers(idx, d_idx) & active_obs):
                    disassembly.append((idx, dvec * fly))
                    remaining.remove(idx)
                    found = True
                    break
            if found:
                break
        if not found:
            fallbacks += 1
            _, idx, d_idx = min(
                (
                    (len(get_blockers(idx, d_idx) & active_obs), idx, d_idx)
                    for idx in remaining
                    for d_idx in range(len(part_dirs[idx]))
                ),
                key=lambda x: x[0],
            )
            disassembly.append((idx, part_dirs[idx][d_idx] * fly))
            remaining.remove(idx)

    # Phase 2: Space-time stagger adjustment preventing mid-flight collisions between moving parts
    scheduled: list[tuple[int, int, int, np.ndarray]] = []
    cur_f = 11
    for idx, fly_vec in reversed(disassembly):
        start_f = cur_f
        while True:
            end_f = start_f + frames_per_part
            conflict_until: int | None = None
            for o_idx, o_s, o_e, o_vec in scheduled:
                if o_e <= start_f or o_s >= end_f:
                    continue
                for f in range(max(start_f, o_s), min(end_f, o_e)):
                    off = fly_vec * (1.0 - ease_out_cubic((f - start_f) / max(1, frames_per_part)))
                    o_off = o_vec * (1.0 - ease_out_cubic((f - o_s) / max(1, frames_per_part)))
                    dist = float(np.linalg.norm(off - o_off))
                    if o_idx in rest_neighbors[idx] and dist <= joint_clear:
                        continue
                    if _meshes_overlap(proxies, idx, off, o_idx, o_off):
                        conflict_until = max(conflict_until or 0, o_e)
                        break
            if conflict_until is None:
                break
            start_f = conflict_until

        end_f = start_f + frames_per_part
        parts[idx].start_frame = start_f
        parts[idx].end_frame = end_f
        parts[idx].fly_vec = fly_vec
        scheduled.append((idx, start_f, end_f, fly_vec))
        cur_f = start_f + stagger

    assembly_end = max((p.end_frame for p in parts), default=1) + 15
    log(
        f"[animate] collision-free plan in {time.time() - t_plan:.2f}s | "
        f"fallbacks={fallbacks} | assembly={assembly_end} frames (base={base.name}, parts={n})"
    )
    return assembly_end


def ease_out_cubic(t: float) -> float:
    """Smooth deceleration curve approximating Blender BEZIER EASE_OUT."""
    inv = 1.0 - t
    return 1.0 - inv * inv * inv


ANGLE_VIEWS: dict[str, tuple[np.ndarray, float, float]] = {
    "front": (np.array([1.0, 0.0, 0.32]), 2.25, 50.0),
    "back":  (np.array([-1.0, 0.0, 0.32]), 2.25, 50.0),
    "side":  (np.array([0.0, -1.0, 0.28]), 2.25, 50.0),
    "top":   (np.array([0.12, -0.32, 1.0]), 2.25, 50.0),
}


def fit_camera_distance(
    center: np.ndarray,
    d_norm: np.ndarray,
    base_dist: float,
    lens: float,
    width: int,
    height: int,
    mn: np.ndarray,
    mx: np.ndarray,
    max_ndc: float = 0.82,
    angles: np.ndarray | None = None,
) -> float:
    """Ensure the model never clips any of the 4 frame edges across swept rotation angles."""
    corners = np.array(
        [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])],
        dtype=np.float64,
    )
    if angles is None:
        angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    rel = corners - np.array([center[0], center[1], 0.0], dtype=np.float64)

    aspect = float(width) / float(height)
    vfov = 2.0 * math.atan((18.0 * float(height) / float(width)) / lens)
    max_extent = float(np.linalg.norm(mx - mn))
    proj = mat4_perspective(vfov, aspect, max_extent * 0.05, max_extent * 50.0)

    dist = base_dist
    for _ in range(4):
        eye = center + d_norm * dist
        view = mat4_look_at(eye, center, np.array([0.0, 0.0, 1.0]))
        vp = proj @ view

        worst = 0.0
        for c, s in zip(cos_a, sin_a):
            rx = rel[:, 0] * c - rel[:, 1] * s + center[0]
            ry = rel[:, 0] * s + rel[:, 1] * c + center[1]
            rz = corners[:, 2]
            pts = np.stack([rx, ry, rz, np.ones_like(rx)], axis=1).astype(np.float32)
            clip = (vp @ pts.T).T
            ndc = clip[:, :2] / np.maximum(clip[:, 3:4], 1e-5)
            worst = max(worst, float(np.max(np.abs(ndc))))
        if worst <= max_ndc:
            break
        dist *= (worst / max_ndc) * 1.02
    return dist


# ---------------------------------------------------------------- GLSL Shaders
SHADOW_VERT = """
#version 330 core
layout (location = 0) in vec3 in_pos;
uniform mat4 u_light_mvp;
void main() {
    gl_Position = u_light_mvp * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAG = """
#version 330 core
void main() {}
"""

MAIN_VERT = """
#version 330 core
layout (location = 0) in vec3 in_pos;
layout (location = 1) in vec3 in_norm;
layout (location = 2) in vec3 in_col;
layout (location = 3) in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_mvp;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec3 v_local_pos;
out vec3 v_col;
out vec2 v_uv;
out vec4 v_shadow_coord;

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_norm = normalize(mat3(u_model) * in_norm);
    v_local_pos = in_pos;
    v_col = in_col;
    v_uv = in_uv;
    v_shadow_coord = u_light_mvp * wp;
    gl_Position = u_proj * u_view * wp;
}
"""

MAIN_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec3 v_local_pos;
in vec3 v_col;
in vec2 v_uv;
in vec4 v_shadow_coord;

out vec4 frag_color;

uniform vec3 u_cam_pos;
uniform int u_mode; // 0 = procedural wood, 1 = original material, 2 = floor
uniform int u_theme; // 0 = dark studio, 1 = warm light studio
uniform float u_xray; // 0..1 blueprint wireframe highlight
uniform float u_scene_scale;
uniform vec3 u_scene_center;
uniform vec3 u_wood_dark;
uniform vec3 u_wood_base;
uniform vec3 u_wood_light;
uniform float u_specular;
uniform float u_roughness;
uniform float u_tint;

uniform vec4 u_base_factor;
uniform float u_metallic;
uniform int u_has_tex;
uniform sampler2D u_tex;
uniform sampler2D u_shadow_map;

uniform vec3 u_light_pos[5];
uniform vec3 u_light_dir[5];
uniform vec3 u_light_col[5];
uniform float u_light_energy[5];

// ---- 3D Gradient Noise & FBM for crisp procedural wood ----
vec3 hash33(vec3 p) {
    p = vec3(
        dot(p, vec3(127.1, 311.7, 74.7)),
        dot(p, vec3(269.5, 183.3, 246.1)),
        dot(p, vec3(113.5, 271.9, 124.6))
    );
    return -1.0 + 2.0 * fract(sin(p) * 43758.5453123);
}

float perlin3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float n000 = dot(hash33(i + vec3(0,0,0)), f - vec3(0,0,0));
    float n100 = dot(hash33(i + vec3(1,0,0)), f - vec3(1,0,0));
    float n010 = dot(hash33(i + vec3(0,1,0)), f - vec3(0,1,0));
    float n110 = dot(hash33(i + vec3(1,1,0)), f - vec3(1,1,0));
    float n001 = dot(hash33(i + vec3(0,0,1)), f - vec3(0,0,1));
    float n101 = dot(hash33(i + vec3(1,0,1)), f - vec3(1,0,1));
    float n011 = dot(hash33(i + vec3(0,1,1)), f - vec3(0,1,1));
    float n111 = dot(hash33(i + vec3(1,1,1)), f - vec3(1,1,1));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    // Map gradient noise from roughly [-0.7, 0.7] into [0, 1]
    return clamp(mix(nxy0, nxy1, u.z) * 0.72 + 0.5, 0.0, 1.0);
}

float fbm(vec3 p, int octaves, float rough) {
    float val = 0.0;
    float amp = 0.5;
    float freq = 1.0;
    float norm_acc = 0.0;
    for (int i = 0; i < 6; i++) {
        if (i >= octaves) break;
        val += amp * perlin3(p * freq);
        norm_acc += amp;
        freq *= 2.02;
        amp *= rough;
    }
    return val / max(norm_acc, 1e-4);
}

vec3 sample_wood_ramp(float t) {
    if (t <= 0.34) return u_wood_dark;
    if (t <= 0.46) return mix(u_wood_dark, u_wood_base, (t - 0.34) / 0.12);
    if (t <= 0.62) return mix(u_wood_base, u_wood_light, (t - 0.46) / 0.16);
    if (t <= 0.74) return mix(u_wood_light, u_wood_base, (t - 0.62) / 0.12);
    if (t <= 0.88) return mix(u_wood_base, u_wood_dark, (t - 0.74) / 0.14);
    return u_wood_dark;
}

float compute_shadow(vec4 sc, vec3 N, vec3 L) {
    vec3 proj = sc.xyz / sc.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }
    float bias = max(0.0018 * (1.0 - max(dot(N, L), 0.0)), 0.0005);
    vec2 texel = 1.0 / textureSize(u_shadow_map, 0);
    float shadow = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float d = texture(u_shadow_map, proj.xy + vec2(x, y) * texel).r;
            shadow += (proj.z - bias > d) ? 0.0 : 1.0;
        }
    }
    return shadow / 9.0;
}

// ---- GGX PBR ----
float distribution_ggx(vec3 N, vec3 H, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float ndoth = max(dot(N, H), 0.0);
    float denom = (ndoth * ndoth * (a2 - 1.0) + 1.0);
    return a2 / max(3.14159265 * denom * denom, 1e-6);
}

float geometry_schlick(float ndotv, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float rough) {
    return geometry_schlick(max(dot(N, V), 0.0), rough) *
           geometry_schlick(max(dot(N, L), 0.0), rough);
}

void main() {
    vec3 N = normalize(v_world_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_cam_pos - v_world_pos);

    vec3 albedo = vec3(0.5);
    float rough = u_roughness;
    float metal = u_metallic;
    float spec_level = u_specular;
    float coat = 0.04;

    if (u_mode == 0) {
        vec3 stretch = v_local_pos * vec3(0.16, 0.85, 2.0);
        float w_fac = fbm(stretch * 14.0, 5, 0.5);
        vec3 warped = stretch + vec3((w_fac - 0.5) * 0.016);
        float g_raw = fbm(warped * 70.0, 6, 0.55);
        // Gentle ring contrast matching Blender's soft oak grain
        float g_fac = clamp((g_raw - 0.5) * 1.25 + 0.53, 0.0, 1.0);
        float f_raw = fbm(stretch * 140.0, 4, 0.5);
        float f_fac = clamp((f_raw - 0.5) * 1.4 + 0.5, 0.0, 1.0);

        vec3 ring_col = sample_wood_ramp(g_fac);
        vec3 fiber_col = mix(vec3(0.84), vec3(1.0), clamp((f_fac - 0.30) / 0.40, 0.0, 1.0));
        albedo = ring_col * u_tint * mix(vec3(1.0), fiber_col, 0.45);

        // Subtle screen-space bump from wood grain height
        vec3 dpdx = dFdx(v_world_pos);
        vec3 dpdy = dFdy(v_world_pos);
        float dhdx = dFdx(g_fac);
        float dhdy = dFdy(g_fac);
        vec3 surf_grad = (dhdx * cross(N, dpdy) + dhdy * cross(dpdx, N));
        N = normalize(N - surf_grad * 0.03);
    } else if (u_mode == 1) {
        vec4 texel = (u_has_tex == 1) ? texture(u_tex, v_uv) : vec4(1.0);
        albedo = texel.rgb * u_base_factor.rgb * v_col;
        spec_level = 0.5;
        coat = 0.0;
    } else if (u_mode == 3) {
        // Matte black rubber tire with subtle vulcanized grain
        float rub = fbm(v_local_pos * 190.0, 3, 0.5);
        albedo = vec3(0.015, 0.016, 0.018) * (0.85 + 0.30 * rub);
        rough = 0.74;
        spec_level = 0.14;
        metal = 0.0;
        coat = 0.02;
    } else {
        if (u_theme == 1) {
            // Warm cream cyclorama studio tabletop with subtle grid ticks for motion cues
            vec2 rel_xy = (v_world_pos.xy - u_scene_center.xy) / max(u_scene_scale * 0.32, 1e-4);
            vec2 grid_d = abs(fract(rel_xy - 0.5) - 0.5) / max(fwidth(rel_xy), vec2(1e-4));
            float line_mask = 1.0 - min(min(grid_d.x, grid_d.y), 1.0);
            float dist_fade = 1.0 - smoothstep(u_scene_scale * 1.6, u_scene_scale * 5.0, length(v_world_pos.xy - u_scene_center.xy));
            vec3 base_table = vec3(0.68, 0.65, 0.60);
            albedo = mix(base_table, vec3(0.50, 0.47, 0.42), line_mask * 0.42 * dist_fade);
            rough = 0.85;
            spec_level = 0.02;
            coat = 0.0;
        } else if (u_mode == 3) {
        // Matte black rubber tire with subtle vulcanized grain
        float rub = fbm(v_local_pos * 190.0, 3, 0.5);
        albedo = vec3(0.015, 0.016, 0.018) * (0.85 + 0.30 * rub);
        rough = 0.74;
        spec_level = 0.14;
        metal = 0.0;
        coat = 0.02;
    } else {
            // FloorBlack
            albedo = vec3(0.0025, 0.0025, 0.003);
            rough = 0.55;
            spec_level = 0.0;
            coat = 0.0;
        }
    }

    vec3 F0 = mix(vec3(0.08 * spec_level), albedo, metal);
    vec3 Lo = vec3(0.0);

    for (int i = 0; i < 5; i++) {
        vec3 to_l = u_light_pos[i] - v_world_pos;
        float dist = length(to_l);
        vec3 L = to_l / max(dist, 1e-4);
        vec3 H = normalize(V + L);

        // Directional cone of area light + Blender Watt irradiance (E / (4 * pi * d^2))
        float facing = clamp(dot(-L, normalize(u_light_dir[i])), 0.15, 1.0);
        float atten = u_light_energy[i] * facing / (12.5663706 * max(dist * dist, 0.002));
        vec3 radiance = u_light_col[i] * atten * 0.35;

        float ndotl = max(dot(N, L), 0.0);
        float D = distribution_ggx(N, H, rough);
        float G = geometry_smith(N, V, L, rough);
        float spec_active = clamp(max(spec_level, metal) * 100.0, 0.0, 1.0);
        vec3 F = spec_active * (F0 + (1.0 - F0) * pow(clamp(1.0 - max(dot(H, V), 0.0), 0.0, 1.0), 5.0));

        vec3 spec = (D * G * F) / max(4.0 * max(dot(N, V), 0.0) * ndotl, 1e-4);
        vec3 kD = (1.0 - F) * (1.0 - metal);

        // Subtle clearcoat highlight
        float Dc = distribution_ggx(N, H, 0.35);
        float Fc = 0.04 * pow(clamp(1.0 - max(dot(H, V), 0.0), 0.0, 1.0), 5.0);
        vec3 coat_spec = vec3(coat * Dc * Fc * 0.25);

        float sh = (i == 0) ? compute_shadow(v_shadow_coord, N, L) : 1.0;
        // Soften shadow slightly to approximate large Area Key light
        sh = mix((u_theme == 1 && u_mode == 2) ? 0.42 : 0.22, 1.0, sh);
        Lo += (kD * albedo / 3.14159265 + spec + coat_spec) * radiance * ndotl * sh;
    }

    // Minimal bounce ambient so undersides retain readable wood detail
    vec3 out_col = vec3(0.0);
    if (u_mode == 2 && u_theme == 1) {
        // Seamless studio cyclorama floor: shadow-modulated without 1/d^2 horizon darkening
        float sh0 = compute_shadow(v_shadow_coord, N, normalize(u_light_pos[0] - v_world_pos));
        float sh_floor = mix(0.60, 1.0, sh0);
        vec3 base_bg = vec3(0.68, 0.65, 0.60);
        float h_dist = length(v_world_pos.xy - u_scene_center.xy);
        float fog = smoothstep(u_scene_scale * 2.2, u_scene_scale * 6.5, h_dist);
        out_col = mix(albedo * sh_floor, base_bg, fog);
    } else if (u_mode == 3) {
        // Matte black rubber tire with subtle vulcanized grain
        float rub = fbm(v_local_pos * 190.0, 3, 0.5);
        albedo = vec3(0.015, 0.016, 0.018) * (0.85 + 0.30 * rub);
        rough = 0.74;
        spec_level = 0.14;
        metal = 0.0;
        coat = 0.02;
    } else {
        vec3 ambient = (u_mode != 2)
            ? ((u_theme == 1) ? albedo * vec3(0.24, 0.23, 0.21) : albedo * vec3(0.025, 0.028, 0.032))
            : vec3(0.0);
        out_col = ambient + Lo;
    }
    if (u_mode != 2 && u_xray > 0.01) {
        float fresnel = pow(1.0 - max(abs(dot(N, V)), 0.0), 1.65);
        vec3 bp_core = vec3(0.16, 0.28, 0.40);
        vec3 bp_edge = vec3(0.04, 0.52, 0.85);
        vec3 bp_col = mix(bp_core, bp_edge, fresnel);
        out_col = mix(out_col, bp_col, u_xray * (0.55 + 0.45 * fresnel));
    }
    frag_color = vec4(out_col, 1.0);
}
"""

POST_VERT = """
#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
    // Flip Y during post-process so OpenGL readPixels outputs top-down video frames directly.
    v_uv = vec2(pos[gl_VertexID].x * 0.5 + 0.5, 0.5 - pos[gl_VertexID].y * 0.5);
}
"""

POST_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_hdr;
uniform int u_has_hud;
uniform sampler2D u_hud;
uniform int u_has_title;
uniform sampler2D u_title;
uniform float u_title_alpha;

// Filmic ACES + Medium-High Contrast tone mapping keeping deep studio blacks
vec3 agx_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    vec3 mapped = clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
    // Subtle medium-high contrast punch
    mapped = mix(mapped, mapped * mapped * (3.0 - 2.0 * mapped), 0.25);
    return pow(mapped, vec3(1.0 / 2.2));
}

void main() {
    vec3 hdr = texture(u_hdr, v_uv).rgb;
    vec3 ldr = agx_tonemap(hdr);
    if (u_has_hud == 1) {
        vec4 hud = texture(u_hud, vec2(v_uv.x, 1.0 - v_uv.y));
        ldr = mix(ldr, hud.rgb, hud.a);
    }
    if (u_has_title == 1 && u_title_alpha > 0.005) {
        vec4 ttl = texture(u_title, vec2(v_uv.x, 1.0 - v_uv.y));
        ldr = mix(ldr, ttl.rgb, ttl.a * u_title_alpha);
    }
    frag_color = vec4(ldr, 1.0);
}
"""


def find_ffmpeg() -> str:
    """Locate ffmpeg executable from PATH or bundled imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(f"FFmpeg executable not found: {exc}") from exc


def probe_nvenc(ffmpeg_exe: str) -> bool:
    """Check whether h264_nvenc is supported and usable on this GPU."""
    try:
        res = subprocess.run(
            [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return res.returncode == 0
    except Exception:
        return False


def start_ffmpeg_writer(
    ffmpeg_exe: str,
    width: int,
    height: int,
    fps: int,
    out_path: Path,
    use_nvenc: bool,
    audio_wav: Path | None = None,
) -> subprocess.Popen[bytes]:
    """Start FFmpeg subprocess accepting raw RGB24 frames over stdin and optional WAV audio."""
    if use_nvenc:
        vcodec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p"]
    else:
        vcodec = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]

    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
    ]
    if audio_wav is not None and audio_wav.is_file():
        cmd.extend(["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"])

    cmd.extend([
        *vcodec,
        "-movflags", "+faststart",
        str(out_path),
    ])
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


STILL_VIEWS: list[tuple[str, np.ndarray, float]] = [
    ("front", np.array([1.0, 0.0, 0.22]), 50.0),
    ("back",  np.array([-1.0, 0.0, 0.22]), 50.0),
    ("side",  np.array([0.0, -1.0, 0.18]), 50.0),
    ("top",   np.array([0.0, -0.05, 1.0]), 50.0),
    ("3d",    np.array([0.90, -1.00, 0.48]), 55.0),
]


def select_closeup_clusters(
    parts: list[PartMesh],
    mn: np.ndarray,
    mx: np.ndarray,
    n_closeups: int,
    assembly_end: int,
) -> list[dict[str, Any]]:
    """Select N spatially distributed hero sub-assembly clusters for snap-in close-up clips."""
    if n_closeups <= 0:
        return []
    non_base = [p for p in parts if not p.is_base]
    if not non_base:
        return []

    center = (mn + mx) * 0.5
    size = float(max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]))
    axis = 0 if (mx[0] - mn[0]) >= (mx[1] - mn[1]) else 1
    non_base_sorted = sorted(non_base, key=lambda p: float(p.center[axis]), reverse=True)

    # Split into N spatial bins along longest axis, picking the largest/richest anchor per bin
    bins = np.array_split(np.arange(len(non_base_sorted)), min(n_closeups, len(non_base_sorted)))
    clusters: list[dict[str, Any]] = []
    used_names: set[str] = set()

    for b_idx in bins:
        candidates = [non_base_sorted[int(i)] for i in b_idx]
        anchor = max(
            candidates,
            key=lambda p: float(p.size[0] * p.size[1] + p.size[1] * p.size[2] + p.size[0] * p.size[2]),
        )
        # Group up to 3 nearby parts that land close in time to the anchor
        neighbors = sorted(
            [
                p for p in non_base
                if p is not anchor and abs(p.end_frame - anchor.end_frame) <= 30
            ],
            key=lambda p: float(np.linalg.norm(p.center - anchor.center)),
        )[:3]
        group = [anchor] + neighbors
        used_names.add(anchor.name)

        c_mn = np.min([p.bounds_min for p in group], axis=0)
        c_mx = np.max([p.bounds_max for p in group], axis=0)
        c_center = (c_mn + c_mx) * 0.5
        c_size = float(max(np.max(c_mx - c_mn), size * 0.28))

        min_s = min(p.start_frame for p in group)
        max_e = max(p.end_frame for p in group)
        f_start = max(1, min_s - 6)
        f_end = min(f_start + 107, max(f_start + 71, max_e + 18))

        out_xy = c_center[:2] - center[:2]
        if float(np.linalg.norm(out_xy)) < size * 0.08:
            out_xy = np.array([0.75, -1.0], dtype=np.float64)
        else:
            out_xy = out_xy / np.linalg.norm(out_xy)
            # Bias slightly toward front-right camera side for crisp key/rim lighting
            if out_xy[1] > 0.35:
                out_xy = out_xy * 0.75 + np.array([0.35, -0.55])
                out_xy /= np.linalg.norm(out_xy)
        base_dir = np.array([out_xy[0], out_xy[1], 0.44], dtype=np.float64)
        base_dir /= np.linalg.norm(base_dir)

        clusters.append(
            {
                "target": c_center,
                "c_size": c_size,
                "f_start": int(f_start),
                "f_end": int(f_end),
                "base_dir": base_dir,
            }
        )

    # Pad if user asked for more closeups than bins
    while len(clusters) < n_closeups:
        clusters.append(clusters[len(clusters) % len(clusters)])
    return clusters[:n_closeups]


def build_view_cameras(
    view_mode: str,
    center: np.ndarray,
    size: float,
    width: int,
    height: int,
    mn: np.ndarray,
    mx: np.ndarray,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Build camera shot list for either 'full' (4 cuts) or a fixed oscillating view."""
    is_portrait = width < height
    dist_scale = 1.08 if is_portrait else 1.0
    aspect = float(width) / float(height)

    if view_mode == "full":
        shots = [
            (1,   np.array([0.90, -1.00, 0.48]), 2.35, 55.0),
            (175, np.array([0.60, -0.95, 0.14]), 2.00, 42.0),
            (330, np.array([-0.85, -0.80, 0.75]), 2.30, 60.0),
            (470, np.array([0.95, -1.00, 0.30]), 2.15, 55.0),
        ]
        angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    else:
        if view_mode not in ANGLE_VIEWS:
            raise ValueError(f"Unknown view mode: {view_mode}")
        direction, dist, lens = ANGLE_VIEWS[view_mode]
        shots = [(1, direction, dist, lens)]
        angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 37)

    cam_data: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for f_start, direction, dist, lens in shots:
        d_norm = direction / np.linalg.norm(direction)
        safe_dist = fit_camera_distance(
            center, d_norm, size * dist * dist_scale, lens, width, height, mn, mx, angles=angles,
        )
        eye = center + d_norm * safe_dist
        view = mat4_look_at(eye, center, np.array([0.0, 0.0, 1.0]))
        vfov = 2.0 * math.atan((18.0 * float(height) / float(width)) / lens)
        proj = mat4_perspective(vfov, aspect, size * 0.05, size * 50.0)
        cam_data.append((f_start, eye.astype(np.float32), view, proj))
    return cam_data


def render_video(params: dict[str, Any]) -> None:
    """Run single or multi-job GPU assembly renders within one shared OpenGL session."""
    model_path = Path(params["model"]).resolve()
    out_dir = Path(params["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = model_path.stem

    req_samples = int(params.get("samples", 8))
    speed = float(params.get("turntable_speed", 18.0))
    stagger = int(params.get("stagger", 6))
    frames_per_part = int(params.get("frames_per_part", 12))
    fly_mult = float(params.get("fly_mult", 1.8))
    material_key = str(params.get("material", "oak"))

    raw_jobs: list[dict[str, Any]] = list(params.get("jobs") or [params])
    part_roles: dict[str, str] = dict(params.get("part_roles") or {})
    if not part_roles:
        meta_path = model_path.with_suffix(".car_meta.json")
        if meta_path.is_file():
            try:
                with meta_path.open("r", encoding="utf-8") as mf:
                    meta_data = json.load(mf)
                if isinstance(meta_data, dict) and isinstance(meta_data.get("part_roles"), dict):
                    part_roles = {str(k): str(v) for k, v in meta_data["part_roles"].items()}
            except Exception:
                part_roles = {}

    t_session = time.time()
    log(f"[gpu] Loading model: {model_path}")
    parts, mn, mx = load_and_orient_parts(model_path, str(params["front_axis"]), str(params["ground_face"]))
    center = (mn + mx) * 0.5
    size = float(max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]))

    assembly_end = build_assembly_schedule(parts, center, size, fly_mult, stagger, frames_per_part)
    deg_per_frame = speed / FPS
    spin_frames = int(round(360.0 / deg_per_frame))

    ctx = moderngl.create_standalone_context()
    log(f"[gpu] OpenGL device: {ctx.info.get('GL_RENDERER', 'unknown')}")
    ctx.enable(moderngl.DEPTH_TEST)

    max_msaa = int(ctx.info.get("GL_MAX_SAMPLES", 4))
    msaa_samples = max(1, min(req_samples, max_msaa, 8))

    main_prog = ctx.program(vertex_shader=MAIN_VERT, fragment_shader=MAIN_FRAG)
    shadow_prog = ctx.program(vertex_shader=SHADOW_VERT, fragment_shader=SHADOW_FRAG)
    post_prog = ctx.program(vertex_shader=POST_VERT, fragment_shader=POST_FRAG)
    post_vao = ctx.vertex_array(post_prog, [])

    # Upload part geometry to GPU VBO/IBO once for all jobs
    for p in parts:
        interleaved = np.hstack([p.vertices, p.normals, p.colors, p.uvs]).astype(np.float32)
        vbo = ctx.buffer(np.ascontiguousarray(interleaved).tobytes())
        ibo = ctx.buffer(p.indices.tobytes())
        p.vao = ctx.vertex_array(
            main_prog,
            [(vbo, "3f 3f 3f 2f", "in_pos", "in_norm", "in_col", "in_uv")],
            index_buffer=ibo,
        )
        p.shadow_vao = ctx.vertex_array(
            shadow_prog,
            [(vbo, "3f 32x", "in_pos")],
            index_buffer=ibo,
        )
        if p.texture_rgba is not None and material_key == "original":
            th, tw = p.texture_rgba.shape[:2]
            tex = ctx.texture((tw, th), 4, p.texture_rgba.tobytes())
            tex.build_mipmaps()
            p.tex = tex

    # Studio Floor quad
    floor_half = size * 20.0
    fz = float(mn[2] - 0.0002)
    cx, cy = float(center[0]), float(center[1])
    floor_verts = np.array([
        [cx - floor_half, cy - floor_half, fz, 0, 0, 1, 1, 1, 1, 0, 0],
        [cx + floor_half, cy - floor_half, fz, 0, 0, 1, 1, 1, 1, 1, 0],
        [cx + floor_half, cy + floor_half, fz, 0, 0, 1, 1, 1, 1, 1, 1],
        [cx - floor_half, cy + floor_half, fz, 0, 0, 1, 1, 1, 1, 0, 1],
    ], dtype=np.float32)
    floor_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    floor_vao = ctx.vertex_array(
        main_prog,
        [(ctx.buffer(floor_verts.tobytes()), "3f 3f 3f 2f", "in_pos", "in_norm", "in_col", "in_uv")],
        index_buffer=ctx.buffer(floor_idx.tobytes()),
    )

    shadow_size = 2048
    shadow_depth = ctx.depth_texture((shadow_size, shadow_size))
    shadow_depth.compare_func = ""
    shadow_depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
    shadow_fbo = ctx.framebuffer(depth_attachment=shadow_depth)

    # Lights matching blender_assembly.py
    light_specs = [
        ((1.05, -1.30, 1.70), 18.0, (1.0, 0.94, 0.86)),
        ((-1.70, -1.00, 0.55), 0.6, (0.72, 0.80, 1.0)),
        ((-1.05, 1.50, 1.05), 20.0, (1.0, 0.90, 0.76)),
        ((1.35, 1.30, 0.70), 14.0, (0.82, 0.88, 1.0)),
        ((0.10, 0.05, 2.20), 3.0, (1.0, 1.0, 1.0)),
    ]
    l_pos = np.array([center + np.array(o) * size for o, _, _ in light_specs], dtype=np.float32)
    l_dir = np.array([center - p for p in l_pos], dtype=np.float32)
    l_col = np.array([c for _, _, c in light_specs], dtype=np.float32)
    l_eng = np.array([e for _, e, _ in light_specs], dtype=np.float32)

    main_prog["u_light_pos"].write(l_pos.tobytes())
    main_prog["u_light_dir"].write(l_dir.tobytes())
    main_prog["u_light_col"].write(l_col.tobytes())
    main_prog["u_light_energy"].write(l_eng.tobytes())

    key_eye = l_pos[0].astype(np.float64)
    key_view = mat4_look_at(key_eye, center, np.array([0.0, 0.0, 1.0]))
    ortho_span = size * 1.4
    key_proj = mat4_ortho(-ortho_span, ortho_span, -ortho_span, ortho_span, size * 0.1, size * 8.0)
    light_mvp = key_proj @ key_view

    if material_key != "original":
        if material_key not in WOODS:
            raise ValueError(f"Unknown material key: {material_key}")
        dark, base_c, light_c, spec, rough = WOODS[material_key]
        main_prog["u_wood_dark"].value = dark
        main_prog["u_wood_base"].value = base_c
        main_prog["u_wood_light"].value = light_c
        main_prog["u_specular"].value = spec
        main_prog["u_roughness"].value = rough

    # Initialize optional macro/closeup/still handling inside render_video
    ffmpeg_exe = find_ffmpeg()
    use_nvenc = probe_nvenc(ffmpeg_exe)
    log(f"[encoder] {'h264_nvenc (GPU)' if use_nvenc else 'libx264 (CPU)'}")

    tt_pivot = np.array([center[0], center[1], 0.0], dtype=np.float64)
    mat_t_pos = mat4_translate(tt_pivot)
    mat_t_neg = mat4_translate(-tt_pivot)

    max_closeups = max(
        (int(j.get("cluster_idx", -1)) + 1 for j in raw_jobs if str(j.get("view", "")).lower() == "closeup"),
        default=0,
    )
    closeup_clusters = select_closeup_clusters(parts, mn, mx, max_closeups, assembly_end)

    fb_res: tuple[int, int] | None = None
    msaa_fbo = hdr_fbo = ldr_fbo = hdr_tex = ldr_tex = msaa_color = msaa_depth = None
    pbos: list[moderngl.Buffer] = []

    def ensure_fbos(w: int, h: int) -> None:
        nonlocal fb_res, msaa_fbo, hdr_fbo, ldr_fbo, hdr_tex, ldr_tex, msaa_color, msaa_depth, pbos
        if fb_res == (w, h):
            return
        for obj in (msaa_fbo, hdr_fbo, ldr_fbo, hdr_tex, ldr_tex, msaa_color, msaa_depth):
            if obj is not None:
                obj.release()
        for buf in pbos:
            buf.release()
        msaa_color = ctx.renderbuffer((w, h), 4, samples=msaa_samples, dtype="f2")
        msaa_depth = ctx.depth_renderbuffer((w, h), samples=msaa_samples)
        msaa_fbo = ctx.framebuffer(color_attachments=[msaa_color], depth_attachment=msaa_depth)
        hdr_tex = ctx.texture((w, h), 4, dtype="f2")
        hdr_fbo = ctx.framebuffer(color_attachments=[hdr_tex])
        ldr_tex = ctx.texture((w, h), 4)
        ldr_fbo = ctx.framebuffer(color_attachments=[ldr_tex])
        pbos = [ctx.buffer(reserve=w * h * 3), ctx.buffer(reserve=w * h * 3)]
        fb_res = (w, h)

    def render_scene_frame(
        cam_eye: np.ndarray,
        view_m: np.ndarray,
        proj_m: np.ndarray,
        w: int,
        h: int,
        visible_parts: list[tuple[PartMesh, np.ndarray]],
        theme_id: int = 0,
        xray: float = 0.0,
        hud_tex: moderngl.Texture | None = None,
        title_tex: moderngl.Texture | None = None,
        title_alpha: float = 0.0,
        drive_dx: float = 0.0,
    ) -> None:
        if abs(drive_dx) > 1e-6:
            shift = np.array([drive_dx, 0.0, 0.0], dtype=np.float64)
            cur_kv = mat4_look_at(key_eye + shift, center + shift, np.array([0.0, 0.0, 1.0]))
            cur_light_mvp = key_proj @ cur_kv
        else:
            cur_light_mvp = light_mvp

        shadow_fbo.use()
        ctx.viewport = (0, 0, shadow_size, shadow_size)
        ctx.clear(depth=1.0)
        for p, model_m in visible_parts:
            l_mvp = cur_light_mvp @ model_m
            shadow_prog["u_light_mvp"].write(l_mvp.T.tobytes())
            p.shadow_vao.render()

        assert msaa_fbo is not None and hdr_fbo is not None and ldr_fbo is not None and hdr_tex is not None
        msaa_fbo.use()
        ctx.viewport = (0, 0, w, h)
        if theme_id == 1:
            ctx.clear(0.68, 0.65, 0.60, 1.0, depth=1.0)
        else:
            ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        main_prog["u_cam_pos"].write(cam_eye.tobytes())
        main_prog["u_view"].write(view_m.T.tobytes())
        main_prog["u_proj"].write(proj_m.T.tobytes())
        main_prog["u_light_mvp"].write(cur_light_mvp.T.tobytes())
        main_prog["u_theme"].value = theme_id
        main_prog["u_xray"].value = float(xray)
        main_prog["u_scene_scale"].value = float(size)
        main_prog["u_scene_center"].value = (float(center[0]), float(center[1]), float(center[2]))
        shadow_depth.use(location=1)
        main_prog["u_shadow_map"].value = 1

        main_prog["u_mode"].value = 2
        main_prog["u_model"].write(np.eye(4, dtype=np.float32).T.tobytes())
        floor_vao.render()

        for p, model_m in visible_parts:
            main_prog["u_model"].write(model_m.T.tobytes())
            role = part_roles.get(p.name, "body")
            if role == "wheel_rubber":
                main_prog["u_mode"].value = 3
            elif material_key == "original":
                main_prog["u_mode"].value = 1
                main_prog["u_base_factor"].value = p.base_color_rgba
                main_prog["u_roughness"].value = p.roughness
                main_prog["u_metallic"].value = p.metallic
                if p.tex is not None:
                    p.tex.use(location=0)
                    main_prog["u_tex"].value = 0
                    main_prog["u_has_tex"].value = 1
                else:
                    main_prog["u_has_tex"].value = 0
            else:
                main_prog["u_mode"].value = 0
                main_prog["u_tint"].value = p.tint
            p.vao.render()

        ctx.copy_framebuffer(hdr_fbo, msaa_fbo)
        ldr_fbo.use()
        hdr_tex.use(location=0)
        post_prog["u_hdr"].value = 0
        if hud_tex is not None:
            hud_tex.use(location=2)
            post_prog["u_hud"].value = 2
            post_prog["u_has_hud"].value = 1
        else:
            post_prog["u_has_hud"].value = 0
        if title_tex is not None and title_alpha > 0.005:
            title_tex.use(location=3)
            post_prog["u_title"].value = 3
            post_prog["u_has_title"].value = 1
            post_prog["u_title_alpha"].value = float(title_alpha)
        else:
            post_prog["u_has_title"].value = 0
            post_prog["u_title_alpha"].value = 0.0
        post_vao.render(moderngl.TRIANGLES, vertices=3)

    for job_idx, job in enumerate(raw_jobs):
        res = [int(job["resolution"][0]), int(job["resolution"][1])]
        width, height = res[0], res[1]
        is_portrait = width < height
        view_mode = str(job.get("view", "full")).lower()
        out_name = str(job.get("output_filename") or f"{stem}_{view_mode}.mp4")
        out_path = out_dir / out_name

        theme_str = str(job.get("studio_theme") or params.get("studio_theme") or ("warm_light" if view_mode == "short" else "dark"))
        theme_id = 1 if theme_str == "warm_light" else 0
        job_fps = FPS
        short_plan: short_director.ShortPlan | None = None
        hud_tex: moderngl.Texture | None = None
        title_tex: moderngl.Texture | None = None
        temp_wav: Path | None = None

        if view_mode == "short":
            job_fps = int(job.get("fps") or params.get("short_fps") or 30)
            target_dur = float(job.get("short_duration") or params.get("short_duration") or 22.0)
            audio_raw = str(job.get("audio_path") or params.get("audio_path") or "").strip()
            audio_path = Path(audio_raw) if audio_raw else None
            start_raw = job.get("audio_start_sec", params.get("audio_start_sec"))
            start_sec = float(start_raw) if start_raw is not None and str(start_raw).strip() != "" else None
            seed_raw = job.get("short_seed", params.get("short_seed"))
            seed_val = int(seed_raw) if seed_raw is not None else None
            forced_tricks = job.get("short_tricks") or params.get("short_tricks")
            raw_brand = job.get("brand_text", params.get("brand_text", "SnapAssemble Studio"))
            brand_text = str(raw_brand) if raw_brand is not None else ""
            car_name = str(job.get("car_name") or params.get("car_name") or "").strip()

            if audio_path and audio_path.is_file():
                safe_name = audio_path.name.encode("ascii", errors="replace").decode("ascii")
                log(f"[audio] Analyzing beats: {safe_name}")
                beat_plan = audio_beats.analyze_audio(audio_path, ffmpeg_exe, target_duration=target_dur, start_sec=start_sec)
            else:
                log("[audio] No audio file provided; using fallback 120 BPM beat grid")
                beats = [0.5 + 0.5 * k for k in range(int(target_dur * 2) - 1)]
                beat_plan = audio_beats.BeatPlan(
                    bpm=120.0,
                    segment_start=0.0,
                    duration=target_dur,
                    drop_time=1.5,
                    beat_times=beats,
                    beat_strengths=[0.8] * len(beats),
                )

            short_plan = short_director.build_short_plan(
                parts,
                mn,
                mx,
                beat_plan,
                fps=job_fps,
                seed=seed_val,
                forced_tricks=forced_tricks,
                part_roles=part_roles,
            )
            total_frames = short_plan.total_frames
            log(
                f"[short] BPM={beat_plan.bpm:.1f} seg={beat_plan.segment_start:.2f}s "
                f"drop={short_plan.drop_time:.2f}s dur={short_plan.total_duration:.2f}s "
                f"wheels={len(short_plan.wheel_map)} groups={len(short_plan.groups)}"
            )
            log(f"[short] seed={short_plan.seed} tricks={','.join(short_plan.tricks)}")

            if audio_path and audio_path.is_file():
                fd_w, wav_str = tempfile.mkstemp(suffix=".wav", prefix="short_mix_")
                os.close(fd_w)
                temp_wav = Path(wav_str)
                audio_beats.mix_short_audio(
                    audio_path,
                    ffmpeg_exe,
                    beat_plan,
                    short_plan.total_duration,
                    short_plan.snap_times,
                    short_plan.drop_time,
                    short_plan.drive_start,
                    temp_wav,
                    seed=short_plan.seed,
                )

            hud_rgba = short_director.render_hud_overlay(width, height, len(parts), brand_text=brand_text)
            hud_tex = ctx.texture((width, height), 4, hud_rgba)
            hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            if car_name:
                title_rgba = short_director.render_title_overlay(width, height, car_name)
                title_tex = ctx.texture((width, height), 4, title_rgba)
                title_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        elif view_mode == "full":
            total_frames = assembly_end + spin_frames + 30
        elif view_mode == "closeup":
            c_idx = int(job.get("cluster_idx", 0))
            cl = closeup_clusters[c_idx]
            total_frames = cl["f_end"] - cl["f_start"] + 1
        elif view_mode == "macro":
            total_frames = 108
        else:
            total_frames = assembly_end + 30

        log(f"[job] {job_idx + 1}/{len(raw_jobs)} {view_mode} {width}x{height} -> {out_path.name}")
        log(f"[total] {total_frames} frames")

        ensure_fbos(width, height)
        cam_data = (
            build_view_cameras(view_mode, center, size, width, height, mn, mx)
            if view_mode in ("full", "front", "back", "side", "top")
            else []
        )

        t_job = time.time()
        ff_proc = start_ffmpeg_writer(ffmpeg_exe, width, height, job_fps, out_path, use_nvenc, audio_wav=temp_wav)
        frame_q: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        write_err: list[BaseException] = []

        def writer_loop(proc: subprocess.Popen[bytes] = ff_proc, q: queue.Queue[bytes | None] = frame_q, err_list: list[BaseException] = write_err) -> None:
            try:
                assert proc.stdin is not None
                while True:
                    buf = q.get()
                    if buf is None:
                        break
                    proc.stdin.write(buf)
            except BaseException as exc:
                err_list.append(exc)
            finally:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except OSError:
                    pass

        wt = threading.Thread(target=writer_loop, daemon=True)
        wt.start()

        active_shot_idx = 0
        aspect = float(width) / float(height)
        try:
            for frame in range(1, total_frames + 1):
                if view_mode == "short" and short_plan is not None:
                    cam_eye, view_m, proj_m, visible_parts, xray_val, drive_dx, title_alpha = short_director.compute_short_frame_state(
                        short_plan, parts, center, size, width, height, frame
                    )
                    render_scene_frame(
                        cam_eye,
                        view_m,
                        proj_m,
                        width,
                        height,
                        visible_parts,
                        theme_id=theme_id,
                        xray=xray_val,
                        hud_tex=hud_tex,
                        title_tex=title_tex,
                        title_alpha=title_alpha,
                        drive_dx=drive_dx,
                    )
                else:
                    if view_mode in ("full", "front", "back", "side", "top"):
                        while active_shot_idx + 1 < len(cam_data) and frame >= cam_data[active_shot_idx + 1][0]:
                            active_shot_idx += 1
                        _, cam_eye, view_m, proj_m = cam_data[active_shot_idx]
                        if view_mode == "full":
                            tt_angle = math.radians(deg_per_frame * (frame - 1))
                        else:
                            t_sway = min(1.0, (frame - 1) / max(1, assembly_end - 1))
                            tt_angle = math.radians(45.0 * math.sin(2.0 * math.pi * t_sway))
                        asm_frame = frame
                    elif view_mode == "closeup":
                        c_idx = int(job.get("cluster_idx", 0))
                        cl = closeup_clusters[c_idx]
                        asm_frame = cl["f_start"] + (frame - 1)
                        u = (frame - 1) / max(1, total_frames - 1)
                        yaw = math.radians(-10.0 + 20.0 * u)
                        cy, sy = math.cos(yaw), math.sin(yaw)
                        bd = cl["base_dir"]
                        rot_dir = np.array([bd[0] * cy - bd[1] * sy, bd[0] * sy + bd[1] * cy, bd[2]], dtype=np.float64)
                        rot_dir /= np.linalg.norm(rot_dir)
                        dist_mult = (1.18 - 0.24 * ease_out_cubic(u)) * (1.16 if is_portrait else 1.0)
                        eye64 = cl["target"] + rot_dir * (cl["c_size"] * 2.10 * dist_mult)
                        cam_eye = eye64.astype(np.float32)
                        view_m = mat4_look_at(eye64, cl["target"], np.array([0.0, 0.0, 1.0]))
                        vfov = 2.0 * math.atan((18.0 * float(height) / float(width)) / 65.0)
                        proj_m = mat4_perspective(vfov, aspect, size * 0.03, size * 50.0)
                        tt_angle = 0.0
                    else:  # macro sweep
                        asm_frame = assembly_end
                        u = (frame - 1) / max(1, total_frames - 1)
                        e = 0.5 - 0.5 * math.cos(math.pi * u)
                        target64 = center + np.array([(0.26 - 0.52 * e) * size, 0.0, (0.02 + 0.03 * e) * size])
                        macro_scale = 1.18 if is_portrait else 0.92
                        offset_dir = np.array([0.55 - 0.85 * e, -0.85 - 0.05 * e, 0.30 + 0.14 * e], dtype=np.float64)
                        offset_dir /= np.linalg.norm(offset_dir)
                        eye64 = target64 + offset_dir * (size * 1.15 * macro_scale)
                        cam_eye = eye64.astype(np.float32)
                        view_m = mat4_look_at(eye64, target64, np.array([0.0, 0.0, 1.0]))
                        vfov = 2.0 * math.atan((18.0 * float(height) / float(width)) / 65.0)
                        proj_m = mat4_perspective(vfov, aspect, size * 0.03, size * 50.0)
                        tt_angle = 0.0

                    tt_mat = mat_t_pos @ mat4_rotate_z(tt_angle) @ mat_t_neg
                    visible_parts = []
                    for p in parts:
                        if not p.is_base and asm_frame < p.start_frame:
                            continue
                        if p.is_base or asm_frame >= p.end_frame:
                            model_m = tt_mat
                        else:
                            t = (asm_frame - p.start_frame) / max(1, (p.end_frame - p.start_frame))
                            offset = p.fly_vec * (1.0 - ease_out_cubic(t))
                            model_m = tt_mat @ mat4_translate(offset)
                        visible_parts.append((p, model_m))

                    render_scene_frame(cam_eye, view_m, proj_m, width, height, visible_parts, theme_id=theme_id)

                cur_pbo = pbos[frame & 1]
                ldr_fbo.read_into(cur_pbo, components=3)
                if frame > 1:
                    prev_pbo = pbos[(frame - 1) & 1]
                    frame_q.put(prev_pbo.read())

                if frame == 1 or frame % 24 == 0 or frame == total_frames:
                    log(f"Fra:{frame} Mem:GPU | Time:{time.time() - t_job:.2f}s | {view_mode} {width}x{height}")

                if write_err:
                    raise write_err[0]

            frame_q.put(pbos[total_frames & 1].read())
            frame_q.put(None)
            wt.join()
            ret_code = ff_proc.wait()
            if ret_code != 0:
                err_bytes = ff_proc.stderr.read() if ff_proc.stderr else b""
                raise RuntimeError(f"FFmpeg exited with code {ret_code}: {err_bytes.decode('ascii', errors='replace')}")

            job_elapsed = time.time() - t_job
            log(f"[video] {out_path} ({job_elapsed:.2f}s, {total_frames / max(job_elapsed, 1e-4):.1f} fps)")
        finally:
            if hud_tex is not None:
                hud_tex.release()
            if title_tex is not None:
                title_tex.release()
            if temp_wav is not None and temp_wav.is_file():
                try:
                    temp_wav.unlink()
                except OSError:
                    pass

    # Render 5 assembled still PNGs per requested orientation resolution
    still_requests: list[tuple[str, int, int]] = list(params.get("still_requests") or [])
    if params.get("stills") and not still_requests:
        seen_orients: set[str] = set()
        for j in raw_jobs:
            rw, rh = int(j["resolution"][0]), int(j["resolution"][1])
            okey = str(j.get("orientation") or ("portrait" if rw < rh else "landscape"))
            if okey not in seen_orients:
                seen_orients.add(okey)
                still_requests.append((okey, rw, rh))

    if still_requests:
        static_parts = [(p, np.eye(4, dtype=np.float32)) for p in parts]
        zero_angle = np.array([0.0], dtype=np.float64)
        for okey, sw, sh in still_requests:
            ensure_fbos(sw, sh)
            aspect = float(sw) / float(sh)
            dist_scale = 1.08 if sw < sh else 1.0
            for sname, sdir, slens in STILL_VIEWS:
                d_norm = sdir / np.linalg.norm(sdir)
                safe_dist = fit_camera_distance(
                    center, d_norm, size * 2.25 * dist_scale, slens, sw, sh, mn, mx, angles=zero_angle,
                )
                eye64 = center + d_norm * safe_dist
                view_m = mat4_look_at(eye64, center, np.array([0.0, 0.0, 1.0]))
                vfov = 2.0 * math.atan((18.0 * float(sh) / float(sw)) / slens)
                proj_m = mat4_perspective(vfov, aspect, size * 0.05, size * 50.0)
                render_scene_frame(eye64.astype(np.float32), view_m, proj_m, sw, sh, static_parts)
                assert ldr_fbo is not None
                raw_rgb = ldr_fbo.read(components=3)
                img_path = out_dir / f"{stem}_{sname}_{okey}.png"
                Image.frombytes("RGB", (sw, sh), raw_rgb).save(img_path)
                log(f"[still] {img_path}")

    log(f"[done] total elapsed: {time.time() - t_session:.2f}s ({len(raw_jobs)} video(s))")


def main() -> None:
    """Entry point reading JSON parameters path from CLI."""
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python gpu_assembly.py <params.json>")
    params_path = Path(sys.argv[1])
    with params_path.open("r", encoding="utf-8-sig") as f:
        params = json.load(f)
    try:
        render_video(params)
    except Exception as exc:
        log(f"[ERROR] GPU render failed: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
