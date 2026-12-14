"""Offscreen 3D preview renderer and pixel-accurate part role picker for the desktop UI."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gpu_assembly
import short_director

PART_ROLES: tuple[str, ...] = ("body", "wheel_rubber", "wheel_wood", "hero")

ROLE_LABELS_ASCII: dict[str, str] = {
    "body": "Body (Wood)",
    "wheel_rubber": "Wheel (Black Rubber)",
    "wheel_wood": "Wheel (Wood)",
    "hero": "Hero Feature (Wood)",
}

ROLE_PREVIEW_RGB: dict[str, tuple[float, float, float]] = {
    "body": (0.76, 0.58, 0.36),
    "wheel_rubber": (0.12, 0.14, 0.16),
    "wheel_wood": (0.90, 0.62, 0.16),
    "hero": (0.16, 0.68, 0.92),
}

_PREVIEW_VERT = """
#version 330 core
layout (location = 0) in vec3 in_pos;
layout (location = 1) in vec3 in_norm;
uniform mat4 u_mvp;
out vec3 v_norm;
void main() {
    v_norm = in_norm;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

_PREVIEW_FRAG = """
#version 330 core
in vec3 v_norm;
out vec4 frag_color;
uniform vec3 u_color;
uniform int u_flat;
uniform vec3 u_rim_color;
uniform float u_rim_amt;
uniform vec3 u_view_dir;

void main() {
    if (u_flat == 1) {
        frag_color = vec4(u_color, 1.0);
        return;
    }
    vec3 N = normalize(v_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 L1 = normalize(vec3(0.55, -0.65, 0.85));
    vec3 L2 = normalize(vec3(-0.70, 0.45, 0.50));
    float d1 = max(dot(N, L1), 0.0);
    float d2 = max(dot(N, L2), 0.0);
    vec3 col = u_color * (0.34 + 0.68 * d1 + 0.24 * d2);
    if (u_rim_amt > 0.01) {
        float rim = pow(1.0 - max(dot(N, normalize(u_view_dir)), 0.0), 1.8);
        col = mix(col, u_rim_color, rim * u_rim_amt);
    }
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


@dataclass
class PreviewSnapshot:
    """Rendered RGBA preview image and matching per-pixel part-index lookup table."""

    image: Image.Image
    id_map: np.ndarray  # (H, W) int32, -1 for background, >=0 for part index


def meta_path_for_model(model_path: Path) -> Path:
    """Return sidecar .car_meta.json path for a 3D model."""
    return model_path.with_suffix(".car_meta.json")


def load_car_meta(model_path: Path) -> dict[str, Any]:
    """Load saved car orientation and part role tags if present."""
    mp = meta_path_for_model(model_path)
    if not mp.is_file():
        return {}
    try:
        with mp.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_car_meta(
    model_path: Path,
    front_axis: str,
    ground_face: str,
    car_name: str,
    part_roles: dict[str, str],
) -> Path:
    """Persist user-verified car orientation and part role overrides alongside the model."""
    mp = meta_path_for_model(model_path)
    payload = {
        "front_axis": front_axis,
        "ground_face": ground_face,
        "car_name": car_name,
        "part_roles": {k: v for k, v in part_roles.items() if v != "body"},
    }
    with mp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return mp


def find_symmetric_twin(
    part_idx: int,
    parts: list[gpu_assembly.PartMesh],
    center: np.ndarray,
    size: float,
) -> int | None:
    """Find the Y-mirrored left/right twin of a part if one exists."""
    p = parts[part_idx]
    tol_pos = size * 0.045
    tol_dim = size * 0.04
    if abs(float(p.center[1] - center[1])) <= tol_pos * 0.5:
        return None
    target_y = 2.0 * float(center[1]) - float(p.center[1])
    best_idx: int | None = None
    best_err = float("inf")
    for idx, q in enumerate(parts):
        if idx == part_idx:
            continue
        pos_err = math.hypot(float(q.center[0] - p.center[0]), float(q.center[2] - p.center[2]))
        y_err = abs(float(q.center[1]) - target_y)
        dim_err = float(np.linalg.norm(q.size - p.size))
        if pos_err <= tol_pos and y_err <= tol_pos and dim_err <= tol_dim:
            score = pos_err + y_err + dim_err
            if score < best_err:
                best_err = score
                best_idx = idx
    return best_idx


class PreviewEngine:
    """Stateful ModernGL offscreen previewer for fast interactive orientation and part picking."""

    def __init__(self, width: int = 440, height: int = 380) -> None:
        self.width = width
        self.height = height
        self.ctx: moderngl.Context | None = None
        self.prog: moderngl.Program | None = None
        self.color_fbo: moderngl.Framebuffer | None = None
        self.id_fbo: moderngl.Framebuffer | None = None
        self.vaos: list[moderngl.VertexArray] = []
        self.parts: list[gpu_assembly.PartMesh] = []
        self.mn = np.zeros(3, dtype=np.float64)
        self.mx = np.ones(3, dtype=np.float64)
        self.center = np.zeros(3, dtype=np.float64)
        self.size = 1.0
        self.model_key: tuple[str, str, str] | None = None

    def _ensure_gl(self) -> None:
        if self.ctx is not None:
            return
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=_PREVIEW_VERT, fragment_shader=_PREVIEW_FRAG)
        c_tex = self.ctx.texture((self.width, self.height), 4)
        d_rb = self.ctx.depth_renderbuffer((self.width, self.height))
        self.color_fbo = self.ctx.framebuffer(color_attachments=[c_tex], depth_attachment=d_rb)

        id_tex = self.ctx.texture((self.width, self.height), 4)
        id_d = self.ctx.depth_renderbuffer((self.width, self.height))
        self.id_fbo = self.ctx.framebuffer(color_attachments=[id_tex], depth_attachment=id_d)

    def load_model(self, model_path: Path, front_axis: str, ground_face: str) -> list[gpu_assembly.PartMesh]:
        """Load and orient the model on GPU if path or orientation changed."""
        self._ensure_gl()
        assert self.ctx is not None and self.prog is not None
        key = (str(model_path.resolve()), front_axis, ground_face)
        if key == self.model_key and self.parts:
            return self.parts

        for vao in self.vaos:
            vao.release()
        self.vaos.clear()

        parts, mn, mx = gpu_assembly.load_and_orient_parts(model_path, front_axis, ground_face)
        self.parts = parts
        self.mn = mn
        self.mx = mx
        self.center = (mn + mx) * 0.5
        self.size = float(max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 1e-4))
        self.model_key = key

        for p in parts:
            interleaved = np.hstack([p.vertices, p.normals]).astype(np.float32)
            vbo = self.ctx.buffer(np.ascontiguousarray(interleaved).tobytes())
            ibo = self.ctx.buffer(p.indices.tobytes())
            vao = self.ctx.vertex_array(
                self.prog,
                [(vbo, "3f 3f", "in_pos", "in_norm")],
                index_buffer=ibo,
            )
            self.vaos.append(vao)
        return self.parts

    def _project_point(self, pt: np.ndarray, mvp: np.ndarray) -> tuple[float, float] | None:
        clip = mvp @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float32)
        if clip[3] <= 1e-5:
            return None
        ndc_x = float(clip[0] / clip[3])
        ndc_y = float(clip[1] / clip[3])
        px = (ndc_x * 0.5 + 0.5) * self.width
        py = (0.5 - ndc_y * 0.5) * self.height
        return px, py

    def render_preview(
        self,
        part_roles: dict[str, str],
        azimuth_deg: float = -48.0,
        elev_deg: float = 24.0,
    ) -> PreviewSnapshot:
        """Render the visual preview (with red FRONT arrow) and exact pixel ID lookup map."""
        self._ensure_gl()
        assert self.ctx is not None and self.prog is not None
        assert self.color_fbo is not None and self.id_fbo is not None

        azim = math.radians(azimuth_deg)
        elev = math.radians(max(-60.0, min(80.0, elev_deg)))
        cam_dir = np.array(
            [math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)],
            dtype=np.float64,
        )
        dist = self.size * 2.15
        eye = self.center + cam_dir * dist
        view_m = short_director._mat4_look_at(eye, self.center, np.array([0.0, 0.0, 1.0]))
        aspect = float(self.width) / float(self.height)
        proj_m = short_director._mat4_perspective(math.radians(38.0), aspect, self.size * 0.02, self.size * 20.0)
        mvp = proj_m @ view_m

        # 1. Visual render pass
        self.color_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.93, 0.91, 0.88, 1.0, depth=1.0)
        self.prog["u_mvp"].write(mvp.T.tobytes())
        self.prog["u_flat"].value = 0
        self.prog["u_view_dir"].value = (float(cam_dir[0]), float(cam_dir[1]), float(cam_dir[2]))

        for p, vao in zip(self.parts, self.vaos):
            role = part_roles.get(p.name, "body")
            base_rgb = ROLE_PREVIEW_RGB.get(role, ROLE_PREVIEW_RGB["body"])
            # Apply subtle per-part shade variation on wood body parts
            shade = p.tint if role == "body" else 1.0
            self.prog["u_color"].value = (base_rgb[0] * shade, base_rgb[1] * shade, base_rgb[2] * shade)
            if role == "wheel_rubber":
                self.prog["u_rim_color"].value = (0.18, 0.85, 0.45)
                self.prog["u_rim_amt"].value = 0.55
            elif role == "wheel_wood":
                self.prog["u_rim_color"].value = (1.0, 0.72, 0.15)
                self.prog["u_rim_amt"].value = 0.45
            elif role == "hero":
                self.prog["u_rim_color"].value = (0.10, 0.75, 1.0)
                self.prog["u_rim_amt"].value = 0.55
            else:
                self.prog["u_rim_color"].value = (0.0, 0.0, 0.0)
                self.prog["u_rim_amt"].value = 0.0
            vao.render()

        raw_rgba = self.color_fbo.read(components=4)
        img = Image.frombytes("RGBA", (self.width, self.height), raw_rgba).transpose(Image.FLIP_TOP_BOTTOM)

        # 2. Flat RGB ID-picking pass (part_idx + 1 encoded in 24-bit RGB)
        self.id_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self.prog["u_flat"].value = 1
        self.prog["u_rim_amt"].value = 0.0
        for idx, vao in enumerate(self.vaos):
            pid = idx + 1
            r = (pid & 0xFF) / 255.0
            g = ((pid >> 8) & 0xFF) / 255.0
            b = ((pid >> 16) & 0xFF) / 255.0
            self.prog["u_color"].value = (r, g, b)
            vao.render()

        id_bytes = self.id_fbo.read(components=3)
        id_rgb = np.frombuffer(id_bytes, dtype=np.uint8).reshape(self.height, self.width, 3)
        id_rgb = np.flipud(id_rgb)
        encoded = (
            id_rgb[:, :, 0].astype(np.int32)
            + (id_rgb[:, :, 1].astype(np.int32) << 8)
            + (id_rgb[:, :, 2].astype(np.int32) << 16)
        )
        id_map = encoded - 1  # -1 where background

        # 3. Draw bold 3D-projected Forward (+X) Arrow + FRONT label onto visual preview
        draw = ImageDraw.Draw(img)
        arrow_z = float(self.mn[2]) + 0.002
        p_tail = self._project_point(np.array([float(self.mx[0]) + self.size * 0.03, float(self.center[1]), arrow_z]), mvp)
        p_head = self._project_point(np.array([float(self.mx[0]) + self.size * 0.24, float(self.center[1]), arrow_z]), mvp)
        p_left = self._project_point(np.array([float(self.mx[0]) + self.size * 0.16, float(self.center[1]) + self.size * 0.06, arrow_z]), mvp)
        p_right = self._project_point(np.array([float(self.mx[0]) + self.size * 0.16, float(self.center[1]) - self.size * 0.06, arrow_z]), mvp)

        if p_tail and p_head and p_left and p_right:
            draw.line([p_tail, p_head], fill=(225, 42, 42, 245), width=6)
            draw.polygon([p_head, p_left, p_right], fill=(225, 42, 42, 255))
            try:
                f_lbl = ImageFont.truetype(str(short_director.get_font_path()), 16)
            except OSError:
                f_lbl = ImageFont.load_default()
            lx = max(8.0, min(float(self.width - 70), p_head[0] - 24.0))
            ly = max(8.0, min(float(self.height - 28), p_head[1] - 26.0))
            draw.rounded_rectangle((lx - 6, ly - 3, lx + 60, ly + 19), radius=6, fill=(225, 42, 42, 230))
            draw.text((lx, ly), "FRONT", font=f_lbl, fill=(255, 255, 255, 255))

        return PreviewSnapshot(image=img, id_map=id_map)

    def release(self) -> None:
        """Cleanly release GPU preview buffers."""
        for vao in self.vaos:
            vao.release()
        self.vaos.clear()
        for obj in (self.color_fbo, self.id_fbo, self.prog, self.ctx):
            if obj is not None:
                obj.release()
        self.color_fbo = self.id_fbo = self.prog = self.ctx = None
