"""Blender 端：依 JSON 參數把模型做成「零件飛入組裝 + 轉台旋轉 + 黑底木紋」的動畫影片。

由 assembly_app.pyw 呼叫：
  blender.exe -b --factory-startup --python blender_assembly.py -- params.json

JSON 參數：
{
  "model":       "D:/.../3wheel.glb",
  "front_axis":  "+X",        # 模型自己的車頭方向
  "ground_face": "-Z",        # 模型自己的「貼地面」外向法線（必須朝下）
  "material":    "oak",       # light_wood / oak / walnut / black_oak / birch / original
  "out_dir":     "D:/.../out",
  "resolution":  [1920, 1080],
  "samples":     64,
  "turntable_speed": 18.0,
  "stagger":     6,
  "frames_per_part": 12,
  "fly_mult":    1.8,
  "render":      true
}
"""
import bpy
import json
import math
import os
import sys
import mathutils
from mathutils.bvhtree import BVHTree

FPS = 24
AXES = {
    "+X": mathutils.Vector((1, 0, 0)),
    "-X": mathutils.Vector((-1, 0, 0)),
    "+Y": mathutils.Vector((0, 1, 0)),
    "-Y": mathutils.Vector((0, -1, 0)),
    "+Z": mathutils.Vector((0, 0, 1)),
    "-Z": mathutils.Vector((0, 0, -1)),
}

WOODS = {
    # label, 深紋, 主色, 亮紋, 鏡面強度, 粗糙度
    "light_wood": ("淺色木紋", (0.110, 0.075, 0.040), (0.420, 0.310, 0.185), (0.560, 0.440, 0.290), 0.20, 0.55),
    "oak":        ("原色橡木", (0.070, 0.028, 0.010), (0.290, 0.140, 0.052), (0.420, 0.235, 0.100), 0.20, 0.50),
    "walnut":     ("深色胡桃", (0.020, 0.008, 0.0035), (0.085, 0.038, 0.016), (0.140, 0.070, 0.032), 0.15, 0.55),
    "black_oak":  ("黑色橡木", (0.0005, 0.0004, 0.0003), (0.0022, 0.0017, 0.0013), (0.0120, 0.0090, 0.0060), 0.02, 0.75),
    "birch":      ("白色樺木", (0.180, 0.130, 0.085), (0.550, 0.450, 0.330), (0.680, 0.580, 0.450), 0.22, 0.52),
}


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- 參數
def read_params():
    argv = sys.argv
    path = argv[argv.index("--") + 1] if "--" in argv else None
    if not path:
        raise SystemExit("缺少參數檔")
    with open(path, "r", encoding="utf-8-sig") as f:
        p = json.load(f)
    p.setdefault("front_axis", "+X")
    p.setdefault("ground_face", "-Z")
    p.setdefault("material", "oak")
    p.setdefault("resolution", [1920, 1080])
    p.setdefault("samples", 64)
    p.setdefault("turntable_speed", 18.0)
    p.setdefault("stagger", 6)
    p.setdefault("frames_per_part", 12)
    p.setdefault("fly_mult", 1.8)
    p.setdefault("render", True)
    return p


# ---------------------------------------------------------------- 匯入
def import_model(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    else:
        raise ValueError(f"不支援的檔案格式: {ext}")


def flatten_and_bake():
    """解除父子、把旋轉與縮放烘進網格，讓每個零件都能獨立移動"""
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not meshes:
        raise ValueError("模型裡找不到任何網格物件")

    for obj in meshes:
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
    bpy.context.view_layer.update()

    for obj in list(bpy.context.scene.objects):
        if obj.type != 'MESH':
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()

    for obj in meshes:
        if obj.data.users > 1:
            obj.data = obj.data.copy()

    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if len(meshes) == 1:
        # 整個模型被併成單一網格時，用 Loose Parts 拆成零件
        obj = meshes[0]
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.separate(type='LOOSE')
        bpy.ops.object.mode_set(mode='OBJECT')
        meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
        log(f"[parts] 單一網格已拆成 {len(meshes)} 個零件")

    if len(meshes) < 2:
        raise ValueError("模型只有 1 個零件，無法做組裝動畫（請匯入有分件的模型）")
    return meshes


def world_bounds(objs):
    mn = mathutils.Vector((float('inf'),) * 3)
    mx = mathutils.Vector((float('-inf'),) * 3)
    for obj in objs:
        for corner in obj.bound_box:
            p = obj.matrix_world @ mathutils.Vector(corner)
            for i in range(3):
                mn[i] = min(mn[i], p[i])
                mx[i] = max(mx[i], p[i])
    return mn, mx


# ---------------------------------------------------------------- 方向
def orient(objs, front_axis, ground_face):
    """把模型轉到「車頭 = +X、貼地面朝下、最低點在 z=0」"""
    f = AXES[front_axis].normalized()
    g = AXES[ground_face].normalized()
    if abs(f.dot(g)) > 0.95:
        raise ValueError("車頭方向與貼地面相同，無法決定朝向，請重新選擇")

    # 1) 先把貼地面的法線轉到 -Z
    down = mathutils.Vector((0, 0, -1))
    q1 = g.rotation_difference(down)
    r1 = q1.to_matrix().to_4x4()

    # 2) 再把車頭方向轉到 +X（只繞 Z 轉，保持地面仍然朝下）
    f1 = (r1 @ f.to_4d()).to_3d()
    f1.z = 0.0
    if f1.length < 1e-6:
        raise ValueError("車頭方向與貼地面平行，無法決定朝向")
    f1.normalize()
    angle = math.atan2(f1.y, f1.x)
    r2 = mathutils.Matrix.Rotation(-angle, 4, 'Z')
    R = r2 @ r1

    for obj in objs:
        obj.matrix_world = R @ obj.matrix_world
    bpy.context.view_layer.update()

    # 3) 位置歸零：水平置中、底部貼 z=0
    mn, mx = world_bounds(objs)
    offset = mathutils.Vector((-(mn.x + mx.x) * 0.5, -(mn.y + mx.y) * 0.5, -mn.z))
    for obj in objs:
        obj.location = obj.location + offset
    bpy.context.view_layer.update()

    mn, mx = world_bounds(objs)
    log(f"[orient] 車頭={front_axis} 貼地={ground_face} -> "
        f"尺寸 {mx.x - mn.x:.4f} x {mx.y - mn.y:.4f} x {mx.z - mn.z:.4f} m，底面 z={mn.z:.4f}")
    return mn, mx


# ---------------------------------------------------------------- 組裝順序
def obj_center(obj):
    return sum((obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box),
               mathutils.Vector()) / 8.0


def obj_size(obj):
    mn = mathutils.Vector((float('inf'),) * 3)
    mx = mathutils.Vector((float('-inf'),) * 3)
    for c in obj.bound_box:
        p = obj.matrix_world @ mathutils.Vector(c)
        for i in range(3):
            mn[i] = min(mn[i], p[i])
            mx[i] = max(mx[i], p[i])
    return mx - mn


def pick_base(objs):
    """基準件 = 最底層 1/3 高度裡，底面積（XY 投影）最大的零件，通常就是底盤"""
    heights = [obj_center(o).z for o in objs]
    low, high = min(heights), max(heights)
    cut = low + (high - low) / 3.0
    cands = [o for o in objs if obj_center(o).z <= cut] or objs
    return max(cands, key=lambda o: obj_size(o).x * obj_size(o).y)


def _build_bvh_data(obj, shrink_dist):
    """Build shrunk vertices, polygon indices, and resting BVH tree for collision checks."""
    mesh = obj.data
    mat = obj.matrix_world
    rot_mat = mat.to_3x3().normalized()
    verts = []
    for v in mesh.vertices:
        w = mat @ v.co
        if shrink_dist > 0.0:
            wn = (rot_mat @ v.normal).normalized()
            w = w - wn * shrink_dist
        verts.append(w)
    polys = [tuple(p.vertices) for p in mesh.polygons]
    bvh = BVHTree.FromPolygons(verts, polys)
    mn = mathutils.Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    mx = mathutils.Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    return verts, polys, bvh, mn, mx


def _bvh_overlap_at(data_a, off_a, data_b, off_b):
    """Test whether two meshes overlap after translating by off_a and off_b."""
    verts_a, polys_a, _, mn_a, mx_a = data_a
    verts_b, polys_b, bvh_b, mn_b, mx_b = data_b
    a0, a1 = mn_a + off_a, mx_a + off_a
    b0, b1 = mn_b + off_b, mx_b + off_b
    if a0.x >= b1.x or b0.x >= a1.x or a0.y >= b1.y or b0.y >= a1.y or a0.z >= b1.z or b0.z >= a1.z:
        return False
    moved_a = [v + off_a for v in verts_a]
    bvh_a = BVHTree.FromPolygons(moved_a, polys_a)
    if off_b.length_squared < 1e-12:
        return bool(bvh_a.overlap(bvh_b))
    moved_b = [v + off_b for v in verts_b]
    bvh_b_moved = BVHTree.FromPolygons(moved_b, polys_b)
    return bool(bvh_a.overlap(bvh_b_moved))


def build_plan(objs, center, max_dim, fly_mult, stagger, frames_per_part):
    """Compute collision-free peel-the-onion disassembly order and space-time schedule."""
    n = len(objs)
    base = pick_base(objs)
    base_idx = objs.index(base)
    shrink = max_dim * 0.0025
    joint_clear = max_dim * 0.055
    fly = max_dim * fly_mult
    zero = mathutils.Vector((0.0, 0.0, 0.0))

    bvh_data = [_build_bvh_data(o, shrink) for o in objs]
    rest_neighbors = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if _bvh_overlap_at(bvh_data[i], zero, bvh_data[j], zero):
                rest_neighbors[i].add(j)
                rest_neighbors[j].add(i)

    cand_dirs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                v = mathutils.Vector((dx, dy, dz)).normalized()
                if v.z < -0.6:
                    continue
                cand_dirs.append((abs(dx) + abs(dy) + abs(dz), v))

    part_dirs = {}
    for idx in range(n):
        if idx == base_idx:
            continue
        hint = obj_center(objs[idx]) - center
        hint = hint.normalized() if hint.length > 1e-6 else mathutils.Vector((0.0, 0.0, 1.0))
        ordered = sorted(
            cand_dirs,
            key=lambda item: item[1].dot(hint) * 1.5
            + (0.35 if item[1].z > 0.2 else (-0.4 if item[1].z < -0.2 else 0.0))
            - 0.08 * item[0],
            reverse=True,
        )[:12]
        part_dirs[idx] = [d for _, d in ordered]

    step_fracs = [0.02, 0.045, 0.085, 0.15, 0.28, 0.50, 0.80]
    blocker_cache = {}

    def get_blockers(idx, d_idx):
        key = (idx, d_idx)
        if key in blocker_cache:
            return blocker_cache[key]
        end_off = part_dirs[idx][d_idx] * fly
        blk = set()
        for frac in step_fracs:
            off = end_off * frac
            dist = off.length
            for o in range(n):
                if o == idx or o in blk:
                    continue
                if o in rest_neighbors[idx] and dist <= joint_clear:
                    continue
                if _bvh_overlap_at(bvh_data[idx], off, bvh_data[o], zero):
                    blk.add(o)
        blocker_cache[key] = blk
        return blk

    remaining = {i for i in range(n) if i != base_idx}
    order_cands = sorted(
        remaining,
        key=lambda i: (obj_center(objs[i]) - center).length + obj_center(objs[i]).z,
        reverse=True,
    )
    disassembly = []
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

    # Space-time stagger check against moving parts
    scheduled = []
    cur_f = 11
    for idx, fly_vec in reversed(disassembly):
        start_f = cur_f
        while True:
            end_f = start_f + frames_per_part
            conflict_until = None
            for o_idx, o_s, o_e, o_vec in scheduled:
                if o_e <= start_f or o_s >= end_f:
                    continue
                for f in range(max(start_f, o_s), min(end_f, o_e)):
                    t1 = (f - start_f) / max(1, frames_per_part)
                    t2 = (f - o_s) / max(1, frames_per_part)
                    off = fly_vec * ((1.0 - t1) ** 3)
                    o_off = o_vec * ((1.0 - t2) ** 3)
                    if o_idx in rest_neighbors[idx] and (off - o_off).length <= joint_clear:
                        continue
                    if _bvh_overlap_at(bvh_data[idx], off, bvh_data[o_idx], o_off):
                        conflict_until = max(conflict_until or 0, o_e)
                        break
            if conflict_until is None:
                break
            start_f = conflict_until
        end_f = start_f + frames_per_part
        scheduled.append((idx, start_f, end_f, fly_vec))
        cur_f = start_f + stagger

    log(f"[plan] collision-free fallbacks={fallbacks}, parts={n}")
    return base, [(objs[idx], fly_vec, s_f, e_f) for idx, s_f, e_f, fly_vec in scheduled]


def animate(base, schedule):
    scene = bpy.context.scene
    scene.frame_start = 1
    base.keyframe_insert(data_path="location", frame=1)

    max_end = 1
    for obj, fly_vec, start, end in schedule:
        orig = obj.location.copy()
        max_end = max(max_end, end)

        obj.hide_viewport = True
        obj.hide_render = True
        obj.keyframe_insert(data_path="hide_viewport", frame=1)
        obj.keyframe_insert(data_path="hide_render", frame=1)

        obj.location = orig + fly_vec
        obj.keyframe_insert(data_path="location", frame=start)

        obj.hide_viewport = False
        obj.hide_render = False
        obj.keyframe_insert(data_path="hide_viewport", frame=start)
        obj.keyframe_insert(data_path="hide_render", frame=start)

        obj.location = orig
        obj.keyframe_insert(data_path="location", frame=end)

        if obj.animation_data and obj.animation_data.action:
            for fc in obj.animation_data.action.fcurves:
                hide = fc.data_path.startswith("hide_")
                for kf in fc.keyframe_points:
                    if hide:
                        kf.interpolation = 'CONSTANT'
                    else:
                        kf.interpolation = 'BEZIER'
                        kf.easing = 'EASE_OUT'

    scene.frame_end = max_end + 15
    log(f"[animate] assembly={scene.frame_end} frames (base={base.name}, parts={len(schedule) + 1})")
    return scene.frame_end


# ---------------------------------------------------------------- 材質
def wood_material(name, dark, base, light, spec=0.22, rough=0.52):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links.new

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (620, 0)

    coord = nt.nodes.new("ShaderNodeTexCoord")
    coord.location = (-1200, 0)

    # 座標沿車身長度壓縮 -> 雜訊被拉成細長木紋，任何朝向的板面都看得到紋路
    stretch = nt.nodes.new("ShaderNodeVectorMath")
    stretch.operation = 'MULTIPLY'
    stretch.location = (-1000, 0)
    stretch.inputs[1].default_value = (0.16, 1.6, 1.6)

    warp = nt.nodes.new("ShaderNodeTexNoise")
    warp.location = (-1000, 260)
    warp.inputs["Scale"].default_value = 14.0
    warp.inputs["Detail"].default_value = 5.0
    warp.inputs["Roughness"].default_value = 0.5

    warp_scale = nt.nodes.new("ShaderNodeVectorMath")
    warp_scale.operation = 'SCALE'
    warp_scale.location = (-800, 260)
    warp_scale.inputs["Scale"].default_value = 0.012

    warped = nt.nodes.new("ShaderNodeVectorMath")
    warped.operation = 'ADD'
    warped.location = (-620, 120)

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.location = (-420, 220)
    grain.inputs["Scale"].default_value = 70.0
    grain.inputs["Detail"].default_value = 6.0
    grain.inputs["Roughness"].default_value = 0.55
    grain.inputs["Distortion"].default_value = 0.35

    rings = nt.nodes.new("ShaderNodeValToRGB")
    rings.location = (-180, 240)
    els = rings.color_ramp.elements
    els[0].position = 0.0
    els[0].color = (*dark, 1)
    els[1].position = 0.34
    els[1].color = (*dark, 1)
    e2 = els.new(0.46)
    e2.color = (*base, 1)
    e3 = els.new(0.62)
    e3.color = (*light, 1)
    e4 = els.new(0.74)
    e4.color = (*base, 1)
    e5 = els.new(0.88)
    e5.color = (*dark, 1)

    fiber = nt.nodes.new("ShaderNodeTexNoise")
    fiber.location = (-420, -180)
    fiber.inputs["Scale"].default_value = 140.0
    fiber.inputs["Detail"].default_value = 4.0
    fiber.inputs["Roughness"].default_value = 0.5

    fiber_ramp = nt.nodes.new("ShaderNodeValToRGB")
    fiber_ramp.location = (-180, -180)
    fels = fiber_ramp.color_ramp.elements
    fels[0].position = 0.30
    fels[0].color = (0.80, 0.80, 0.80, 1)
    fels[1].position = 0.70
    fels[1].color = (1.0, 1.0, 1.0, 1)

    rand = nt.nodes.new("ShaderNodeObjectInfo")
    rand.location = (-420, -440)
    tint = nt.nodes.new("ShaderNodeMapRange")
    tint.location = (-180, -440)
    tint.inputs["From Min"].default_value = 0.0
    tint.inputs["From Max"].default_value = 1.0
    tint.inputs["To Min"].default_value = 0.80
    tint.inputs["To Max"].default_value = 1.05

    tint_rgb = nt.nodes.new("ShaderNodeCombineColor")
    tint_rgb.location = (20, -440)

    base_mix = nt.nodes.new("ShaderNodeMix")
    base_mix.data_type = 'RGBA'
    base_mix.blend_type = 'MULTIPLY'
    base_mix.location = (220, 160)
    base_mix.inputs[0].default_value = 1.0

    fiber_mix = nt.nodes.new("ShaderNodeMix")
    fiber_mix.data_type = 'RGBA'
    fiber_mix.blend_type = 'MULTIPLY'
    fiber_mix.location = (400, 60)
    fiber_mix.inputs[0].default_value = 0.5

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (420, -260)
    bump.inputs["Strength"].default_value = 0.02
    bump.inputs["Distance"].default_value = 0.00005

    L(coord.outputs["Object"], stretch.inputs[0])
    L(stretch.outputs["Vector"], warp.inputs["Vector"])
    L(stretch.outputs["Vector"], warped.inputs[0])
    L(warp.outputs["Fac"], warp_scale.inputs["Vector"])
    L(warp_scale.outputs["Vector"], warped.inputs[1])
    L(warped.outputs["Vector"], grain.inputs["Vector"])
    L(grain.outputs["Fac"], rings.inputs["Fac"])
    L(fiber.outputs["Fac"], fiber_ramp.inputs["Fac"])
    L(rand.outputs["Random"], tint.inputs["Value"])
    L(tint.outputs["Result"], tint_rgb.inputs[0])
    L(tint.outputs["Result"], tint_rgb.inputs[1])
    L(tint.outputs["Result"], tint_rgb.inputs[2])
    L(rings.outputs["Color"], base_mix.inputs[6])
    L(tint_rgb.outputs["Color"], base_mix.inputs[7])
    L(base_mix.outputs[2], fiber_mix.inputs[6])
    L(fiber_ramp.outputs["Color"], fiber_mix.inputs[7])
    L(fiber_mix.outputs[2], bsdf.inputs["Base Color"])
    L(grain.outputs["Fac"], bump.inputs["Height"])
    L(bump.outputs["Normal"], bsdf.inputs["Normal"])
    L(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Coat Weight"].default_value = 0.04
    bsdf.inputs["Coat Roughness"].default_value = 0.35
    bsdf.inputs["Specular IOR Level"].default_value = spec
    return mat


def apply_material(objs, key):
    if key == "original":
        log("[material] 保留模型原始材質")
        return
    if key not in WOODS:
        raise ValueError(f"未知的材質: {key}")
    label, dark, base, light, spec, rough = WOODS[key]
    mat = wood_material(f"Wood_{key}", dark, base, light, spec, rough)
    for obj in objs:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    log(f"[material] {label}")


# ---------------------------------------------------------------- 轉台 / 相機 / 燈光
ANGLE_VIEWS = {
    "front": (mathutils.Vector((1.0, 0.0, 0.32)), 2.25, 50),
    "back":  (mathutils.Vector((-1.0, 0.0, 0.32)), 2.25, 50),
    "side":  (mathutils.Vector((0.0, -1.0, 0.28)), 2.25, 50),
    "top":   (mathutils.Vector((0.12, -0.32, 1.0)), 2.25, 50),
}

STILL_VIEWS = [
    ("front", mathutils.Vector((1.0, 0.0, 0.22)), 50),
    ("back",  mathutils.Vector((-1.0, 0.0, 0.22)), 50),
    ("side",  mathutils.Vector((0.0, -1.0, 0.18)), 50),
    ("top",   mathutils.Vector((0.0, -0.05, 1.0)), 50),
    ("3d",    mathutils.Vector((0.90, -1.00, 0.48)), 55),
]


def select_closeup_clusters_blender(schedule, mn, mx, n_closeups):
    """Select N spatially distributed hero sub-assembly clusters for snap-in close-ups."""
    if n_closeups <= 0 or not schedule:
        return []
    center = (mn + mx) * 0.5
    size = max((mx - mn).x, (mx - mn).y, (mx - mn).z)
    axis_idx = 0 if (mx - mn).x >= (mx - mn).y else 1
    items = []
    for obj, _, s_f, e_f in schedule:
        c = obj_center(obj)
        sz = obj_size(obj)
        items.append((obj, c, sz, s_f, e_f))
    items.sort(key=lambda it: it[1][axis_idx], reverse=True)

    count = len(items)
    n_bins = min(n_closeups, count)
    clusters = []
    for b in range(n_bins):
        lo = (b * count) // n_bins
        hi = ((b + 1) * count) // n_bins
        cands = items[lo:hi]
        anchor = max(cands, key=lambda it: it[2].x * it[2].y + it[2].y * it[2].z + it[2].x * it[2].z)
        neighbors = sorted(
            [it for it in items if it[0] is not anchor[0] and abs(it[4] - anchor[4]) <= 30],
            key=lambda it: (it[1] - anchor[1]).length,
        )[:3]
        group = [anchor] + neighbors
        g_mn = mathutils.Vector((
            min(it[1].x - it[2].x * 0.5 for it in group),
            min(it[1].y - it[2].y * 0.5 for it in group),
            min(it[1].z - it[2].z * 0.5 for it in group),
        ))
        g_mx = mathutils.Vector((
            max(it[1].x + it[2].x * 0.5 for it in group),
            max(it[1].y + it[2].y * 0.5 for it in group),
            max(it[1].z + it[2].z * 0.5 for it in group),
        ))
        c_center = (g_mn + g_mx) * 0.5
        c_size = max((g_mx - g_mn).x, (g_mx - g_mn).y, (g_mx - g_mn).z, size * 0.28)
        min_s = min(it[3] for it in group)
        max_e = max(it[4] for it in group)
        f_start = max(1, min_s - 6)
        f_end = min(f_start + 107, max(f_start + 71, max_e + 18))

        out_xy = mathutils.Vector((c_center.x - center.x, c_center.y - center.y, 0.0))
        if out_xy.length < size * 0.08:
            out_xy = mathutils.Vector((0.75, -1.0, 0.0)).normalized()
        else:
            out_xy.normalize()
            if out_xy.y > 0.35:
                out_xy = (out_xy * 0.75 + mathutils.Vector((0.35, -0.55, 0.0))).normalized()
        base_dir = mathutils.Vector((out_xy.x, out_xy.y, 0.44)).normalized()
        clusters.append({
            "target": c_center,
            "c_size": c_size,
            "f_start": int(f_start),
            "f_end": int(f_end),
            "base_dir": base_dir,
        })

    while len(clusters) < n_closeups:
        clusters.append(clusters[len(clusters) % len(clusters)])
    return clusters[:n_closeups]


def apply_turntable_keyframes(tt, assembly_end, speed, view_mode="full", closeup_info=None):
    """Configure turntable animation keys and frame range for the active view mode."""
    scene = bpy.context.scene
    if tt.animation_data:
        tt.animation_data_clear()

    if view_mode == "full":
        deg_per_frame = speed / FPS
        spin_frames = int(round(360.0 / deg_per_frame))
        end = assembly_end + spin_frames + 30
        scene.frame_start = 1
        scene.frame_end = end
        tt.rotation_euler = (0, 0, 0)
        tt.keyframe_insert(data_path="rotation_euler", frame=1)
        tt.rotation_euler = (0, 0, math.radians(deg_per_frame * (end - 1)))
        tt.keyframe_insert(data_path="rotation_euler", frame=end)
        for fc in tt.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
        log(f"[turntable] {speed:.1f} deg/s, total={end} frames ({(end - 1) / FPS:.1f}s)")
    elif view_mode in ("closeup", "macro"):
        if view_mode == "closeup" and closeup_info is not None:
            scene.frame_start = closeup_info["f_start"]
            end = closeup_info["f_end"]
        else:
            scene.frame_start = assembly_end
            end = assembly_end + 107
        scene.frame_end = end
        tt.rotation_euler = (0, 0, 0)
        tt.keyframe_insert(data_path="rotation_euler", frame=scene.frame_start)
        log(f"[turntable] view={view_mode} frames={scene.frame_start}..{end}")
    else:
        scene.frame_start = 1
        end = assembly_end + 30
        scene.frame_end = end
        span = max(1, assembly_end - 1)
        sway_keys = [
            (1, 0.0),
            (1 + int(round(span * 0.25)), 45.0),
            (1 + int(round(span * 0.50)), 0.0),
            (1 + int(round(span * 0.75)), -45.0),
            (assembly_end, 0.0),
            (end, 0.0),
        ]
        for f_idx, deg in sway_keys:
            tt.rotation_euler = (0, 0, math.radians(deg))
            tt.keyframe_insert(data_path="rotation_euler", frame=f_idx)
        for fc in tt.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'
                kp.handle_left_type = 'AUTO_CLAMPED'
                kp.handle_right_type = 'AUTO_CLAMPED'
        log(f"[turntable] view={view_mode} +-45 deg sway, total={end} frames ({(end - 1) / FPS:.1f}s)")
    return end


def build_turntable(objs, center, assembly_end, speed, view_mode="full"):
    scene = bpy.context.scene
    tt = bpy.data.objects.new("Turntable", None)
    scene.collection.objects.link(tt)
    tt.location = (center.x, center.y, 0.0)
    tt.empty_display_size = 0.02

    for obj in objs:
        world = obj.matrix_world.copy()
        obj.parent = tt
        obj.matrix_parent_inverse = tt.matrix_world.inverted()
        obj.matrix_world = world

    end = apply_turntable_keyframes(tt, assembly_end, speed, view_mode=view_mode)
    return tt, end


def fit_camera_distance_blender(center, d_norm, base_dist, lens, res_x, res_y, mn, mx, max_ndc=0.82, angle_list=None):
    """Adjust camera distance so the rotating bounding box stays within [-max_ndc, max_ndc]."""
    corners = [
        mathutils.Vector((x, y, z))
        for x in (mn.x, mx.x)
        for y in (mn.y, mx.y)
        for z in (mn.z, mx.z)
    ]
    half_w = 18.0
    half_h = 18.0 * (float(res_y) / float(res_x))
    tan_x = half_w / float(lens)
    tan_y = half_h / float(lens)
    if angle_list is None:
        angle_list = [2.0 * math.pi * step / 72.0 for step in range(72)]

    dist = base_dist
    up_world = mathutils.Vector((0.0, 0.0, 1.0))
    for _ in range(4):
        eye = center + d_norm * dist
        fwd = (center - eye).normalized()
        right = fwd.cross(up_world).normalized()
        up = right.cross(fwd).normalized()

        worst = 0.0
        for ang in angle_list:
            rot = mathutils.Matrix.Rotation(ang, 3, 'Z')
            for c in corners:
                rel_xy = mathutils.Vector((c.x - center.x, c.y - center.y, 0.0))
                rot_xy = rot @ rel_xy
                p = mathutils.Vector((center.x + rot_xy.x, center.y + rot_xy.y, c.z))
                v = p - eye
                z_cam = v.dot(fwd)
                if z_cam <= 1e-5:
                    worst = 2.0
                    continue
                x_ndc = abs(v.dot(right)) / (z_cam * tan_x)
                y_ndc = abs(v.dot(up)) / (z_cam * tan_y)
                worst = max(worst, x_ndc, y_ndc)
        if worst <= max_ndc:
            break
        dist *= (worst / max_ndc) * 1.02
    return dist


def build_cameras(center, size, mn, mx, res, view_mode="full", closeup_info=None, assembly_end=1):
    scene = bpy.context.scene
    scene.timeline_markers.clear()
    for ob in list(scene.objects):
        if ob.type == 'CAMERA':
            bpy.data.objects.remove(ob, do_unlink=True)

    target = bpy.data.objects.get("CameraTarget")
    if target is None:
        target = bpy.data.objects.new("CameraTarget", None)
        scene.collection.objects.link(target)
    if target.animation_data:
        target.animation_data_clear()
    target.location = center

    res_x, res_y = int(res[0]), int(res[1])
    is_portrait = res_x < res_y
    dist_scale = 1.08 if is_portrait else 1.0

    if view_mode in ("closeup", "macro"):
        cd = bpy.data.cameras.new(f"Cam_{view_mode}")
        cd.lens = 65
        if is_portrait:
            cd.sensor_fit = 'HORIZONTAL'
        ob = bpy.data.objects.new(f"Cam_{view_mode}", cd)
        scene.collection.objects.link(ob)
        trk = ob.constraints.new('TRACK_TO')
        trk.target = target
        trk.track_axis = 'TRACK_NEGATIVE_Z'
        trk.up_axis = 'UP_Y'

        if view_mode == "closeup" and closeup_info is not None:
            f0, f1 = closeup_info["f_start"], closeup_info["f_end"]
            target.location = closeup_info["target"]
            bd = closeup_info["base_dir"]
            for step in range(9):
                u = step / 8.0
                f_idx = int(round(f0 + (f1 - f0) * u))
                yaw = math.radians(-10.0 + 20.0 * u)
                rot = mathutils.Matrix.Rotation(yaw, 3, 'Z')
                rdir = (rot @ bd).normalized()
                d_mult = (1.18 - 0.24 * (1.0 - (1.0 - u) ** 3)) * (1.16 if is_portrait else 1.0)
                ob.location = closeup_info["target"] + rdir * (closeup_info["c_size"] * 2.10 * d_mult)
                ob.keyframe_insert(data_path="location", frame=f_idx)
        else:
            f0, f1 = assembly_end, assembly_end + 107
            macro_scale = 1.18 if is_portrait else 0.92
            for step in range(9):
                u = step / 8.0
                e = 0.5 - 0.5 * math.cos(math.pi * u)
                f_idx = int(round(f0 + (f1 - f0) * u))
                tgt = center + mathutils.Vector(((0.26 - 0.52 * e) * size, 0.0, (0.02 + 0.03 * e) * size))
                target.location = tgt
                target.keyframe_insert(data_path="location", frame=f_idx)
                odir = mathutils.Vector((0.55 - 0.85 * e, -0.85 - 0.05 * e, 0.30 + 0.14 * e)).normalized()
                ob.location = tgt + odir * (size * 1.15 * macro_scale)
                ob.keyframe_insert(data_path="location", frame=f_idx)

        scene.camera = ob
        log(f"[cameras] view={view_mode} mode={'portrait' if is_portrait else 'landscape'}")
        return

    if view_mode == "full":
        shots = [
            ("Cam_Establish", 1,   mathutils.Vector((0.90, -1.00, 0.48)), 2.35, 55),
            ("Cam_Low",       175, mathutils.Vector((0.60, -0.95, 0.14)), 2.00, 42),
            ("Cam_High",      330, mathutils.Vector((-0.85, -0.80, 0.75)), 2.30, 60),
            ("Cam_Final",     470, mathutils.Vector((0.95, -1.00, 0.30)), 2.15, 55),
        ]
        angle_list = [2.0 * math.pi * step / 72.0 for step in range(72)]
    else:
        if view_mode not in ANGLE_VIEWS:
            raise ValueError(f"Unknown view mode: {view_mode}")
        direction, dist, lens = ANGLE_VIEWS[view_mode]
        shots = [(f"Cam_{view_mode}", 1, direction, dist, lens)]
        angle_list = [math.radians(-45.0 + 90.0 * i / 36.0) for i in range(37)]

    first = None
    for name, start, direction, dist, lens in shots:
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        if is_portrait:
            cd.sensor_fit = 'HORIZONTAL'
        ob = bpy.data.objects.new(name, cd)
        scene.collection.objects.link(ob)
        d_norm = direction.normalized()
        safe_dist = fit_camera_distance_blender(
            center, d_norm, size * dist * dist_scale, lens, res_x, res_y, mn, mx, angle_list=angle_list,
        )
        ob.location = center + d_norm * safe_dist
        trk = ob.constraints.new('TRACK_TO')
        trk.target = target
        trk.track_axis = 'TRACK_NEGATIVE_Z'
        trk.up_axis = 'UP_Y'
        m = scene.timeline_markers.new(name, frame=start)
        m.camera = ob
        first = first or ob
    scene.camera = first
    mode_label = "portrait" if is_portrait else "landscape"
    log(f"[cameras] view={view_mode} mode={mode_label} dist_scale={dist_scale:.2f}")


def build_set(center, size, mn):
    scene = bpy.context.scene

    def area(name, offset, energy, size_m, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy = energy
        ld.size = size_m
        ld.color = color
        ob = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(ob)
        ob.location = center + mathutils.Vector(offset) * size
        trk = ob.constraints.new('TRACK_TO')
        trk.target = bpy.data.objects["CameraTarget"]
        trk.track_axis = 'TRACK_NEGATIVE_Z'
        trk.up_axis = 'UP_Y'

    area("Key",  (1.05, -1.30, 1.70), 18, size * 0.9, (1.0, 0.94, 0.86))
    area("Fill", (-1.70, -1.00, 0.55), 0.6, size * 2.4, (0.72, 0.80, 1.0))
    area("Rim",  (-1.05, 1.50, 1.05), 20, size * 1.1, (1.0, 0.90, 0.76))
    area("Rim2", (1.35, 1.30, 0.70), 14, size * 1.1, (0.82, 0.88, 1.0))
    area("Top",  (0.10, 0.05, 2.20), 3, size * 1.8)

    world = bpy.data.worlds.new("BlackStudio")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND')
    bg.inputs[0].default_value = (0, 0, 0, 1)
    bg.inputs[1].default_value = 1.0
    scene.world = world

    floor_mat = bpy.data.materials.new("FloorBlack")
    floor_mat.use_nodes = True
    bsdf = next(n for n in floor_mat.node_tree.nodes if n.type == 'PRINCIPLED_BSDF'
                or n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = (0.0025, 0.0025, 0.003, 1)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Specular IOR Level"].default_value = 0.0

    bpy.ops.mesh.primitive_plane_add(size=size * 40,
                                     location=(center.x, center.y, mn.z - 0.0002))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.data.materials.append(floor_mat)


def setup_render(res, samples):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE_NEXT'
    scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'


# ---------------------------------------------------------------- 主流程
def main():
    p = read_params()
    model = os.path.abspath(p["model"])
    out_dir = os.path.abspath(p["out_dir"])
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(model))[0]

    log(f"[model] {model}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_model(model)
    parts = flatten_and_bake()
    log(f"[model] 匯入 {len(parts)} 個零件")

    parts = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    mn, mx = orient(parts, p["front_axis"], p["ground_face"])
    center = (mn + mx) * 0.5
    size = max((mx - mn).x, (mx - mn).y, (mx - mn).z)

    base, schedule = build_plan(parts, center, size, p["fly_mult"], int(p["stagger"]), int(p["frames_per_part"]))
    assembly_end = animate(base, schedule)

    jobs = p.get("jobs") or [p]
    max_closeups = max(
        (int(j.get("cluster_idx", -1)) + 1 for j in jobs if str(j.get("view", "")).lower() == "closeup"),
        default=0,
    )
    closeup_clusters = select_closeup_clusters_blender(schedule, mn, mx, max_closeups)

    first_job = jobs[0]
    first_view = str(first_job.get("view", "full")).lower()
    first_res = first_job["resolution"]
    first_cl = closeup_clusters[int(first_job.get("cluster_idx", 0))] if first_view == "closeup" else None
    tt, end = build_turntable(parts, center, assembly_end, float(p["turntable_speed"]), view_mode=first_view)
    if first_view in ("closeup", "macro"):
        end = apply_turntable_keyframes(tt, assembly_end, float(p["turntable_speed"]), view_mode=first_view, closeup_info=first_cl)
    build_cameras(center, size, mn, mx, first_res, view_mode=first_view, closeup_info=first_cl, assembly_end=assembly_end)
    build_set(center, size, mn)
    setup_render(first_res, int(p["samples"]))

    if p.get("swatch"):
        scene = bpy.context.scene
        scene.frame_set(min(650, end))
        for key in ["original"] + list(WOODS.keys()):
            apply_material(parts, key)
            scene.render.filepath = os.path.join(out_dir, f"preview_{key}.png")
            bpy.ops.render.render(write_still=True)
            log(f"[preview] {scene.render.filepath}")

    apply_material(parts, p["material"])

    blend_path = os.path.join(out_dir, f"{stem}_scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    log(f"[blend] {blend_path}")

    if p["render"]:
        scene = bpy.context.scene
        scene.render.image_settings.file_format = 'FFMPEG'
        scene.render.ffmpeg.format = 'MPEG4'
        scene.render.ffmpeg.codec = 'H264'
        scene.render.ffmpeg.constant_rate_factor = 'HIGH'
        scene.render.ffmpeg.ffmpeg_preset = 'GOOD'
        for idx, job in enumerate(jobs):
            view_mode = str(job.get("view", "full")).lower()
            res = job["resolution"]
            cl = closeup_clusters[int(job.get("cluster_idx", 0))] if view_mode == "closeup" else None
            if idx > 0:
                end = apply_turntable_keyframes(tt, assembly_end, float(p["turntable_speed"]), view_mode=view_mode, closeup_info=cl)
                build_cameras(center, size, mn, mx, res, view_mode=view_mode, closeup_info=cl, assembly_end=assembly_end)
                setup_render(res, int(p["samples"]))
                scene.render.image_settings.file_format = 'FFMPEG'
            out_name = job.get("output_filename") or f"{stem}_{view_mode}.mp4"
            n_frames = end - scene.frame_start + 1
            log(f"[job] {idx + 1}/{len(jobs)} {view_mode} {res[0]}x{res[1]} -> {out_name}")
            log(f"[total] {n_frames} frames")
            scene.render.filepath = os.path.join(out_dir, out_name)
            bpy.ops.render.render(animation=True)
            log(f"[video] {scene.render.filepath}")

        still_requests = list(p.get("still_requests") or [])
        if p.get("stills") and not still_requests:
            seen_o = set()
            for j in jobs:
                rw, rh = int(j["resolution"][0]), int(j["resolution"][1])
                ok = str(j.get("orientation") or ("portrait" if rw < rh else "landscape"))
                if ok not in seen_o:
                    seen_o.add(ok)
                    still_requests.append((ok, rw, rh))

        if still_requests:
            if tt.animation_data:
                tt.animation_data_clear()
            tt.rotation_euler = (0, 0, 0)
            scene.frame_start = 1
            scene.frame_end = assembly_end
            scene.frame_set(assembly_end)
            for okey, sw, sh in still_requests:
                setup_render([sw, sh], int(p["samples"]))
                scene.render.image_settings.file_format = 'PNG'
                is_p = sw < sh
                d_scale = 1.08 if is_p else 1.0
                for sname, sdir, slens in STILL_VIEWS:
                    scene.timeline_markers.clear()
                    for ob in list(scene.objects):
                        if ob.type == 'CAMERA':
                            bpy.data.objects.remove(ob, do_unlink=True)
                    cd = bpy.data.cameras.new(f"Still_{sname}")
                    cd.lens = slens
                    if is_p:
                        cd.sensor_fit = 'HORIZONTAL'
                    ob = bpy.data.objects.new(f"Still_{sname}", cd)
                    scene.collection.objects.link(ob)
                    dn = sdir.normalized()
                    sd = fit_camera_distance_blender(
                        center, dn, size * 2.25 * d_scale, slens, sw, sh, mn, mx, angle_list=[0.0],
                    )
                    ob.location = center + dn * sd
                    trk = ob.constraints.new('TRACK_TO')
                    trk.target = bpy.data.objects["CameraTarget"]
                    trk.track_axis = 'TRACK_NEGATIVE_Z'
                    trk.up_axis = 'UP_Y'
                    scene.camera = ob
                    scene.render.filepath = os.path.join(out_dir, f"{stem}_{sname}_{okey}.png")
                    bpy.ops.render.render(write_still=True)
                    log(f"[still] {scene.render.filepath}")
    log("[done]")


main()
