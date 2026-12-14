# SnapAssemble (瞬組動畫)

**Turn any multi-part 3D model into a beat-synced assembly video in seconds — directly on your GPU, no Blender required.**

[English](README.md) | [繁體中文](README.zh-TW.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![OpenGL 3.3](https://img.shields.io/badge/Renderer-ModernGL%20%2F%20OpenGL%203.3-5586A4.svg)](https://github.com/moderngl/moderngl)

---

## Showcase

| Desktop GUI & 3D Part Picker | Beat-Synced Short Output (GPU Direct) |
| :---: | :---: |
| ![SnapAssemble Desktop UI](docs/media/ui_preview.png) | <img src="docs/media/demo.gif" width="260" alt="SnapAssemble GPU Short Demo" /> |

> **Full Video with Wooden ASMR Audio**: [Download / Watch `SnapAssemble_demo_short.mp4` (540×960, 30fps, rendered in 4.94s on RTX 4060)](https://github.com/whyren0324/SnapAssemble/releases/download/v0.1.0/SnapAssemble_demo_short.mp4)

---

## Why SnapAssemble?

Traditional 3D assembly animations require opening heavy DCC tools like Blender and waiting 30+ minutes for offline rendering. **SnapAssemble** replaces that bottleneck with a dedicated **OpenGL 3.3 Core + FFmpeg NVENC** pipeline that renders complete 1080p/720p assembly videos directly on your GPU (~100x faster than Blender EEVEE), complete with music beat synchronization and procedural wooden ASMR sound effects.

- **Zero-Blender Workflow**: Launches straight from a lightweight Python desktop GUI or headless CLI — no Blender installation needed.
- **Direct GPU Rendering & Encoding**: Uses ModernGL (MSAA, 2048×2048 shadow mapping, HDR→LDR tone mapping) and double-buffered PBO readback piped directly into `h264_nvenc` (with automatic `libx264` CPU fallback).
- **Beat-Synced Shorts Director**: Automatically detects BPM and musical drops via FFmpeg + SciPy, pairs symmetric parts, and picks 3 dynamic camera/animation tricks per render (`snap_bounce`, `bullet_time`, `beat_closeup`, `xray_flash`, `wheel_spin_stamp`).
- **Procedural Wooden ASMR SFX**: Synthesizes drop booms, pitch-ascending wooden snap hits on every part lock-in, and rolling wheel audio mixed cleanly with your background track.
- **Interactive 3D Part Picker**: Orbit your model in the built-in 3D preview, align front/ground axes, and click parts (with symmetric twin auto-pairing) to tag `body`, `wheel_rubber`, `wheel_wood`, or `hero` roles saved in a sidecar `.car_meta.json`.

---

## Supported Formats & Presets

| Category | Options |
| --- | --- |
| **3D Models (GPU Engine)** | `.glb`, `.gltf`, `.obj`, `.stl`, `.ply` *(auto-splits single merged meshes into loose parts when separable)* |
| **3D Models (Optional Blender Mode)** | Also supports `.fbx` |
| **Audio Tracks** | `.mp3`, `.wav`, `.m4a`, `.flac`, `.aac`, `.ogg` |
| **Materials** | `light_wood` (Maple), `oak`, `walnut`, `black_oak`, `birch`, or `original` (keeps model textures/vertex colors) |
| **Studio Themes** | `warm_light` (minimalist warm tabletop), `dark` (dark studio) |
| **Output Orientations** | Portrait `9:16`, Landscape `16:9`, or Both simultaneously + optional 5-angle PNG stills |
| **Output Modes** | **Beat-Synced Short** (15–35s) or **Classic Multi-View** (`full`, `front`, `back`, `side`, `top`, closeups, macro sweep) |

---

## Quick Start

### Requirements

- **OS**: Windows 10/11 (recommended for GUI launcher & NVENC; Python 3.12+)
- **GPU**: OpenGL 3.3+ compatible GPU (NVIDIA GPU recommended for `h264_nvenc` hardware encoding; falls back to `libx264` on CPU automatically)
- **Dependencies**: Installed via `requirements.txt` (`numpy`, `scipy`, `trimesh`, `DracoPy`, `moderngl`, `imageio-ffmpeg`, `pillow`)

### 1. Clone & Install

```powershell
git clone https://github.com/whyren0324/SnapAssemble.git
cd SnapAssemble
pip install -r requirements.txt
```

### 2. Launch the Desktop GUI

Run via Python:

```powershell
python assembly_app.pyw
```

Or on Windows, double-click **`啟動組裝動畫.bat`** (automatically checks/installs dependencies and launches the app).

### 3. Basic GUI Workflow

1. **Select a 3D Model**: Load a multi-part `.glb`, `.gltf`, `.obj`, `.stl`, or `.ply` file.
2. **Align Orientation**: Use the interactive 3D preview and **↻ Rotate Front 90°** button (with the red `FRONT` arrow) to set `front_axis` and `ground_face`.
3. **Tag Part Roles (Optional)**: Click parts in the 3D preview (or click **Auto-Detect Wheels**) to mark rubber tires, wooden wheels, or hero parts.
4. **Pick Mode & Style**: Choose **Beat-Synced Short** or **Classic**, select material/theme, attach a `.mp3`/`.wav` track, and choose `9:16` / `16:9` / Both.
5. **Generate**: Click **▶ 產生動畫** (Generate) to render directly on GPU and export the `.mp4`.

---

## Headless CLI Usage

You can automate renders without opening the GUI by passing a JSON config to `gpu_assembly.py`:

```powershell
python gpu_assembly.py params.json
```

Example `params.json`:

```json
{
  "model": "./models/sample.glb",
  "front_axis": "+X",
  "ground_face": "-Z",
  "material": "oak",
  "studio_theme": "warm_light",
  "out_dir": "./out",
  "samples": 8,
  "turntable_speed": 18.0,
  "audio_path": "./music/track.mp3",
  "short_duration": 22,
  "brand_text": "SnapAssemble Studio",
  "car_name": "Demo Model",
  "stills": false,
  "jobs": [
    {
      "view": "short",
      "orientation": "portrait",
      "resolution": [1080, 1920],
      "output_filename": "sample_short_portrait.mp4"
    }
  ]
}
```

---

## Optional: Blender `.blend` Export

SnapAssemble **does not require Blender** for standard video rendering. However, if you want an editable `.blend` scene file (with studio lights, turntable, and keyframed parts) for manual post-production:

1. Install **Blender 4.0–4.5** on Windows.
2. Switch the Render Engine dropdown in the GUI to **Blender EEVEE**, or run headless:

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b --factory-startup --python blender_assembly.py -- params.json
```

*(Note: Beat-Synced Short mode is exclusive to the GPU engine.)*

---

## Project Structure

| File | Responsibility |
| --- | --- |
| `assembly_app.pyw` | Tkinter desktop GUI, parameter management, and live progress/log streaming |
| `gpu_assembly.py` | OpenGL 3.3 Core (ModernGL) real-time renderer, wood/PBR shaders, and FFmpeg video pipeline |
| `short_director.py` | Beat-synced Short choreography, geometric wheel detection, 5-pick-3 tricks, and HUD overlays |
| `audio_beats.py` | BPM/drop detection (FFmpeg + SciPy) and procedural wooden ASMR sound effect synthesizer |
| `preview_picker.py` | Offscreen 3D preview renderer, pixel-ID part picking, and `.car_meta.json` persistence |
| `blender_assembly.py` | Optional Blender 4.x EEVEE backend for generating editable `.blend` scenes |
| `啟動組裝動畫.bat` | Windows one-click launcher with automatic dependency check |

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 [whyren0324](https://github.com/whyren0324).
