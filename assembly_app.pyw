"""組裝動畫產生器 — 圖形介面

流程：選模型 -> 指定車頭方向 / 貼地面 / 材質 / 算圖引擎 / 規格方向 -> 按「產生動畫」
支援：
1. GPU 即時引擎（ModernGL + FFmpeg NVENC，約 100x 加速）
2. Blender EEVEE 背景算圖（可產出 .blend 供後續精修）
3. 橫向 (16:9)、縱向 (9:16)、或同時輸出兩種規格

執行：  python assembly_app.pyw      （或雙擊 啟動組裝動畫.bat）
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from PIL import ImageTk

import preview_picker
import short_director


def get_resource_path(filename: str) -> Path:
    """Resolve resource path for both source execution and PyInstaller bundles."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / filename


BLENDER_SCRIPT = get_resource_path("blender_assembly.py")
GPU_SCRIPT = get_resource_path("gpu_assembly.py")

BLENDER_CANDIDATES = [
    r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
]

FRONT_CHOICES = [
    ("+X", "+X（模型右方是車頭）"),
    ("-X", "-X（模型左方是車頭）"),
    ("+Y", "+Y（模型後方是車頭）"),
    ("-Y", "-Y（模型前方是車頭）"),
    ("+Z", "+Z（模型上方是車頭）"),
    ("-Z", "-Z（模型下方是車頭）"),
]

GROUND_CHOICES = [
    ("-Z", "-Z 底面朝下（一般 3D 模型）"),
    ("-Y", "-Y 底面朝下（glTF 原始 Y-up 模型）"),
    ("+Z", "+Z 頂面朝下"),
    ("+Y", "+Y 頂面朝下"),
    ("-X", "-X 左側面朝下"),
    ("+X", "+X 右側面朝下"),
]

MATERIAL_CHOICES = [
    ("light_wood", "淺色木紋（楓木白）"),
    ("oak", "原色橡木"),
    ("walnut", "深色胡桃"),
    ("black_oak", "黑色橡木"),
    ("birch", "白色樺木"),
    ("original", "保留模型本身的顏色"),
]

ENGINE_CHOICES = [
    ("gpu", "GPU 即時引擎（極速 ~100x）"),
    ("blender", "Blender EEVEE（高品質 / 產出 .blend）"),
]

RES_BASE_CHOICES = [(1920, 1080), (1280, 720), (960, 540)]
VIEW_MODES = ["full", "front", "back", "side", "top"]
ORIENTATION_CHOICES = [
    ("landscape", "橫向 (16:9)"),
    ("portrait", "縱向 (9:16)"),
    ("both", "同時輸出（橫向 + 縱向）"),
]

THEME_CHOICES = [
    ("warm_light", "暖白極簡桌面（推薦 Short）"),
    ("dark", "深黑棚拍"),
]

OUTPUT_MODE_CHOICES = [
    ("short", "音樂卡點 Short（20-30s 爆款結構＋隨機 3 招）"),
    ("classic", "傳統組裝全集（5 視角 + 特寫 + 微距）"),
]


def format_res_choices(orientation: str) -> list[str]:
    """Return resolution dropdown strings for the selected video orientation mode."""
    if orientation == "portrait":
        return [f"{h}x{w}" for w, h in RES_BASE_CHOICES]
    if orientation == "both":
        return [f"{w}x{h} / {h}x{w}" for w, h in RES_BASE_CHOICES]
    return [f"{w}x{h}" for w, h in RES_BASE_CHOICES]


def parse_base_resolution(res_text: str, orientation: str) -> tuple[int, int]:
    """Parse (width, height) from the resolution combobox text."""
    first_part = res_text.split("/")[0].strip()
    w, h = (int(v) for v in first_part.split("x"))
    if orientation == "both" and w < h:
        return h, w
    return w, h


def find_blender() -> str:
    """Find an installed Blender executable on Windows."""
    for raw in BLENDER_CANDIDATES:
        p = Path(raw)
        if p.is_file():
            return str(p)
    base = Path(r"C:\Program Files\Blender Foundation")
    if base.is_dir():
        for entry in sorted(base.iterdir(), reverse=True):
            exe = entry / "blender.exe"
            if exe.is_file():
                return str(exe)
    return ""


class App(tk.Tk):
    """Main Tkinter desktop UI for the Assembly Animation Generator."""

    def __init__(self) -> None:
        super().__init__()
        self.title("SnapAssemble — 瞬組動畫")
        self.geometry("1260x820")
        self.minsize(1120, 720)

        self.proc: subprocess.Popen[str] | None = None
        self.stop_requested = False
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.total_frames = 0
        self.job_index = 0
        self.job_count = 1
        self.current_job_label = "full"
        self.out_dir = ""
        self.video_path = ""
        self.video_paths: list[str] = []
        self.running = False

        # Interactive 3D preview state
        self.preview_engine = preview_picker.PreviewEngine(width=440, height=380)
        self.preview_snapshot: preview_picker.PreviewSnapshot | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.part_roles: dict[str, str] = {}
        self.preview_azim = -48.0
        self.preview_elev = 24.0
        self._drag_start: tuple[int, int] | None = None
        self._drag_last: tuple[int, int] | None = None
        self._drag_moved = False

        self.var_model = tk.StringVar()
        self.var_out = tk.StringVar()
        self.var_front = tk.StringVar(value=FRONT_CHOICES[0][1])
        self.var_ground = tk.StringVar(value=GROUND_CHOICES[0][1])
        self.var_engine = tk.StringVar(value=ENGINE_CHOICES[0][1])
        self.var_material = tk.StringVar(value=MATERIAL_CHOICES[1][1])
        self.var_orientation = tk.StringVar(value="portrait")
        self.var_res = tk.StringVar(value=format_res_choices("portrait")[0])
        self.var_mode = tk.StringVar(value=OUTPUT_MODE_CHOICES[0][1])
        self.var_theme = tk.StringVar(value=THEME_CHOICES[0][1])
        self.var_audio = tk.StringVar()
        self.var_short_dur = tk.StringVar(value="22")
        self.var_brand = tk.StringVar(value="SnapAssemble Studio")
        self.var_car_name = tk.StringVar(value="Demo Model")
        self.var_sym_pair = tk.BooleanVar(value=True)
        self.var_brush = tk.StringVar(value="cycle")
        self.var_pick_info = tk.StringVar(value="載入模型後，點擊車體零件即可標記輪子或重點特徵")
        self.var_role_stats = tk.StringVar(value="尚未載入模型")
        self.var_samples = tk.StringVar(value="8")
        self.var_speed = tk.StringVar(value="18")
        self.var_closeups = tk.StringVar(value="3")
        self.var_macro = tk.BooleanVar(value=True)
        self.var_stills = tk.BooleanVar(value=False)
        self.var_auto = tk.BooleanVar(value=False)
        self.var_blender = tk.StringVar(value=find_blender())
        self.var_status = tk.StringVar(value="請選擇模型檔案")

        self.build_ui()
        self.on_engine_change()
        self.on_mode_change()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(120, self.pump_log)

    # ---------------------------------------------------------------- UI
    def build_ui(self) -> None:
        pad = {"padx": 6, "pady": 3}
        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)

        root = ttk.Frame(outer)
        root.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right_col = ttk.Frame(outer, width=468)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)

        # 1. Model
        box = ttk.LabelFrame(root, text="1. 模型檔案")
        box.pack(fill="x", padx=4, pady=4)
        ttk.Entry(box, textvariable=self.var_model).pack(side="left", fill="x", expand=True, **pad)
        ttk.Button(box, text="瀏覽…", command=self.pick_model).pack(side="left", **pad)
        ttk.Checkbutton(box, text="載入後自動開始", variable=self.var_auto).pack(side="left", **pad)

        # 2. Orientation alignment
        box2 = ttk.LabelFrame(root, text="2. 方向對齊（搭配右側紅色 FRONT 箭頭校對）")
        box2.pack(fill="x", padx=4, pady=4)
        row = ttk.Frame(box2)
        row.pack(fill="x", **pad)
        ttk.Button(row, text="↻ 車頭轉 90°", command=self.rotate_front_90).pack(side="left", padx=(0, 10))
        ttk.Label(row, text="車頭：").pack(side="left")
        self.cb_front = ttk.Combobox(
            row, textvariable=self.var_front, width=22, state="readonly",
            values=[label for _, label in FRONT_CHOICES],
        )
        self.cb_front.pack(side="left", padx=(0, 12))
        self.cb_front.bind("<<ComboboxSelected>>", lambda _e: self.on_orient_combo_change())
        ttk.Label(row, text="貼地：").pack(side="left")
        self.cb_ground = ttk.Combobox(
            row, textvariable=self.var_ground, width=24, state="readonly",
            values=[label for _, label in GROUND_CHOICES],
        )
        self.cb_ground.pack(side="left")
        self.cb_ground.bind("<<ComboboxSelected>>", lambda _e: self.on_orient_combo_change())

        # 3. Material / Engine / Output
        box3 = ttk.LabelFrame(root, text="3. 材質、算圖引擎與輸出")
        box3.pack(fill="x", padx=4, pady=4)

        row3a = ttk.Frame(box3)
        row3a.pack(fill="x", **pad)
        ttk.Label(row3a, text="算圖引擎：").pack(side="left")
        self.cb_engine = ttk.Combobox(
            row3a, textvariable=self.var_engine, width=30, state="readonly",
            values=[label for _, label in ENGINE_CHOICES],
        )
        self.cb_engine.pack(side="left", padx=(0, 14))
        self.cb_engine.bind("<<ComboboxSelected>>", self.on_engine_change)

        ttk.Label(row3a, text="車身木紋：").pack(side="left")
        ttk.Combobox(
            row3a, textvariable=self.var_material, width=22, state="readonly",
            values=[label for _, label in MATERIAL_CHOICES],
        ).pack(side="left")

        row3b = ttk.Frame(box3)
        row3b.pack(fill="x", **pad)
        ttk.Label(row3b, text="規格：").pack(side="left")
        for key, label in ORIENTATION_CHOICES:
            ttk.Radiobutton(
                row3b, text=label, value=key, variable=self.var_orientation,
                command=self.on_orientation_change,
            ).pack(side="left", padx=(0, 6))
        ttk.Label(row3b, text="解析度：").pack(side="left", padx=(4, 0))
        self.cb_res = ttk.Combobox(
            row3b, textvariable=self.var_res, width=18, state="readonly",
            values=format_res_choices(self.var_orientation.get()),
        )
        self.cb_res.pack(side="left")

        row3c = ttk.Frame(box3)
        row3c.pack(fill="x", **pad)
        self.lbl_samples = ttk.Label(row3c, text="抗鋸齒 (MSAA)：")
        self.lbl_samples.pack(side="left")
        self.cb_samples = ttk.Combobox(
            row3c, textvariable=self.var_samples, width=5, state="readonly",
            values=["4", "8", "16", "32", "64", "128"],
        )
        self.cb_samples.pack(side="left", padx=(0, 14))
        ttk.Label(row3c, text="轉台速度 °/秒：").pack(side="left")
        ttk.Spinbox(row3c, textvariable=self.var_speed, from_=4, to=90, increment=2, width=5).pack(side="left")

        row3d = ttk.Frame(box3)
        row3d.pack(fill="x", **pad)
        ttk.Label(row3d, text="特寫數：").pack(side="left")
        self.spn_closeups = ttk.Spinbox(row3d, textvariable=self.var_closeups, from_=0, to=8, increment=1, width=4)
        self.spn_closeups.pack(side="left", padx=(0, 12))
        self.chk_macro = ttk.Checkbutton(row3d, text="微距巡禮 (Macro)", variable=self.var_macro)
        self.chk_macro.pack(side="left", padx=(0, 12))
        ttk.Checkbutton(row3d, text="匯出 5 視角 PNG", variable=self.var_stills).pack(side="left")

        # 4. Short beat-sync options
        box_short = ttk.LabelFrame(root, text="4. Short 音樂卡點設定（自動抓 BPM／隨機 5 選 3 招／輪轉開走）")
        box_short.pack(fill="x", padx=4, pady=4)

        rows1 = ttk.Frame(box_short)
        rows1.pack(fill="x", **pad)
        ttk.Label(rows1, text="模式：").pack(side="left")
        self.cb_mode = ttk.Combobox(
            rows1, textvariable=self.var_mode, width=36, state="readonly",
            values=[label for _, label in OUTPUT_MODE_CHOICES],
        )
        self.cb_mode.pack(side="left", padx=(0, 10))
        self.cb_mode.bind("<<ComboboxSelected>>", self.on_mode_change)

        ttk.Label(rows1, text="背景：").pack(side="left")
        self.cb_theme = ttk.Combobox(
            rows1, textvariable=self.var_theme, width=22, state="readonly",
            values=[label for _, label in THEME_CHOICES],
        )
        self.cb_theme.pack(side="left")

        rows2 = ttk.Frame(box_short)
        rows2.pack(fill="x", **pad)
        ttk.Label(rows2, text="音樂檔 (.mp3/.wav)：").pack(side="left")
        self.ent_audio = ttk.Entry(rows2, textvariable=self.var_audio)
        self.ent_audio.pack(side="left", fill="x", expand=True)
        self.btn_audio = ttk.Button(rows2, text="瀏覽…", command=self.pick_audio)
        self.btn_audio.pack(side="left", padx=6)

        rows3 = ttk.Frame(box_short)
        rows3.pack(fill="x", **pad)
        ttk.Label(rows3, text="秒數：").pack(side="left")
        self.spn_short_dur = ttk.Spinbox(rows3, textvariable=self.var_short_dur, from_=15, to=35, increment=1, width=4)
        self.spn_short_dur.pack(side="left", padx=(0, 10))
        ttk.Label(rows3, text="浮水印：").pack(side="left")
        self.ent_brand = ttk.Entry(rows3, textvariable=self.var_brand, width=16)
        self.ent_brand.pack(side="left", padx=(0, 10))
        ttk.Label(rows3, text="車款名稱：").pack(side="left")
        self.ent_car_name = ttk.Entry(rows3, textvariable=self.var_car_name, width=18)
        self.ent_car_name.pack(side="left")

        row4 = ttk.Frame(box3)
        row4.pack(fill="x", **pad)
        ttk.Label(row4, text="輸出資料夾：").pack(side="left")
        ttk.Entry(row4, textvariable=self.var_out).pack(side="left", fill="x", expand=True)
        ttk.Button(row4, text="選擇…", command=self.pick_out).pack(side="left", padx=6)

        row5 = ttk.Frame(box3)
        row5.pack(fill="x", **pad)
        ttk.Label(row5, text="Blender 路徑：").pack(side="left")
        self.ent_blender = ttk.Entry(row5, textvariable=self.var_blender)
        self.ent_blender.pack(side="left", fill="x", expand=True)
        self.btn_blender = ttk.Button(row5, text="選擇…", command=self.pick_blender)
        self.btn_blender.pack(side="left", padx=6)

        # Actions
        row6 = ttk.Frame(root)
        row6.pack(fill="x", padx=4, pady=(8, 4))
        self.btn_run = ttk.Button(row6, text="▶  產生動畫", command=self.run)
        self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(row6, text="■  停止", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        self.btn_open = ttk.Button(row6, text="📂 開啟資料夾", command=self.open_out, state="disabled")
        self.btn_open.pack(side="left", padx=6)
        self.btn_play = ttk.Button(row6, text="🎬 播放影片", command=self.play_video, state="disabled")
        self.btn_play.pack(side="left", padx=6)
        ttk.Label(row6, textvariable=self.var_status).pack(side="right")

        self.pb = ttk.Progressbar(root, mode="determinate", maximum=100)
        self.pb.pack(fill="x", padx=6, pady=(2, 4))

        # Log output
        box4 = ttk.LabelFrame(root, text="訊息")
        box4.pack(fill="both", expand=True, padx=4, pady=4)
        self.txt = tk.Text(
            box4, height=8, wrap="none", background="#111", foreground="#c8f0c8",
            insertbackground="#c8f0c8", font=("Consolas", 9),
        )
        self.txt.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(box4, command=self.txt.yview)
        sb.pack(side="right", fill="y")
        self.txt.configure(yscrollcommand=sb.set)

        # Right Pane: Interactive 3D Preview & Part Role Picker
        box_prev = ttk.LabelFrame(right_col, text="3D 互動校對預覽（點擊零件標記／拖曳旋轉）")
        box_prev.pack(fill="both", expand=True, padx=4, pady=4)

        self.canvas_prev = tk.Canvas(
            box_prev, width=440, height=380, background="#EDE8E0",
            highlightthickness=1, highlightbackground="#C8C0B4", cursor="hand2",
        )
        self.canvas_prev.pack(padx=8, pady=(8, 4))
        self.canvas_prev.bind("<ButtonPress-1>", self._on_prev_press)
        self.canvas_prev.bind("<B1-Motion>", self._on_prev_drag)
        self.canvas_prev.bind("<ButtonRelease-1>", self._on_prev_release)
        self.canvas_prev.bind("<ButtonPress-3>", self._on_prev_rpress)
        self.canvas_prev.bind("<B3-Motion>", self._on_prev_rdrag)

        ttk.Label(box_prev, textvariable=self.var_pick_info, foreground="#222", wraplength=435).pack(anchor="w", padx=10, pady=(2, 2))
        ttk.Label(box_prev, textvariable=self.var_role_stats, foreground="#555", wraplength=435).pack(anchor="w", padx=10, pady=(0, 6))

        prev_r1 = ttk.Frame(box_prev)
        prev_r1.pack(fill="x", padx=8, pady=3)
        ttk.Button(prev_r1, text="↻ 車頭轉 90°", command=self.rotate_front_90).pack(side="left", padx=(0, 6))
        ttk.Button(prev_r1, text="重設視角", command=self.reset_preview_camera).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(prev_r1, text="對稱雙邊同步選取", variable=self.var_sym_pair).pack(side="left")

        prev_r2 = ttk.Frame(box_prev)
        prev_r2.pack(fill="x", padx=8, pady=3)
        ttk.Button(prev_r2, text="自動抓輪子 (黑橡膠)", command=self.auto_detect_wheels).pack(side="left", padx=(0, 6))
        ttk.Button(prev_r2, text="全部設為木紋", command=self.reset_all_body).pack(side="left")

        brush_box = ttk.LabelFrame(box_prev, text="左鍵點擊筆刷模式")
        brush_box.pack(fill="x", padx=8, pady=6)
        brush_opts = [
            ("cycle", "循環切換"),
            ("wheel_rubber", "黑橡膠輪胎"),
            ("wheel_wood", "木紋輪子"),
            ("hero", "重點特徵"),
            ("body", "一般木件"),
        ]
        for b_idx, (b_val, b_lbl) in enumerate(brush_opts):
            ttk.Radiobutton(
                brush_box, text=b_lbl, value=b_val, variable=self.var_brush,
            ).grid(row=b_idx // 3, column=b_idx % 3, sticky="w", padx=6, pady=2)

        legend_txt = (
            "顏色圖例：深黑綠框 = 黑橡膠輪胎 | 橘黃 = 木紋輪子\n"
            "          亮藍 = 重點特徵(木紋) | 原木 = 一般木件\n"
            "提示：右鍵或左鍵拖曳可旋轉 360° 檢查底盤與輪胎。"
        )
        ttk.Label(box_prev, text=legend_txt, foreground="#444", justify="left").pack(anchor="w", padx=10, pady=(4, 6))

    def current_output_mode(self) -> str:
        """Return active output mode key ('short' or 'classic')."""
        return dict((label, key) for key, label in OUTPUT_MODE_CHOICES).get(self.var_mode.get(), "short")

    def on_mode_change(self, _event: Any = None) -> None:
        """Enable or disable Short-specific vs Classic-specific controls."""
        is_short = self.current_output_mode() == "short"
        short_state = "normal" if is_short else "disabled"
        classic_state = "disabled" if is_short else "normal"
        self.ent_audio.configure(state=short_state)
        self.btn_audio.configure(state=short_state)
        self.spn_short_dur.configure(state=short_state)
        self.ent_brand.configure(state=short_state)
        self.ent_car_name.configure(state=short_state)
        self.spn_closeups.configure(state=classic_state)
        self.chk_macro.configure(state=classic_state)

    def pick_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇背景音樂",
            filetypes=[("音訊檔案", "*.mp3 *.wav *.m4a *.flac *.aac *.ogg"), ("所有檔案", "*.*")],
        )
        if path:
            self.var_audio.set(path)

    def current_engine(self) -> str:
        """Return active render engine key ('gpu' or 'blender')."""
        return dict((label, key) for key, label in ENGINE_CHOICES).get(self.var_engine.get(), "gpu")

    def on_engine_change(self, _event: Any = None) -> None:
        """Update UI controls when switching between GPU engine and Blender EEVEE."""
        engine = self.current_engine()
        if engine == "gpu":
            self.lbl_samples.configure(text="抗鋸齒 (MSAA)：")
            self.cb_samples["values"] = ["1", "4", "8"]
            if self.var_samples.get() not in ("1", "4", "8"):
                self.var_samples.set("8")
            self.ent_blender.configure(state="disabled")
            self.btn_blender.configure(state="disabled")
        else:
            self.lbl_samples.configure(text="取樣 (Samples)：")
            self.cb_samples["values"] = ["16", "32", "64", "128"]
            if self.var_samples.get() not in ("16", "32", "64", "128"):
                self.var_samples.set("64")
            self.ent_blender.configure(state="normal")
            self.btn_blender.configure(state="normal")

    def on_orientation_change(self) -> None:
        """Update resolution options and preserve tier when orientation changes."""
        orientation = self.var_orientation.get()
        choices = format_res_choices(orientation)
        current = self.var_res.get()
        try:
            idx = list(self.cb_res["values"]).index(current)
        except (ValueError, tk.TclError):
            idx = 0
        self.cb_res["values"] = choices
        self.var_res.set(choices[idx] if 0 <= idx < len(choices) else choices[0])

    # ---------------------------------------------------------------- File pickers
    def pick_model(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇 3D 模型",
            filetypes=[("3D 模型", "*.glb *.gltf *.obj *.fbx *.stl *.ply"), ("所有檔案", "*.*")],
        )
        if path:
            self.set_model(path)

    def set_model(self, path: str) -> None:
        p = Path(path)
        self.var_model.set(str(p))
        self.var_out.set(str(p.parent / f"{p.stem}_out"))
        self.var_status.set("模型已載入")
        self.log(f"模型：{p}")

        meta = preview_picker.load_car_meta(p)
        front_map = dict(FRONT_CHOICES)
        ground_map = dict(GROUND_CHOICES)
        if meta.get("front_axis") in front_map:
            self.var_front.set(front_map[meta["front_axis"]])
        if meta.get("ground_face") in ground_map:
            self.var_ground.set(ground_map[meta["ground_face"]])
        if meta.get("car_name"):
            self.var_car_name.set(str(meta["car_name"]))
        self.part_roles = dict(meta.get("part_roles") or {}) if isinstance(meta.get("part_roles"), dict) else {}

        self.refresh_preview(auto_detect_if_empty=not bool(meta))
        if self.var_auto.get() and not self.running:
            self.after(300, self.run)

    # ---------------------------------------------------------------- Interactive Preview
    def _front_key(self) -> str:
        return dict((label, key) for key, label in FRONT_CHOICES)[self.var_front.get()]

    def _ground_key(self) -> str:
        return dict((label, key) for key, label in GROUND_CHOICES)[self.var_ground.get()]

    def rotate_front_90(self) -> None:
        """Rotate forward-axis direction 90 degrees around Z so arrow aligns with headlights."""
        ring = ["+X", "+Y", "-X", "-Y"]
        cur = self._front_key()
        nxt = ring[(ring.index(cur) + 1) % 4] if cur in ring else "+X"
        self.var_front.set(dict(FRONT_CHOICES)[nxt])
        self.on_orient_combo_change()

    def on_orient_combo_change(self) -> None:
        """Re-orient model preview and persist updated axis selection."""
        self.refresh_preview(auto_detect_if_empty=False)
        self._save_current_meta()

    def reset_preview_camera(self) -> None:
        self.preview_azim = -48.0
        self.preview_elev = 24.0
        self._redraw_preview_only()

    def auto_detect_wheels(self) -> None:
        """Auto-classify ground-touching circular parts as black rubber wheels."""
        if not self.preview_engine.parts:
            return
        w_map = short_director.classify_wheels(
            self.preview_engine.parts, self.preview_engine.mn, self.preview_engine.mx
        )
        # Keep hero tags, clear old wheels, apply newly detected rubber wheels
        cleaned = {k: v for k, v in self.part_roles.items() if v == "hero"}
        for idx in w_map:
            cleaned[self.preview_engine.parts[idx].name] = "wheel_rubber"
        self.part_roles = cleaned
        self.var_pick_info.set(f"已自動偵測並標記 {len(w_map)} 個黑橡膠輪胎零件")
        self._redraw_preview_only()
        self._save_current_meta()

    def reset_all_body(self) -> None:
        """Clear all custom part tags so every part uses wood grain."""
        self.part_roles.clear()
        self.var_pick_info.set("已將全部零件重設為一般木紋")
        self._redraw_preview_only()
        self._save_current_meta()

    def _save_current_meta(self) -> None:
        model_str = self.var_model.get().strip()
        if not model_str:
            return
        p = Path(model_str)
        if p.is_file():
            preview_picker.save_car_meta(
                p, self._front_key(), self._ground_key(), self.var_car_name.get().strip(), self.part_roles
            )

    def refresh_preview(self, auto_detect_if_empty: bool = False) -> None:
        """Load current model into preview engine and render interactive canvas."""
        model_str = self.var_model.get().strip()
        if not model_str:
            return
        p = Path(model_str)
        if not p.is_file():
            return
        try:
            parts = self.preview_engine.load_model(p, self._front_key(), self._ground_key())
            if auto_detect_if_empty and not self.part_roles:
                w_map = short_director.classify_wheels(parts, self.preview_engine.mn, self.preview_engine.mx)
                for idx in w_map:
                    self.part_roles[parts[idx].name] = "wheel_rubber"
                self._save_current_meta()
            self._redraw_preview_only()
        except Exception as exc:  # noqa: BLE001
            self.var_pick_info.set(f"預覽載入失敗：{exc}")

    def _redraw_preview_only(self) -> None:
        if not self.preview_engine.parts:
            return
        snap = self.preview_engine.render_preview(
            self.part_roles, azimuth_deg=self.preview_azim, elev_deg=self.preview_elev
        )
        self.preview_snapshot = snap
        self.preview_photo = ImageTk.PhotoImage(snap.image)
        self.canvas_prev.delete("all")
        self.canvas_prev.create_image(0, 0, anchor="nw", image=self.preview_photo)
        self._update_role_stats()

    def _update_role_stats(self) -> None:
        parts = self.preview_engine.parts
        n_rub = sum(1 for p in parts if self.part_roles.get(p.name) == "wheel_rubber")
        n_wood = sum(1 for p in parts if self.part_roles.get(p.name) == "wheel_wood")
        n_hero = sum(1 for p in parts if self.part_roles.get(p.name) == "hero")
        self.var_role_stats.set(
            f"統計：黑橡膠輪胎 {n_rub}  |  木紋輪子 {n_wood}  |  重點特徵 {n_hero}  |  總零件 {len(parts)}"
        )

    def _on_prev_press(self, event: tk.Event[Any]) -> None:
        self._drag_start = (event.x, event.y)
        self._drag_last = (event.x, event.y)
        self._drag_moved = False

    def _on_prev_drag(self, event: tk.Event[Any]) -> None:
        if self._drag_start is None or self._drag_last is None:
            return
        if abs(event.x - self._drag_start[0]) > 4 or abs(event.y - self._drag_start[1]) > 4:
            self._drag_moved = True
        if self._drag_moved:
            dx = event.x - self._drag_last[0]
            dy = event.y - self._drag_last[1]
            self.preview_azim -= dx * 0.65
            self.preview_elev = max(-45.0, min(80.0, self.preview_elev + dy * 0.55))
            self._drag_last = (event.x, event.y)
            self._redraw_preview_only()

    def _on_prev_release(self, event: tk.Event[Any]) -> None:
        if not self._drag_moved:
            self._pick_part_at(event.x, event.y)
        self._drag_start = None
        self._drag_last = None

    def _on_prev_rpress(self, event: tk.Event[Any]) -> None:
        self._drag_last = (event.x, event.y)

    def _on_prev_rdrag(self, event: tk.Event[Any]) -> None:
        if self._drag_last is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self.preview_azim -= dx * 0.65
        self.preview_elev = max(-45.0, min(80.0, self.preview_elev + dy * 0.55))
        self._drag_last = (event.x, event.y)
        self._redraw_preview_only()

    def _pick_part_at(self, x: int, y: int) -> None:
        snap = self.preview_snapshot
        parts = self.preview_engine.parts
        if snap is None or not parts:
            return
        if not (0 <= x < snap.id_map.shape[1] and 0 <= y < snap.id_map.shape[0]):
            return
        idx = int(snap.id_map[y, x])
        if idx < 0 or idx >= len(parts):
            return

        p = parts[idx]
        brush = self.var_brush.get()
        if brush == "cycle":
            cur = self.part_roles.get(p.name, "body")
            nxt = preview_picker.PART_ROLES[(preview_picker.PART_ROLES.index(cur) + 1) % len(preview_picker.PART_ROLES)]
        else:
            nxt = brush

        targets = [idx]
        if self.var_sym_pair.get():
            twin = preview_picker.find_symmetric_twin(idx, parts, self.preview_engine.center, self.preview_engine.size)
            if twin is not None:
                targets.append(twin)

        for ti in targets:
            tname = parts[ti].name
            if nxt == "body":
                self.part_roles.pop(tname, None)
            else:
                self.part_roles[tname] = nxt

        role_zh = {
            "body": "一般木件",
            "wheel_rubber": "黑橡膠輪胎",
            "wheel_wood": "木紋輪子",
            "hero": "重點特徵(木紋)",
        }[nxt]
        sym_note = "（已同步對稱件）" if len(targets) > 1 else ""
        self.var_pick_info.set(f"已標記零件 #{p.name} -> {role_zh}{sym_note}")
        self._redraw_preview_only()
        self._save_current_meta()

    def on_close(self) -> None:
        self.preview_engine.release()
        self.destroy()

    def pick_out(self) -> None:
        path = filedialog.askdirectory(title="選擇輸出資料夾")
        if path:
            self.var_out.set(path)

    def pick_blender(self) -> None:
        path = filedialog.askopenfilename(title="選擇 blender.exe", filetypes=[("執行檔", "*.exe")])
        if path:
            self.var_blender.set(path)

    # ---------------------------------------------------------------- Execution
    def run(self) -> None:
        if self.running:
            return
        model_str = self.var_model.get().strip()
        model_path = Path(model_str) if model_str else None
        if not model_path or not model_path.is_file():
            messagebox.showwarning("缺少模型", "請先選擇一個模型檔案。")
            return

        engine = self.current_engine()
        blender = self.var_blender.get().strip()
        if engine == "blender" and not Path(blender).is_file():
            messagebox.showerror("找不到 Blender", "請指定 blender.exe 的完整路徑，或改用 GPU 即時引擎。")
            return

        out_dir = Path(self.var_out.get().strip() or str(model_path.parent / "out"))
        out_dir.mkdir(parents=True, exist_ok=True)

        orientation = self.var_orientation.get()
        output_mode = self.current_output_mode()
        if output_mode == "short" and engine != "gpu":
            messagebox.showwarning("需使用 GPU 引擎", "音樂卡點 Short 模式目前僅支援 GPU 即時引擎，已自動切換建議。")
            return
        try:
            w, h = parse_base_resolution(self.var_res.get(), orientation)
            speed = float(self.var_speed.get())
            samples = int(self.var_samples.get())
            n_closeups = max(0, min(8, int(self.var_closeups.get())))
            short_dur = max(12.0, min(40.0, float(self.var_short_dur.get())))
        except ValueError:
            messagebox.showerror("參數錯誤", "解析度、取樣、秒數、特寫數量或轉台速度格式不正確。")
            return

        self._save_current_meta()
        theme_key = dict((label, key) for key, label in THEME_CHOICES).get(self.var_theme.get(), "warm_light")
        base_params: dict[str, Any] = {
            "model": str(model_path),
            "front_axis": self._front_key(),
            "ground_face": self._ground_key(),
            "material": dict((label, key) for key, label in MATERIAL_CHOICES)[self.var_material.get()],
            "out_dir": str(out_dir),
            "samples": samples,
            "turntable_speed": speed,
            "studio_theme": theme_key,
            "audio_path": self.var_audio.get().strip(),
            "short_duration": short_dur,
            "brand_text": self.var_brand.get().strip(),
            "car_name": self.var_car_name.get().strip(),
            "part_roles": dict(self.part_roles),
            "stills": bool(self.var_stills.get()),
            "render": True,
        }

        stem = model_path.stem
        if orientation == "landscape":
            orient_specs = [("landscape", [w, h])]
        elif orientation == "portrait":
            orient_specs = [("portrait", [w, h])]
        else:
            orient_specs = [("landscape", [w, h]), ("portrait", [h, w])]

        jobs: list[dict[str, Any]] = []
        for orient_key, res_pair in orient_specs:
            if output_mode == "short":
                jobs.append({
                    "view": "short",
                    "orientation": orient_key,
                    "resolution": res_pair,
                    "output_filename": f"{stem}_short_{orient_key}.mp4",
                })
                continue
            for view_name in VIEW_MODES:
                jobs.append({
                    "view": view_name,
                    "orientation": orient_key,
                    "resolution": res_pair,
                    "output_filename": f"{stem}_{view_name}_{orient_key}.mp4",
                })
            for c_idx in range(n_closeups):
                jobs.append({
                    "view": "closeup",
                    "cluster_idx": c_idx,
                    "orientation": orient_key,
                    "resolution": res_pair,
                    "output_filename": f"{stem}_closeup_{c_idx + 1}_{orient_key}.mp4",
                })
            if self.var_macro.get():
                jobs.append({
                    "view": "macro",
                    "orientation": orient_key,
                    "resolution": res_pair,
                    "output_filename": f"{stem}_macro_{orient_key}.mp4",
                })

        session_params: dict[str, Any] = {
            **base_params,
            "orientation": jobs[0]["orientation"],
            "resolution": jobs[0]["resolution"],
            "output_filename": jobs[0]["output_filename"],
            "jobs": jobs,
        }

        self.out_dir = str(out_dir)
        self.video_paths = [str(out_dir / j["output_filename"]) for j in jobs]
        self.video_path = self.video_paths[0]
        self.total_frames = 0
        self.job_index = 0
        self.job_count = len(jobs)
        self.current_job_label = jobs[0]["view"]
        self.stop_requested = False
        self.pb["value"] = 0
        self.txt.delete("1.0", "end")
        self.running = True
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_open.configure(state="normal")
        self.btn_play.configure(state="disabled")
        self.var_status.set("GPU 即時算圖中…" if engine == "gpu" else "Blender 執行中…")

        threading.Thread(target=self.worker, args=(engine, blender, session_params), daemon=True).start()

    def worker(self, engine: str, blender: str, session_params: dict[str, Any]) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = os.environ.copy()
        if engine == "gpu":
            env["SHIM_MCCOMPAT"] = "0x800000001"

        fd, params_path = tempfile.mkstemp(suffix=".json", prefix="assembly_")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(session_params, f, ensure_ascii=False, indent=2)

        last_code = 0
        try:
            if engine == "gpu":
                if getattr(sys, "frozen", False):
                    cmd = [sys.executable, "--worker-gpu", params_path]
                else:
                    cmd = [sys.executable, str(GPU_SCRIPT), params_path]
            else:
                cmd = [blender, "-b", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--", params_path]

            self.log_queue.put("CMD: " + " ".join(cmd))
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=flags,
            )
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self.log_queue.put(line.rstrip("\r\n"))
            last_code = self.proc.wait()
        except Exception as exc:  # noqa: BLE001
            self.log_queue.put(f"[ERROR] Failed to start worker ({engine}): {exc}")
            last_code = -1
        finally:
            self.proc = None
            try:
                os.remove(params_path)
            except OSError:
                pass

        self.log_queue.put(f"__EXIT__{last_code}")

    def stop(self) -> None:
        self.stop_requested = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.log("[STOP] Terminating render process...")

    # ---------------------------------------------------------------- Message pumping
    def log(self, text: str) -> None:
        self.txt.insert("end", text + "\n")
        self.txt.see("end")

    def pump_log(self) -> None:
        try:
            while True:
                line = self.log_queue.get_nowait()
                if line.startswith("__JOB__"):
                    self.job_index = int(line.replace("__JOB__", ""))
                    self.total_frames = 0
                    continue
                if line.startswith("__EXIT__"):
                    self.finish(int(line.replace("__EXIT__", "")))
                    continue
                self.handle_line(line)
        except queue.Empty:
            pass
        self.after(120, self.pump_log)

    def handle_line(self, line: str) -> None:
        if line.startswith("[job]"):
            parts = line.split()
            if len(parts) >= 3 and "/" in parts[1]:
                try:
                    idx_str, count_str = parts[1].split("/", 1)
                    self.job_index = max(0, int(idx_str) - 1)
                    self.job_count = max(1, int(count_str))
                    self.current_job_label = parts[2]
                    self.total_frames = 0
                except ValueError:
                    pass
        if line.startswith("[total]"):
            try:
                self.total_frames = int(line.split()[1])
                self.pb["maximum"] = 100
            except (IndexError, ValueError):
                pass
        if line.startswith("Fra:"):
            head = line.split("|")[0].strip()
            try:
                frame = int(head.split(":")[1].split()[0])
            except (IndexError, ValueError):
                frame = 0
            if self.total_frames and frame:
                job_pct = min(1.0, frame / self.total_frames)
                overall_pct = min(100.0, ((self.job_index + job_pct) / max(1, self.job_count)) * 100.0)
                self.pb["value"] = overall_pct
                prefix = f"[{self.job_index + 1}/{self.job_count} {self.current_job_label}] " if self.job_count > 1 else ""
                self.var_status.set(f"{prefix}算圖中… {frame}/{self.total_frames}（{overall_pct:.0f}%）")
            return
        if line.startswith("[video]"):
            self.var_status.set("影片完成")
        self.log(line)

    def finish(self, code: int) -> None:
        self.running = False
        self.proc = None
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        if code == 0:
            self.pb["value"] = 100
            self.var_status.set("完成 ✔")
            existing = [vp for vp in self.video_paths if Path(vp).is_file()]
            if existing:
                self.video_path = existing[0]
                self.btn_play.configure(state="normal")
            self.log("\n=== 完成 ===")
            self.log(f"輸出資料夾：{self.out_dir}")
            for vp in existing:
                self.log(f"影片：{vp}")
        else:
            self.var_status.set(f"失敗（exit {code}）")
            self.log(f"\n=== 失敗，結束代碼 {code} ===")

    # ---------------------------------------------------------------- Actions
    def open_out(self) -> None:
        if self.out_dir and Path(self.out_dir).is_dir():
            os.startfile(self.out_dir)

    def play_video(self) -> None:
        if self.video_path and Path(self.video_path).is_file():
            os.startfile(self.video_path)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker-gpu":
        import gpu_assembly
        with Path(sys.argv[2]).open("r", encoding="utf-8-sig") as f:
            gpu_assembly.render_video(json.load(f))
        raise SystemExit(0)

    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        app = App()
        app.set_model(sys.argv[1])
    else:
        app = App()
    app.mainloop()
