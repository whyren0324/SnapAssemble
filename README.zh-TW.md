# SnapAssemble（瞬組動畫）

**免開 Blender、純 GPU 即時直出 —— 把任何多零件 3D 模型在數秒至數分鐘內變成音樂卡點組裝短片。**

[English](README.md) | [繁體中文](README.zh-TW.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![OpenGL 3.3](https://img.shields.io/badge/Renderer-ModernGL%20%2F%20OpenGL%203.3-5586A4.svg)](https://github.com/moderngl/moderngl)

---

## 效果展示

| 桌面操作介面與 3D 零件標記預覽 | GPU 直出音樂卡點 Short 成品 |
| :---: | :---: |
| ![SnapAssemble 桌面介面](docs/media/ui_preview.png) | <img src="docs/media/demo.gif" width="260" alt="SnapAssemble GPU 算圖預覽" /> |

> **含木質 ASMR 音效完整影片**：[觀看 / 下載 `SnapAssemble_demo_short.mp4`（540×960 / 30fps，RTX 4060 實測 4.94 秒算圖編碼完成）](https://github.com/whyren0324/SnapAssemble/releases/download/v0.1.0/SnapAssemble_demo_short.mp4)

---

## 為什麼選擇 SnapAssemble？

傳統 3D 組裝展示動畫需要開啟笨重的 Blender，並等待動輒 30 分鐘以上的離線算圖。**SnapAssemble** 以獨立的 **OpenGL 3.3 Core（ModernGL）+ FFmpeg NVENC** 管線取代這道瓶頸，直接透過 GPU 算圖並串流壓片（相較 Blender EEVEE 約可達百倍加速），同時內建音樂 BPM 卡點導演與木質 ASMR 音效合成。

- **完全免用 Blender**：從輕量桌面介面或命令列即可直接出片，不需安裝任何第三方 3D 軟體。
- **GPU 即時算圖與硬體編碼**：內建 MSAA 抗鋸齒、2048×2048 陰影貼圖、HDR→LDR 色調映射與雙緩衝 PBO 非同步讀取，直接管線輸出至 `h264_nvenc`（不支援時自動切換 `libx264` CPU 編碼）。
- **音樂卡點 Shorts 導演**：透過 FFmpeg + SciPy 自動分析音樂 BPM 與 Drop 重拍，自動配對左右對稱零件，並在每次生成隨機觸發 5 選 3 運鏡招式（`snap_bounce` 彈震、`bullet_time` 子彈時間、`beat_closeup` 重拍特寫、`xray_flash` 透視閃現、`wheel_spin_stamp` 輪組旋入）。
- **程式化木質 ASMR 音效**：自動合成 Drop 低頻衝擊、隨組裝進度升調的木塊卡合聲，以及結尾車輪滾動木質震動聲，與背景音樂自動混音。
- **互動式 3D 預覽與點選標記**：在介面右側直接 360° 旋轉預覽模型、校對紅色 `FRONT` 車頭方向，並點擊零件（支援對稱雙邊同步選取）標記為一般木件、黑橡膠輪胎、木紋輪子或重點特徵，自動儲存於同目錄 `.car_meta.json`。

---

## 支援格式與輸出規格

| 項目 | 支援內容 |
| --- | --- |
| **3D 模型（GPU 引擎）** | `.glb`、`.gltf`、`.obj`、`.stl`、`.ply` *（若為合併網格且可拆離，會自動依 Loose Parts 拆件）* |
| **3D 模型（選配 Blender 模式）** | 額外支援 `.fbx` |
| **背景音樂** | `.mp3`、`.wav`、`.m4a`、`.flac`、`.aac`、`.ogg` |
| **材質預設** | 淺色木紋（`light_wood`）、原色橡木（`oak`）、深色胡桃（`walnut`）、黑色橡木（`black_oak`）、白色樺木（`birch`），或保留模型原色貼圖（`original`） |
| **棚拍主題** | 暖白極簡桌面（`warm_light`，推薦 Short）與深黑棚拍（`dark`） |
| **影片方向** | 縱向 `9:16`、橫向 `16:9`、或同時輸出雙規格（支援選配匯出 5 視角 PNG 靜態圖） |
| **輸出模式** | **音樂卡點 Short**（15–35 秒爆款節奏）或 **傳統組裝全集**（5 視角 + 特寫 + 微距巡禮） |

---

## 快速開始

### 系統需求

- **作業系統**：Windows 10 / 11（建議環境，Python 3.12+）
- **顯示卡**：支援 OpenGL 3.3+ 的 GPU（建議使用 NVIDIA 顯卡以啟用 `h264_nvenc` 硬體編碼；無 NVENC 時會自動退回 `libx264`）
- **Python 相依套件**：詳見 `requirements.txt`（`numpy`、`scipy`、`trimesh`、`DracoPy`、`moderngl`、`imageio-ffmpeg`、`pillow`）

### 1. 下載與安裝

```powershell
git clone https://github.com/whyren0324/SnapAssemble.git
cd SnapAssemble
pip install -r requirements.txt
```

### 2. 啟動圖形介面

使用 Python 執行：

```powershell
python assembly_app.pyw
```

或在 Windows 直接雙擊 **`啟動組裝動畫.bat`**（會自動檢查並安裝缺失的相依套件後啟動）。

### 3. 操作流程

1. **選擇 3D 模型**：載入多零件 `.glb` / `.gltf` / `.obj` / `.stl` / `.ply` 檔案。
2. **校對方向**：搭配右側 3D 預覽與 **↻ 車頭轉 90°**、紅色 `FRONT` 箭頭，設定正確的車頭朝向與貼地面。
3. **標記零件（選填）**：直接在 3D 預覽上點擊輪胎或重點特徵（亦可按「自動抓輪子」），標記結果會保存於模型旁的 `.car_meta.json`。
4. **選擇模式與規格**：選擇 **音樂卡點 Short** 或 **傳統組裝全集**，設定木紋材質、棚拍背景、音樂檔與直式／橫式解析度。
5. **開始算圖**：點擊 **▶ 產生動畫**，由 GPU 直接完成算圖並輸出 `.mp4`。

---

## 命令列（CLI）批次使用

不開圖形介面時，可直接傳入 JSON 參數檔呼叫 GPU 引擎：

```powershell
python gpu_assembly.py params.json
```

`params.json` 範例：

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

## 選配功能：匯出 Blender `.blend` 場景

SnapAssemble 預設**完全不需要 Blender** 即可完成算圖與影片輸出。若你有後續在 Blender 內手動調光或進階修改場景的需求，可將介面中的算圖引擎切換為 **Blender EEVEE**（需本機安裝 Blender 4.0–4.5），或透過命令列呼叫：

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b --factory-startup --python blender_assembly.py -- params.json
```

*（註：音樂卡點 Short 模式為 GPU 引擎專屬功能。）*

---

## 專案檔案架構

| 檔案 | 功能說明 |
| --- | --- |
| `assembly_app.pyw` | Tkinter 桌面圖形介面、參數管理與即時日誌／進度條串流 |
| `gpu_assembly.py` | ModernGL（OpenGL 3.3 Core）即時 GPU 算圖引擎、木紋／PBR 著色器與 FFmpeg 編碼管線 |
| `short_director.py` | 音樂卡點 Short 編排導演、幾何輪子偵測、5 選 3 運鏡特技與 HUD 疊圖 |
| `audio_beats.py` | FFmpeg + SciPy 音樂 BPM／Drop 節拍分析與程式化木質 ASMR 音效合成 |
| `preview_picker.py` | 離線 3D 預覽渲染器、像素級零件點擊拾取與 `.car_meta.json` 讀寫 |
| `blender_assembly.py` | 選配的 Blender 4.x EEVEE 後端（用於輸出可編輯的 `.blend` 場景檔） |
| `啟動組裝動畫.bat` | Windows 一鍵啟動腳本（含自動檢查與安裝套件） |

---

## 授權條款

本專案採用 [MIT License](LICENSE) 開源授權。Copyright (c) 2026 [whyren0324](https://github.com/whyren0324).
