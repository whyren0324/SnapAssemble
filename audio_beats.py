"""Audio BPM/drop analysis and procedural wooden ASMR SFX mixing for beat-synced Shorts."""
from __future__ import annotations

import math
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, filtfilt, find_peaks


def _ascii_name(path: Path) -> str:
    """Return an ASCII-safe representation of a file name for Windows console logging."""
    return path.name.encode("ascii", errors="replace").decode("ascii")


@dataclass
class BeatPlan:
    """Beat and drop timing schedule relative to video t = 0.0 seconds."""

    bpm: float
    segment_start: float
    duration: float
    drop_time: float
    beat_times: list[float]
    beat_strengths: list[float]


def _decode_audio_pcm(
    audio_path: Path,
    ffmpeg_exe: str,
    sr: int,
    channels: int = 1,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> np.ndarray:
    """Decode any audio file into float32 PCM via FFmpeg."""
    cmd: list[str] = [ffmpeg_exe, "-hide_banner", "-v", "error"]
    if start_sec is not None and start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.4f}"])
    cmd.extend(["-i", str(audio_path)])
    if duration_sec is not None and duration_sec > 0.0:
        cmd.extend(["-t", f"{duration_sec:.4f}"])
    cmd.extend(["-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"])

    res = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if res.returncode != 0:
        err_txt = res.stderr.decode("ascii", errors="replace")
        raise RuntimeError(f"FFmpeg audio decode failed for {_ascii_name(audio_path)}: {err_txt}")

    data = np.frombuffer(res.stdout, dtype=np.float32)
    if channels > 1:
        usable = (len(data) // channels) * channels
        data = data[:usable].reshape(-1, channels)
    return data


def _estimate_bpm_and_envelope(y: np.ndarray, sr: int) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute bass/full onset envelope and estimate BPM via FFT autocorrelation."""
    hop = 220  # ~100.2 Hz at sr=22050
    fps_env = float(sr) / float(hop)
    n_frames = len(y) // hop
    if n_frames < 200:
        raise ValueError("Audio clip is too short to analyze beats (need at least 2 seconds).")

    frames = y[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    b, a = butter(2, min(180.0 / (sr * 0.5), 0.9), btype="low")
    y_low = filtfilt(b, a, y)
    low_frames = y_low[: n_frames * hop].reshape(n_frames, hop)
    low_rms = np.sqrt(np.mean(low_frames * low_frames, axis=1) + 1e-12)

    d_low = np.maximum(0.0, np.diff(low_rms, prepend=low_rms[0]))
    d_rms = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    env = d_low + 0.45 * d_rms

    env_zero = env - float(np.mean(env))
    ac = correlate(env_zero, env_zero, mode="full", method="fft")[len(env_zero) - 1 :]

    min_lag = max(1, int(fps_env * 60.0 / 175.0))
    max_lag = min(len(ac) - 1, int(fps_env * 60.0 / 80.0))
    if max_lag <= min_lag:
        bpm = 120.0
    else:
        best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
        bpm = 60.0 * fps_env / float(best_lag)
        # Fold obvious half/double tempo into energetic Shorts range [95, 160]
        if bpm < 92.0 and bpm * 2.0 <= 175.0:
            bpm *= 2.0
        elif bpm > 165.0:
            bpm *= 0.5

    return bpm, env, low_rms, fps_env


def _pick_best_segment(
    low_rms: np.ndarray,
    env: np.ndarray,
    fps_env: float,
    total_sec: float,
    target_duration: float,
    bpm: float,
) -> tuple[float, float]:
    """Select an energetic drop-centered segment [seg_start, drop_rel] for long tracks."""
    if total_sec <= target_duration + 3.0:
        return 0.0, min(1.6, total_sec * 0.15)

    beat_period = 60.0 / max(bpm, 60.0)
    pre_roll = max(1.1, min(2.0, round(1.5 / beat_period) * beat_period))
    pre_frames = int(pre_roll * fps_env)
    post_frames = int((target_duration - pre_roll) * fps_env)
    before_frames = int(3.0 * fps_env)

    if pre_frames + post_frames >= len(low_rms):
        return 0.0, pre_roll

    best_score = -1.0
    best_drop_idx = pre_frames
    step = max(1, int(0.25 * fps_env))

    for idx in range(max(before_frames, pre_frames), len(low_rms) - post_frames, step):
        b_pre = float(np.mean(low_rms[idx - before_frames : idx]))
        b_post = float(np.mean(low_rms[idx : idx + post_frames]))
        onset_punch = float(np.max(env[max(0, idx - 8) : idx + 12]))
        jump = max(0.0, b_post - b_pre)
        score = (b_post * 0.65 + jump * 1.35) * (0.6 + 0.4 * min(1.0, onset_punch * 4.0))
        if score > best_score:
            best_score = score
            best_drop_idx = idx

    # Snap drop index to strongest local peak within +-0.20s
    win_rad = max(1, int(0.20 * fps_env))
    lo = max(0, best_drop_idx - win_rad)
    hi = min(len(env), best_drop_idx + win_rad + 1)
    best_drop_idx = lo + int(np.argmax(env[lo:hi]))

    drop_abs = float(best_drop_idx) / fps_env
    seg_start = max(0.0, drop_abs - pre_roll)
    if seg_start + target_duration > total_sec:
        seg_start = max(0.0, total_sec - target_duration)
    drop_rel = max(0.75, min(2.4, drop_abs - seg_start))
    return seg_start, drop_rel


def _track_segment_beats(
    env_seg: np.ndarray,
    fps_env: float,
    bpm: float,
    duration: float,
    anchor_drop: float,
) -> tuple[list[float], list[float], float]:
    """Align a steady beat grid to local onset peaks inside the chosen segment."""
    period = 60.0 / max(bpm, 60.0)
    # Find finest grid phase anchored near anchor_drop
    best_phase = anchor_drop
    best_phase_score = -1.0
    for shift_i in range(-12, 13):
        cand = anchor_drop + (shift_i * 0.025)
        if cand < 0.4 or cand > 2.6:
            continue
        score = 0.0
        t = cand
        while t < duration - 0.1:
            idx = int(round(t * fps_env))
            lo = max(0, idx - 3)
            hi = min(len(env_seg), idx + 4)
            if hi > lo:
                score += float(np.max(env_seg[lo:hi]))
            t += period
        if score > best_phase_score:
            best_phase_score = score
            best_phase = cand

    # Detect sharp onset peaks so beats snap tightly to true percussive hits
    min_dist = max(4, int(period * 0.55 * fps_env))
    peaks, _ = find_peaks(env_seg, distance=min_dist, prominence=float(np.std(env_seg)) * 0.35)
    peak_times = peaks.astype(np.float64) / fps_env

    # Generate beat grid forward and backward from best_phase
    grid: list[float] = []
    t = best_phase
    while t >= 0.25:
        grid.append(t)
        t -= period
    grid.reverse()
    t = best_phase + period
    while t <= duration - 0.15:
        grid.append(t)
        t += period

    snapped_times: list[float] = []
    strengths: list[float] = []
    max_env = max(float(np.max(env_seg)), 1e-6)
    tol = period * 0.22
    for gt in grid:
        if len(peak_times) > 0:
            diffs = np.abs(peak_times - gt)
            min_i = int(np.argmin(diffs))
            t_hit = float(peak_times[min_i]) if diffs[min_i] <= tol else gt
        else:
            t_hit = gt
        idx = min(len(env_seg) - 1, max(0, int(round(t_hit * fps_env))))
        lo = max(0, idx - 3)
        hi = min(len(env_seg), idx + 4)
        str_val = float(np.max(env_seg[lo:hi])) / max_env
        snapped_times.append(t_hit)
        strengths.append(min(1.0, max(0.15, str_val)))

    # Select exact drop time closest to best_phase
    drop_idx = int(np.argmin([abs(bt - best_phase) for bt in snapped_times]))
    drop_time = snapped_times[drop_idx]
    return snapped_times, strengths, drop_time


def analyze_audio(
    audio_path: Path,
    ffmpeg_exe: str,
    target_duration: float = 22.0,
    start_sec: float | None = None,
) -> BeatPlan:
    """Analyze an audio file to extract BPM, best energetic window, drop, and beat times."""
    sr = 22050
    y = _decode_audio_pcm(audio_path, ffmpeg_exe, sr=sr, channels=1)
    total_sec = float(len(y)) / float(sr)
    if total_sec < 4.0:
        raise ValueError("Audio file must be at least 4 seconds long.")

    bpm, env, low_rms, fps_env = _estimate_bpm_and_envelope(y, sr)
    dur = min(target_duration, total_sec)

    if start_sec is not None and start_sec >= 0.0:
        seg_start = min(float(start_sec), max(0.0, total_sec - dur))
        anchor_drop = min(1.6, dur * 0.12)
    else:
        seg_start, anchor_drop = _pick_best_segment(low_rms, env, fps_env, total_sec, dur, bpm)

    i0 = int(seg_start * fps_env)
    i1 = min(len(env), int((seg_start + dur) * fps_env))
    env_seg = env[i0:i1]
    beat_times, strengths, drop_time = _track_segment_beats(env_seg, fps_env, bpm, dur, anchor_drop)

    return BeatPlan(
        bpm=float(bpm),
        segment_start=float(seg_start),
        duration=float(dur),
        drop_time=float(drop_time),
        beat_times=beat_times,
        beat_strengths=strengths,
    )


def build_wood_snap_sfx(pitch_hz: float, sr: int, rng: random.Random) -> np.ndarray:
    """Synthesize a crisp hardwood interlocking snap/clack sound (mono float32)."""
    dur = 0.085
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Short transient noise click (wood surface contact)
    noise = np.array([rng.uniform(-1.0, 1.0) for _ in range(n)], dtype=np.float64)
    b, a = butter(2, [700.0 / (sr * 0.5), min(3600.0 / (sr * 0.5), 0.92)], btype="band")
    click = filtfilt(b, a, noise) * np.exp(-t * 170.0)

    # Hardwood resonant modal knock
    f1 = pitch_hz * rng.uniform(0.92, 1.08)
    f2 = f1 * 1.54
    f3 = f1 * 2.28
    body = (
        0.58 * np.sin(2.0 * math.pi * f1 * t) * np.exp(-t * 78.0)
        + 0.30 * np.sin(2.0 * math.pi * f2 * t) * np.exp(-t * 115.0)
        + 0.14 * np.sin(2.0 * math.pi * f3 * t) * np.exp(-t * 155.0)
    )
    attack = np.minimum(1.0, t / 0.0018)
    sig = (click * 0.75 + body * 0.65) * attack
    peak = float(np.max(np.abs(sig))) or 1.0
    return (sig / peak).astype(np.float32)


def build_drop_boom_sfx(sr: int, rng: random.Random) -> np.ndarray:
    """Synthesize a punchy sub-bass drop + wooden scatter burst."""
    dur = 0.42
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    freq = 125.0 * np.exp(-t * 6.5) + 42.0
    phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
    sub = np.sin(phase) * np.exp(-t * 6.8)

    noise = np.array([rng.uniform(-1.0, 1.0) for _ in range(n)], dtype=np.float64)
    b, a = butter(2, [400.0 / (sr * 0.5), min(5000.0 / (sr * 0.5), 0.92)], btype="band")
    whoosh = filtfilt(b, a, noise) * np.exp(-t * 12.0) * 0.45

    sig = (sub * 0.85 + whoosh) * np.minimum(1.0, t / 0.004)
    peak = float(np.max(np.abs(sig))) or 1.0
    return (sig / peak).astype(np.float32)


def build_wheel_roll_sfx(duration_sec: float, sr: int, rng: random.Random) -> np.ndarray:
    """Synthesize a gentle wooden wheel rolling rattle for the drive-off outro."""
    n = max(1, int(sr * duration_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    noise = np.array([rng.uniform(-1.0, 1.0) for _ in range(n)], dtype=np.float64)
    b, a = butter(2, [140.0 / (sr * 0.5), 750.0 / (sr * 0.5)], btype="band")
    rumble = filtfilt(b, a, noise)
    # Accelerate rolling pulse frequency as car speeds off
    pulse_freq = 12.0 + 26.0 * (t / max(duration_sec, 1e-3))
    mod = 0.55 + 0.45 * np.sin(2.0 * math.pi * np.cumsum(pulse_freq) / float(sr))
    env = np.minimum(1.0, t / 0.18) * np.maximum(0.0, 1.0 - np.maximum(0.0, t - duration_sec * 0.72) / max(0.15, duration_sec * 0.28))
    sig = rumble * mod * env
    peak = float(np.max(np.abs(sig))) or 1.0
    return (sig / peak).astype(np.float32)


def _write_wav_stereo(path: Path, sr: int, stereo_f32: np.ndarray) -> None:
    """Write a float32 [-1, 1] stereo array as 16-bit PCM WAV using standard wave module."""
    import wave

    clipped = np.clip(stereo_f32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def mix_short_audio(
    audio_path: Path,
    ffmpeg_exe: str,
    beat_plan: BeatPlan,
    total_video_sec: float,
    snap_times: list[float],
    drop_time: float,
    drive_start: float,
    out_wav: Path,
    seed: int,
) -> Path:
    """Slice music segment, overlay wooden snap/boom/roll SFX, and write 44.1kHz stereo WAV."""
    sr = 44100
    rng = random.Random(seed)
    n_samples = int(round(total_video_sec * sr))

    music = _decode_audio_pcm(
        audio_path,
        ffmpeg_exe,
        sr=sr,
        channels=2,
        start_sec=beat_plan.segment_start,
        duration_sec=total_video_sec,
    )

    mix = np.zeros((n_samples, 2), dtype=np.float64)
    copy_n = min(len(music), n_samples)
    if copy_n > 0:
        peak_m = float(np.max(np.abs(music[:copy_n]))) or 1.0
        mix[:copy_n] = (music[:copy_n] / peak_m) * 0.62

    # Smooth fade-in (0.12s) and fade-out (0.45s) on music bed
    fi = min(n_samples, int(0.12 * sr))
    fo = min(n_samples, int(0.45 * sr))
    if fi > 1:
        mix[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    if fo > 1:
        mix[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    # Overlay Drop boom SFX
    boom = build_drop_boom_sfx(sr, rng)
    idx0 = max(0, int(round(drop_time * sr)))
    end0 = min(n_samples, idx0 + len(boom))
    if end0 > idx0:
        b_slice = boom[: end0 - idx0] * 0.55
        mix[idx0:end0, 0] += b_slice
        mix[idx0:end0, 1] += b_slice

    # Overlay ascending pitch wood snap SFX at each assembly snap beat
    n_snaps = max(1, len(snap_times))
    for k, st in enumerate(snap_times):
        pitch = 560.0 + 360.0 * (k / n_snaps)
        sfx = build_wood_snap_sfx(pitch, sr, rng)
        pan = rng.uniform(-0.22, 0.22)
        gain = 0.48
        s0 = max(0, int(round(st * sr)))
        s1 = min(n_samples, s0 + len(sfx))
        if s1 > s0:
            chunk = sfx[: s1 - s0] * gain
            mix[s0:s1, 0] += chunk * (1.0 - max(0.0, pan))
            mix[s0:s1, 1] += chunk * (1.0 + min(0.0, pan))

    # Overlay subtle wooden wheel roll during drive-off
    roll_dur = max(0.2, total_video_sec - drive_start)
    if roll_dur > 0.25:
        roll = build_wheel_roll_sfx(roll_dur, sr, rng)
        r0 = max(0, int(round(drive_start * sr)))
        r1 = min(n_samples, r0 + len(roll))
        if r1 > r0:
            r_chunk = roll[: r1 - r0] * 0.24
            mix[r0:r1, 0] += r_chunk
            mix[r0:r1, 1] += r_chunk

    # Gentle soft-clipping limiter to prevent clipping
    mix = np.tanh(mix * 1.15) * 0.94
    _write_wav_stereo(out_wav, sr, mix.astype(np.float32))
    return out_wav
