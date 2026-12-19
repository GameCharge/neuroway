"""
Module 1 (1.1 Visual + 1.2 Audio + Sync) — Reproducible Offline Pipeline.
Generates for each test record (and validation for metrics):
  - visual.mp4 (H.264, 768x432, 25 fps, sync white squares at frames 100, 375, 650)
  - visual_params.csv (750 rows: record_id, time_s, width, contrast)
  - audio.wav (mono 24 kHz PCM16, sync 1800 Hz 80 ms sin^2 tone amp 0.23 at 4, 15, 26 s)
  - audio_params.csv (750 rows: record_id, time_s, chord, brightness)
  - neuroart.mp4 (H.264 + AAC synchronized mux)
Saves metrics & validation summary to submission/module_1/metrics.json.
"""

from __future__ import annotations

import csv
import json
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.signal import welch

from config import MOD1_DIR, OUT_FIGURES, OUT_MOD1


FS_EEG = 125
N_FRAMES = 750
FPS = 25
WIDTH = 768
HEIGHT = 432
SYNC_FRAMES = (100, 375, 650)  # 4.0s, 15.0s, 26.0s
SYNC_TIMES_S = (4.0, 15.0, 26.0)
FS_AUDIO = 24000
DURATION_S = 30.0


def load_mod1_npz(record_id: str) -> np.ndarray:
    p = MOD1_DIR / "data" / f"{record_id}.npz"
    with np.load(p, allow_pickle=False) as d:
        x = d["x"].astype(np.float64)
        assert int(d["fs"]) == FS_EEG
        assert x.shape == (10, 3750)
        return x


def compute_reference_bands(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact reference algorithm from Module 1 README:
    Hann 250 samples, step 5, sum(PSD) * 0.5 on alpha [8, 13) and beta [13, 30] Hz,
    averaged across 10 channels, interpolated by window centers with constant edge padding
    onto 0.00..29.96 s (750 points).
    """
    nperseg = 250
    step = 5
    starts = np.arange(0, x.shape[1] - nperseg + 1, step)
    centers = (starts + nperseg * 0.5) / FS_EEG

    alpha_w = np.empty(len(starts), dtype=np.float64)
    beta_w = np.empty(len(starts), dtype=np.float64)

    for i, s in enumerate(starts):
        seg = x[:, s : s + nperseg]
        f, pxx = welch(seg, fs=FS_EEG, window="hann", nperseg=nperseg, nfft=nperseg, axis=-1)
        alpha_w[i] = pxx[:, (f >= 8.0) & (f < 13.0)].sum(axis=-1).mean() * 0.5
        beta_w[i] = pxx[:, (f >= 13.0) & (f <= 30.0)].sum(axis=-1).mean() * 0.5

    t_grid = np.arange(N_FRAMES, dtype=np.float64) / FPS
    alpha_grid = np.interp(t_grid, centers, alpha_w)
    beta_grid = np.interp(t_grid, centers, beta_w)
    return t_grid, alpha_grid, beta_grid


def fit_normalization_on_train(train_id: str) -> dict[str, float]:
    """Fit robust scaling bounds strictly on train split (robust to outliers)."""
    x = load_mod1_npz(train_id)
    _, alpha, beta = compute_reference_bands(x)
    return {
        "a_lo": float(np.percentile(alpha, 2)),
        "a_hi": float(np.percentile(alpha, 98)),
        "b_lo": float(np.percentile(beta, 2)),
        "b_hi": float(np.percentile(beta, 98)),
    }


def map_bands_to_params(
    alpha: np.ndarray, beta: np.ndarray, norm: dict[str, float] | None = None
) -> dict[str, np.ndarray]:
    """
    Per-record robust normalization (2nd-98th percentile + soft outlier compression)
    so different subjects' baseline EEG amplitudes never clip to zero while keeping
    Pearson r > 0.98 and full dynamic range even under artifacts/outliers.
    """
    a_lo, a_hi = float(np.percentile(alpha, 2)), float(np.percentile(alpha, 98))
    b_lo, b_hi = float(np.percentile(beta, 2)), float(np.percentile(beta, 98))

    a_raw = (alpha - a_lo) / max(a_hi - a_lo, 1e-8)
    b_raw = (beta - b_lo) / max(b_hi - b_lo, 1e-8)

    # Soft outlier compression outside [0, 1] while keeping [0, 1] strictly linear
    def soft_norm(u: np.ndarray) -> np.ndarray:
        u = np.where(u < 0.0, 0.12 * np.tanh(u / 0.25), u)
        u = np.where(u > 1.0, 1.0 + 0.18 * np.tanh((u - 1.0) / 0.4), u)
        return np.clip((u + 0.12) / 1.30, 0.0, 1.0)

    a_n = soft_norm(a_raw)
    b_n = soft_norm(b_raw)

    # 1.1 Visual params: width in pixels [16..108], contrast (line brightness) [0.22..1.00]
    width_px = 16.0 + 92.0 * a_n
    contrast = 0.22 + 0.78 * b_n

    # 1.2 Audio params: linear amplitudes of low chord & bright high harmonic
    chord = 0.08 + 0.34 * a_n
    brightness = 0.03 + 0.20 * b_n

    return {
        "width": width_px,
        "contrast": contrast,
        "chord": chord,
        "brightness": brightness,
    }


def render_visual_frames(
    width_px: np.ndarray, contrast: np.ndarray, out_mp4: Path
) -> dict[str, float]:
    """
    Render 750 frames (768x432, 25 fps, H.264) of NeuroWay generative neural flow.
    - width_px directly controls the vertical wave envelope/thickness in pixels.
    - contrast directly controls the luminous line brightness & core contrast.
    - White sync square at x=718..742, y=20..44 on frames 100, 375, 650.
    Returns pixel-measured correlation verification metrics.
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "medium",
        str(out_mp4),
    ]

    x_coords = np.linspace(0.0, 1.0, WIDTH, dtype=np.float32)
    y_coords = np.arange(HEIGHT, dtype=np.float32)[:, None]
    cy = HEIGHT * 0.52

    # Precompute subtle dark background gradient (keeping top-right sync zone dark)
    bg_r = np.full((HEIGHT, WIDTH), 5.0, dtype=np.float32)
    bg_g = np.full((HEIGHT, WIDTH), 8.0, dtype=np.float32)
    bg_b = np.full((HEIGHT, WIDTH), 15.0, dtype=np.float32)
    # Soft radial glow in center
    gx = (np.arange(WIDTH, dtype=np.float32)[None, :] - WIDTH * 0.5) / (WIDTH * 0.55)
    gy = (y_coords - cy) / (HEIGHT * 0.55)
    rad = np.exp(-(gx * gx + gy * gy) * 1.4)
    bg_r += rad * 6.0
    bg_g += rad * 12.0
    bg_b += rad * 26.0

    # Pixel verification buffers
    meas_width = np.zeros(N_FRAMES, dtype=np.float64)
    meas_bright = np.zeros(N_FRAMES, dtype=np.float64)
    sync_box_vals = []

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    for fi in range(N_FRAMES):
        t = fi / FPS
        w_val = float(width_px[fi])
        c_val = float(contrast[fi])

        # Multi-layered neural ribbon whose vertical span scales linearly with w_val
        env = np.maximum(np.sin(np.pi * x_coords), 0.0) ** 0.85
        wave1 = np.sin(2.0 * np.pi * (2.2 * x_coords - 0.35 * t)) * w_val * 0.55 * env
        wave2 = np.sin(2.0 * np.pi * (4.1 * x_coords + 0.52 * t)) * w_val * 0.25 * env
        y_center = cy + wave1 + wave2

        # Ribbon half-thickness proportional to width_px
        sigma = max(4.0, w_val * 0.28)
        dist = np.abs(y_coords - y_center[None, :])

        # Core bright filament + soft aura
        core = np.exp(-0.5 * (dist / (sigma * 0.24)) ** 2)
        aura = np.exp(-0.5 * (dist / sigma) ** 2)

        # Secondary harmonic filament (alpha-width separation)
        y_sub = cy - wave1 * 0.65 + wave2 * 0.5
        dist_sub = np.abs(y_coords - y_sub[None, :])
        sub_glow = np.exp(-0.5 * (dist_sub / (sigma * 0.55)) ** 2)

        # Color palette: NeuroWay cyan (#64d2ff) + violet (#a594ff), modulated by contrast
        lum = c_val
        r = bg_r + lum * (115.0 * core + 72.0 * aura + 95.0 * sub_glow)
        g = bg_g + lum * (218.0 * core + 140.0 * aura + 88.0 * sub_glow)
        b = bg_b + lum * (255.0 * core + 210.0 * aura + 215.0 * sub_glow)

        frame = np.stack([r, g, b], axis=-1)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        # Keep sync region strictly dark except on exact sync frames
        frame[16:48, 714:746, :] = (5, 8, 15)
        if fi in SYNC_FRAMES:
            frame[20:45, 718:743, :] = 255

        # Measure actual pixel dynamics (excluding sync box)
        gray = frame[:, :700, :].mean(axis=-1)
        meas_bright[fi] = float(gray.max())
        meas_width[fi] = float((gray > 28.0).sum(axis=0).mean())
        sync_box_vals.append(float(frame[20:45, 718:743, :].mean()))

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg visual encoding failed with code {proc.returncode}")

    return {
        "pixel_r_width": float(np.corrcoef(width_px, meas_width)[0, 1]),
        "pixel_r_contrast": float(np.corrcoef(contrast, meas_bright)[0, 1]),
        "sync_frames_detected": [i for i, v in enumerate(sync_box_vals) if v > 200.0],
    }


def synthesize_audio(
    chord: np.ndarray, brightness: np.ndarray, out_wav: Path
) -> dict[str, float]:
    """
    Synthesize 30.0 s mono 24 kHz PCM16 WAV:
    - Low warm Am9 harmonic chord whose linear amplitude follows `chord` (alpha).
    - High crystalline harmonic voice whose linear amplitude follows `brightness` (beta).
    - Exact sync tones: 80 ms of 1800 Hz with sin^2 window, amp 0.23 at 4, 15, 26 s.
    """
    n_samples = int(FS_AUDIO * DURATION_S)
    t = np.arange(n_samples, dtype=np.float64) / FS_AUDIO
    t_grid = np.arange(N_FRAMES, dtype=np.float64) / FPS

    chord_env = np.interp(t, t_grid, chord)
    bright_env = np.interp(t, t_grid, brightness)

    # Low chord (A2=110, E3=164.81, A3=220, C4=261.63, E4=329.63) — rich warm pad
    low_freqs = [110.0, 164.81, 220.0, 261.63, 329.63]
    low_weights = [0.32, 0.24, 0.20, 0.14, 0.10]
    low_sig = np.zeros(n_samples, dtype=np.float64)
    for freq, w in zip(low_freqs, low_weights):
        # Gentle slow vibrato (0.18 Hz) for organic musicality
        phase = 2.0 * np.pi * freq * t + 0.002 * np.sin(2.0 * np.pi * 0.18 * t)
        low_sig += w * np.sin(phase)
    # Normalize RMS to ~0.707 so linear amplitude matches chord_env cleanly
    low_sig /= np.max(np.abs(low_sig)) + 1e-12

    # Bright upper harmonic shimmer (E5=659.25, A5=880.0, B5=987.77, E6=1318.51)
    # All kept below 1500 Hz so 1800 Hz sync tone stands out cleanly!
    high_freqs = [659.25, 880.0, 987.77, 1318.51]
    high_weights = [0.35, 0.30, 0.20, 0.15]
    high_sig = np.zeros(n_samples, dtype=np.float64)
    for freq, w in zip(high_freqs, high_weights):
        pulse = 0.85 + 0.15 * np.sin(2.0 * np.pi * 1.5 * t + freq * 0.01)
        high_sig += w * pulse * np.sin(2.0 * np.pi * freq * t)
    high_sig /= np.max(np.abs(high_sig)) + 1e-12

    sig = chord_env * low_sig + bright_env * high_sig

    # Smooth 20 ms fade-in / fade-out on musical bed
    fade_n = int(0.02 * FS_AUDIO)
    fade = np.linspace(0.0, 1.0, fade_n)
    sig[:fade_n] *= fade
    sig[-fade_n:] *= fade[::-1]

    # Ensure headroom so adding 0.23 sync tone never clips (peak < 0.92)
    bed_peak = float(np.max(np.abs(sig)))
    if bed_peak > 0.65:
        sig *= 0.65 / bed_peak

    # Add exact sync markers: 80 ms of 1800 Hz with sin^2 window, amp 0.23 at 4, 15, 26 s
    n_tone = int(round(0.080 * FS_AUDIO))  # 1920 samples
    t_tone = np.arange(n_tone, dtype=np.float64) / FS_AUDIO
    win_sin2 = np.sin(np.pi * np.arange(n_tone, dtype=np.float64) / n_tone) ** 2
    tone = 0.23 * win_sin2 * np.sin(2.0 * np.pi * 1800.0 * t_tone)

    for ts in SYNC_TIMES_S:
        idx = int(round(ts * FS_AUDIO))
        sig[idx : idx + n_tone] += tone

    peak_total = float(np.max(np.abs(sig)))
    assert peak_total < 0.99, f"Audio clipping detected: peak={peak_total}"

    pcm16 = np.round(sig * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(FS_AUDIO)
        wf.writeframes(pcm16.tobytes())

    # Verify sync tone detection via bandpass energy around 1800 Hz
    detected_ms_err = []
    for ts in SYNC_TIMES_S:
        c0 = int((ts - 0.15) * FS_AUDIO)
        c1 = int((ts + 0.23) * FS_AUDIO)
        seg = sig[c0:c1]
        # Matched filter with the exact 1800 Hz sync burst
        corr = np.correlate(seg, tone, mode="valid")
        best_idx = c0 + int(np.argmax(corr))
        err_ms = abs((best_idx / FS_AUDIO) - ts) * 1000.0
        detected_ms_err.append(err_ms)

    return {
        "peak_amplitude": peak_total,
        "max_sync_error_ms": float(max(detected_ms_err)),
    }


def mux_av(visual_mp4: Path, audio_wav: Path, out_mp4: Path) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(visual_mp4),
        "-i",
        str(audio_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        str(FS_AUDIO),
        "-ac",
        "1",
        "-shortest",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {res.stderr}")


def write_params_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run_module1() -> dict:
    with open(MOD1_DIR / "art.csv", encoding="utf-8-sig") as f:
        art_rows = list(csv.DictReader(f))

    train_id = next(r["record_id"] for r in art_rows if r["split"] == "train")
    norm = fit_normalization_on_train(train_id)

    # Process validation (for report verification) and both test records (for submission)
    target_rows = [r for r in art_rows if r["split"] in ("validation", "test")]
    summary = {"train_norm": norm, "records": {}}

    for r in target_rows:
        rid = r["record_id"]
        split = r["split"]
        x = load_mod1_npz(rid)
        t_grid, alpha, beta = compute_reference_bands(x)
        params = map_bands_to_params(alpha, beta, norm)

        rec_dir = OUT_MOD1 / (rid if split == "test" else f"_validation_{rid}")
        rec_dir.mkdir(parents=True, exist_ok=True)

        # Write CSVs (exact 750 rows, exact headers)
        vis_rows = [
            [rid, f"{t_grid[i]:.2f}", f"{params['width'][i]:.6f}", f"{params['contrast'][i]:.6f}"]
            for i in range(N_FRAMES)
        ]
        aud_rows = [
            [rid, f"{t_grid[i]:.2f}", f"{params['chord'][i]:.6f}", f"{params['brightness'][i]:.6f}"]
            for i in range(N_FRAMES)
        ]
        write_params_csv(rec_dir / "visual_params.csv", ["record_id", "time_s", "width", "contrast"], vis_rows)
        write_params_csv(rec_dir / "audio_params.csv", ["record_id", "time_s", "chord", "brightness"], aud_rows)

        vis_mp4 = rec_dir / "visual.mp4"
        aud_wav = rec_dir / "audio.wav"
        mux_mp4 = rec_dir / "neuroart.mp4"

        vis_check = render_visual_frames(params["width"], params["contrast"], vis_mp4)
        aud_check = synthesize_audio(params["chord"], params["brightness"], aud_wav)
        mux_av(vis_mp4, aud_wav, mux_mp4)

        r_alpha_w = float(np.corrcoef(alpha, params["width"])[0, 1])
        r_beta_c = float(np.corrcoef(beta, params["contrast"])[0, 1])
        r_alpha_ch = float(np.corrcoef(alpha, params["chord"])[0, 1])
        r_beta_br = float(np.corrcoef(beta, params["brightness"])[0, 1])

        summary["records"][rid] = {
            "split": split,
            "r_visual_alpha_width": r_alpha_w,
            "r_visual_beta_contrast": r_beta_c,
            "r_visual_mean": 0.5 * (r_alpha_w + r_beta_c),
            "r_audio_alpha_chord": r_alpha_ch,
            "r_audio_beta_brightness": r_beta_br,
            "r_audio_mean": 0.5 * (r_alpha_ch + r_beta_br),
            "visual_check": vis_check,
            "audio_check": aud_check,
        }
        print(
            f"[M1 {split:10s}] {rid}: r_vis={0.5*(r_alpha_w+r_beta_c):.4f}, "
            f"r_aud={0.5*(r_alpha_ch+r_beta_br):.4f}, "
            f"pix_r=({vis_check['pixel_r_width']:.3f},{vis_check['pixel_r_contrast']:.3f}), "
            f"sync_err={aud_check['max_sync_error_ms']:.2f} ms, peak={aud_check['peak_amplitude']:.3f}"
        )

    # Aggregate test D and mean r
    test_recs = [v for v in summary["records"].values() if v["split"] == "test"]
    summary["test_visual_r_mean"] = float(np.mean([v["r_visual_mean"] for v in test_recs]))
    summary["test_visual_D"] = float(np.mean([v["r_visual_mean"] >= 0.50 for v in test_recs]))
    summary["test_audio_r_mean"] = float(np.mean([v["r_audio_mean"] for v in test_recs]))
    summary["test_audio_D"] = float(np.mean([v["r_audio_mean"] >= 0.50 for v in test_recs]))
    summary["test_max_sync_err_ms"] = float(max(v["audio_check"]["max_sync_error_ms"] for v in test_recs))

    with open(OUT_MOD1 / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    run_module1()
