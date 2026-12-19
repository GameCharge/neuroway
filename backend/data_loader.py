"""
Universal EEG Data Loader + Realistic Biophysical Demo Dataset Generator.
Supports:
  - .edf / .fif (via MNE)
  - .csv (auto-detects numeric channel columns and optional time/state columns)
  - .npy (2D array: channels x samples or samples x channels)
  - Built-in realistic synthetic EEG archive (5 subjects x 3 states) with genuine
    1/f pink noise, Individual Alpha Frequency (IAF), beta/theta dynamics, and
    inter-channel coherence so every module works out-of-the-box before the hackathon.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .dsp import preprocess_eeg

DEFAULT_CHANNELS = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]
STATE_NAMES = ["relax", "focus", "load"]

# Distinct biometric profiles for 5 demo subjects (different IAF, 1/f slope, asymmetry)
DEMO_SUBJECT_PROFILES = {
    "Subject_01": {"name": "Анна К. (S01)", "iaf": 9.2, "slope": 1.45, "beta_base": 1.0, "asym": 0.18, "conn": 0.65},
    "Subject_02": {"name": "Дмитрий В. (S02)", "iaf": 10.1, "slope": 1.75, "beta_base": 1.25, "asym": -0.14, "conn": 0.52},
    "Subject_03": {"name": "Мария С. (S03)", "iaf": 11.4, "slope": 1.30, "beta_base": 0.90, "asym": 0.25, "conn": 0.74},
    "Subject_04": {"name": "Алексей М. (S04)", "iaf": 8.7, "slope": 1.95, "beta_base": 1.35, "asym": -0.22, "conn": 0.44},
    "Subject_05": {"name": "Елена Р. (S05)", "iaf": 10.8, "slope": 1.60, "beta_base": 1.10, "asym": 0.08, "conn": 0.60},
}


@dataclass
class EEGRecording:
    recording_id: str
    title: str
    subject_id: str
    fs: float
    channels: list[str]
    raw_data: np.ndarray  # shape: (n_channels, n_samples)
    state_timeline: Optional[list[str]] = None  # per-sample or per-second state label
    attention_timeline: Optional[np.ndarray] = None
    load_timeline: Optional[np.ndarray] = None
    is_synthetic: bool = False
    metadata: dict = field(default_factory=dict)


def _generate_colored_noise(n_samples: int, fs: float, beta_exp: float, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic 1/f^beta aperiodic EEG background noise via FFT shaping."""
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0.5
    scale[nonzero] = 1.0 / (freqs[nonzero] ** (beta_exp / 2.0))
    scale[0] = 0.0
    colored = np.fft.irfft(spec * scale, n=n_samples)
    colored = colored / (np.std(colored) + 1e-9)
    return colored


def generate_biophysical_eeg(
    recording_id: str,
    title: str,
    subject_id: str,
    duration_sec: float = 36.0,
    fs: float = 250.0,
    state_schedule: Optional[list[tuple[float, str]]] = None,
    seed: int = 42,
    is_synthetic: bool = False,
) -> EEGRecording:
    """
    Generate realistic multi-channel EEG with:
      - 1/f^beta aperiodic background (subject-specific)
      - Individual Alpha Frequency (IAF) with smooth amplitude modulation
      - Beta (16-24 Hz), Theta (5-7 Hz), Delta (1.5-3 Hz), Gamma (34-40 Hz)
      - Inter-channel functional coherence & hemispheric asymmetry
      - Ground-truth state, attention, and cognitive load curves
    """
    rng = np.random.default_rng(seed)
    profile = DEMO_SUBJECT_PROFILES.get(
        subject_id,
        {"name": subject_id, "iaf": 10.0, "slope": 1.6, "beta_base": 1.0, "asym": 0.0, "conn": 0.55},
    )

    n_ch = len(DEFAULT_CHANNELS)
    n_samples = int(duration_sec * fs)
    t = np.arange(n_samples) / fs

    if state_schedule is None:
        third = duration_sec / 3.0
        state_schedule = [(third, "relax"), (2 * third, "focus"), (duration_sec + 1.0, "load")]

    # Build smooth per-sample target envelopes for alpha, beta, theta, attention, load
    alpha_env = np.zeros(n_samples)
    beta_env = np.zeros(n_samples)
    theta_env = np.zeros(n_samples)
    att_true = np.zeros(n_samples)
    load_true = np.zeros(n_samples)
    state_per_sample: list[str] = []

    for i, ti in enumerate(t):
        st = state_schedule[-1][1]
        for end_t, label in state_schedule:
            if ti < end_t:
                st = label
                break
        state_per_sample.append(st)
        if st == "relax":
            alpha_env[i] = 2.6
            beta_env[i] = 0.55 * profile["beta_base"]
            theta_env[i] = 0.9
            att_true[i] = 0.28
            load_true[i] = 0.20
        elif st == "focus":
            alpha_env[i] = 0.95
            beta_env[i] = 1.95 * profile["beta_base"]
            theta_env[i] = 0.75
            att_true[i] = 0.82
            load_true[i] = 0.58
        else:  # load
            alpha_env[i] = 0.55
            beta_env[i] = 2.35 * profile["beta_base"]
            theta_env[i] = 1.85
            att_true[i] = 0.64
            load_true[i] = 0.88

    # Smooth transitions (2.5-second Gaussian-like moving average)
    kernel_len = max(int(2.5 * fs), 11)
    kernel = np.hanning(kernel_len)
    kernel /= kernel.sum()
    alpha_env = np.convolve(alpha_env, kernel, mode="same")
    beta_env = np.convolve(beta_env, kernel, mode="same")
    theta_env = np.convolve(theta_env, kernel, mode="same")
    att_true = np.clip(np.convolve(att_true, kernel, mode="same") + 0.04 * np.sin(2 * np.pi * 0.11 * t), 0.05, 0.98)
    load_true = np.clip(np.convolve(load_true, kernel, mode="same") + 0.04 * np.cos(2 * np.pi * 0.08 * t), 0.05, 0.98)

    # Organic slow breathing modulation
    breath = 1.0 + 0.18 * np.sin(2 * np.pi * 0.17 * t + rng.uniform(0, 6.28))
    alpha_env *= breath
    beta_env *= 1.0 + 0.15 * np.sin(2 * np.pi * 0.23 * t + rng.uniform(0, 6.28))

    # Shared cortical carrier (drives inter-channel connectivity)
    iaf = profile["iaf"]
    # Slight frequency drift around IAF
    iaf_phase = 2 * np.pi * np.cumsum(iaf + 0.25 * np.sin(2 * np.pi * 0.07 * t)) / fs
    shared_alpha = np.sin(iaf_phase)
    shared_beta = 0.65 * np.sin(2 * np.pi * 18.5 * t + rng.uniform(0, 6.28)) + 0.45 * np.sin(
        2 * np.pi * 23.0 * t + rng.uniform(0, 6.28)
    )
    shared_theta = np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 6.28))
    shared_gamma = np.sin(2 * np.pi * 36.0 * t + rng.uniform(0, 6.28))

    eeg = np.zeros((n_ch, n_samples), dtype=np.float64)
    conn = profile["conn"]
    asym = profile["asym"]

    for ch in range(n_ch):
        bg = _generate_colored_noise(n_samples, fs, profile["slope"], rng) * 1.15
        ind_alpha = np.sin(iaf_phase + rng.uniform(-0.6, 0.6))
        ind_beta = np.sin(2 * np.pi * (17.0 + ch * 1.1) * t + rng.uniform(0, 6.28))
        ind_theta = np.sin(2 * np.pi * (5.5 + ch * 0.25) * t + rng.uniform(0, 6.28))

        # Topographic realism: occipital O1/O2 stronger alpha, frontal Fp1/Fp2 stronger theta/beta
        topo_alpha = 1.35 if ch in (4, 5) else (0.85 if ch in (0, 1) else 1.0)
        topo_beta = 1.25 if ch in (0, 1, 2, 3) else 0.85
        hemi_mod = (1.0 + asym) if (ch % 2 == 1) else (1.0 - asym)

        a_sig = (conn * shared_alpha + (1.0 - conn) * ind_alpha) * alpha_env * topo_alpha * hemi_mod
        b_sig = (conn * shared_beta + (1.0 - conn) * ind_beta) * beta_env * topo_beta
        th_sig = (0.5 * shared_theta + 0.5 * ind_theta) * theta_env
        g_sig = shared_gamma * (0.25 * beta_env)

        # Combine into microvolt-like scale (~10-40 uV)
        eeg[ch] = 12.0 * (bg + a_sig + b_sig + th_sig + g_sig)

    eeg = preprocess_eeg(eeg, fs=fs)

    return EEGRecording(
        recording_id=recording_id,
        title=title,
        subject_id=subject_id,
        fs=fs,
        channels=list(DEFAULT_CHANNELS),
        raw_data=eeg,
        state_timeline=state_per_sample,
        attention_timeline=att_true,
        load_timeline=load_true,
        is_synthetic=is_synthetic,
        metadata={"profile": profile, "duration_sec": duration_sec},
    )


def build_demo_archive() -> list[EEGRecording]:
    """Build a diverse 10-recording demo archive across 5 subjects (2 sessions each)."""
    recordings: list[EEGRecording] = []
    schedules = [
        [(12.0, "relax"), (24.0, "focus"), (37.0, "load")],
        [(10.0, "focus"), (22.0, "load"), (37.0, "relax")],
    ]
    for s_idx, (subj_id, prof) in enumerate(DEMO_SUBJECT_PROFILES.items()):
        for sess_idx, sched in enumerate(schedules):
            rec_id = f"{subj_id}_sess{sess_idx + 1}"
            title = f"{prof['name']} — Сессия {sess_idx + 1}"
            rec = generate_biophysical_eeg(
                recording_id=rec_id,
                title=title,
                subject_id=subj_id,
                duration_sec=36.0,
                fs=250.0,
                state_schedule=sched,
                seed=100 + s_idx * 17 + sess_idx * 5,
            )
            recordings.append(rec)
    return recordings


def load_uploaded_eeg(
    filename: str,
    content: bytes,
    fs: float = 250.0,
    subject_id: str = "Uploaded_User",
) -> EEGRecording:
    """
    Universal loader for hackathon day!
    Supports .csv, .npy, .edf, .fif.
    """
    ext = Path(filename).suffix.lower()
    channels: list[str] = []
    state_timeline = None

    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(content))
        # Detect optional state/label column
        for col in df.columns:
            if col.lower() in ("state", "label", "class", "condition"):
                state_timeline = df[col].astype(str).tolist()
                break
        # Numeric EEG channel columns (exclude time/index/label)
        drop_keywords = ("time", "timestamp", "index", "unnamed", "state", "label", "class", "subject", "id")
        eeg_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            and not any(k in c.lower() for k in drop_keywords)
        ]
        if not eeg_cols:
            eeg_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not eeg_cols:
            raise ValueError("CSV does not contain numeric EEG channel columns.")
        channels = [str(c) for c in eeg_cols]
        raw = df[eeg_cols].to_numpy(dtype=np.float64).T  # (n_ch, n_samples)

        # Try to infer fs from time column if present
        for col in df.columns:
            if col.lower() in ("time", "timestamp", "t", "sec"):
                t_vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
                if len(t_vals) > 5:
                    dt = float(np.median(np.diff(t_vals)))
                    if 0.0005 < dt < 0.2:
                        fs = round(1.0 / dt, 1)
                break

    elif ext == ".npy":
        arr = np.load(io.BytesIO(content), allow_pickle=False)
        if arr.ndim == 1:
            raw = arr[np.newaxis, :]
        elif arr.ndim == 2:
            raw = arr if arr.shape[0] <= arr.shape[1] else arr.T
        else:
            raise ValueError(f"Unsupported .npy shape: {arr.shape}")
        channels = [f"Ch{i + 1}" for i in range(raw.shape[0])]

    elif ext == ".npz":
        with np.load(io.BytesIO(content), allow_pickle=False) as d:
            raw = np.asarray(d["x"], dtype=np.float64)
            if raw.ndim == 1:
                raw = raw[np.newaxis, :]
            if "fs" in d:
                fs = float(d["fs"])
            if "channels" in d:
                channels = [str(c) for c in d["channels"].tolist()]
            else:
                channels = [f"Ch{i + 1}" for i in range(raw.shape[0])]

    elif ext in (".edf", ".fif"):
        import tempfile
        import mne

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            if ext == ".edf":
                mne_raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
            else:
                mne_raw = mne.io.read_raw_fif(tmp_path, preload=True, verbose=False)
            mne_raw.pick("eeg")
            fs = float(mne_raw.info["sfreq"])
            channels = list(mne_raw.ch_names)
            raw = mne_raw.get_data() * 1e6  # Volts -> microvolts
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. Use .csv, .edf, .fif, or .npy.")

    # Limit extremely long files to 5 minutes for responsive real-time web demo
    max_samples = int(fs * 300)
    if raw.shape[1] > max_samples:
        raw = raw[:, :max_samples]
        if state_timeline is not None:
            state_timeline = state_timeline[:max_samples]

    clean = preprocess_eeg(raw, fs=fs)
    rec_id = f"upload_{Path(filename).stem}"
    return EEGRecording(
        recording_id=rec_id,
        title=f"Загружено: {filename}",
        subject_id=subject_id,
        fs=fs,
        channels=channels,
        raw_data=clean,
        state_timeline=state_timeline,
        is_synthetic=False,
        metadata={"filename": filename, "duration_sec": round(clean.shape[1] / fs, 2)},
    )


def find_hackathon_root() -> Optional[Path]:
    """Locate the NeuroArt hackathon dataset folder if present on disk."""
    import os

    candidates = []
    env_p = os.environ.get("NEUROART_DATA_DIR")
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        Path(__file__).resolve().parent.parent / "data",
        Path(r"C:\Users\Евгений\OneDrive\Рабочий стол\Слайдер NeuroArt"),
    ])
    for p in candidates:
        if (p / "NeuroArt_Module_1" / "01_Visual_Audio" / "art.csv").exists():
            return p
    return None


def load_hackathon_dataset() -> Optional[dict]:
    """
    Load real NeuroArt hackathon datasets (Modules 1, 2, 3):
      - recordings: 5 real 30s Module 1 recordings (art.csv) + 4 real 20s Module 2 history recordings
      - states_windows: 210 labeled 2s windows (train+val) from Module 2 states.csv (rest/focus/movie)
      - archive_windows: 180 labeled 2s windows (train+val) from Module 3 archive.csv
    Returns None if dataset folder is not found (caller falls back to build_demo_archive).
    """
    import csv
    import json

    root = find_hackathon_root()
    if root is None:
        return None

    m1 = root / "NeuroArt_Module_1" / "01_Visual_Audio"
    m2 = root / "NeuroArt_Module_2" / "02_Analytics"
    m3 = root / "NeuroArt_Module_3" / "03_Archive_Synthesis"

    recordings: list[EEGRecording] = []
    split_labels = {
        "test": "Тест",
        "validation": "Валидация",
        "demo": "Эталон",
        "train": "Обучение",
    }
    test_idx = 0
    with open(m1 / "art.csv", encoding="utf-8-sig") as f:
        art_rows = list(csv.DictReader(f))
    # Put test records first so NeuroWay opens directly on real hackathon test EEG!
    order_priority = {"test": 0, "validation": 1, "demo": 2, "train": 3}
    art_rows.sort(key=lambda r: order_priority.get(r["split"], 9))

    for r in art_rows:
        rid = r["record_id"]
        sp = r["split"]
        with np.load(m1 / "data" / f"{rid}.npz", allow_pickle=False) as d:
            raw = d["x"].astype(np.float64)
            fs = float(d["fs"])
            ch = [str(c) for c in d["channels"].tolist()]
        if sp == "test":
            test_idx += 1
            title = f"ЭЭГ Хакатон · Тест #{test_idx} ({rid[:6]})"
        else:
            title = f"ЭЭГ Хакатон · {split_labels.get(sp, sp)} ({rid[:6]})"
        recordings.append(
            EEGRecording(
                recording_id=f"art_{rid}",
                title=title,
                subject_id=f"Art_{rid[:6]}",
                fs=fs,
                channels=ch,
                raw_data=raw,
                is_synthetic=False,
                metadata={"split": sp, "source": "module_1_art"},
            )
        )

    # Also load 4 real 20s validation recordings from Module 2 history.csv
    if (m2 / "history.csv").exists() and (m2 / "scale.json").exists():
        with open(m2 / "scale.json", encoding="utf-8") as f:
            L, H = json.load(f)
        seen_q = set()
        with open(m2 / "history.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["split"] != "validation" or r["query_id"] in seen_q:
                    continue
                seen_q.add(r["query_id"])
                qid = r["query_id"]
                with np.load(m2 / "data" / f"{qid}.npz", allow_pickle=False) as d:
                    raw = d["x"].astype(np.float64)
                    fs = float(d["fs"])
                    ch = [str(c) for c in d["channels"].tolist()]
                recordings.append(
                    EEGRecording(
                        recording_id=f"hist_{qid}",
                        title=f"ЭЭГ Прогноз · Валидация ({qid[:6]})",
                        subject_id=f"Hist_{qid[:6]}",
                        fs=fs,
                        channels=ch,
                        raw_data=raw,
                        is_synthetic=False,
                        metadata={"split": "validation", "source": "module_2_history", "scale": [L, H]},
                    )
                )

    # Load Module 2 states.csv (train + validation labeled 2s windows)
    states_windows = []
    if (m2 / "states.csv").exists():
        with open(m2 / "states.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["split"] not in ("train", "validation"):
                    continue
                wid = r["window_id"]
                with np.load(m2 / "data" / f"{wid}.npz", allow_pickle=False) as d:
                    win = d["x"].astype(np.float64)
                    fs = float(d["fs"])
                states_windows.append({
                    "window_id": wid,
                    "split": r["split"],
                    "state": r["state"],
                    "group": f"Subj_{r['group'][:6]}",
                    "data": win,
                    "fs": fs,
                })

    # Load Module 3 archive.csv (train + validation labeled 2s windows)
    archive_windows = []
    if (m3 / "archive.csv").exists():
        with open(m3 / "archive.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["split"] not in ("train", "validation"):
                    continue
                fid = r["id"]
                with np.load(m3 / "data" / f"{fid}.npz", allow_pickle=False) as d:
                    win = d["x"].astype(np.float64)
                    fs = float(d["fs"])
                archive_windows.append({
                    "id": fid,
                    "split": r["split"],
                    "role": r["role"],
                    "subject_id": f"Subj_{r['subject'][:6]}",
                    "condition": r["condition"],
                    "data": win,
                    "fs": fs,
                })

    return {
        "recordings": recordings,
        "states_windows": states_windows,
        "archive_windows": archive_windows,
    }
