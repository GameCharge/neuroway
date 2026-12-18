"""
Biophysical EEG Digital Signal Processing (DSP) Core.
Handles filtering, Welch PSD, band powers, Individual Alpha Frequency (IAF),
aperiodic 1/f spectral slope, Hjorth parameters, spectral entropy,
inter-channel functional connectivity, and sliding-window timeline extraction.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

BAND_NAMES = list(BANDS.keys())


def preprocess_eeg(
    data: np.ndarray,
    fs: float,
    notch_freq: float = 50.0,
    lowcut: float = 0.5,
    highcut: float = 45.0,
) -> np.ndarray:
    """
    Preprocess raw EEG array of shape (n_channels, n_samples).
    Applies DC removal, 50 Hz notch filter (Russia/EU mains), and 0.5-45 Hz bandpass.
    """
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 1:
        x = x[np.newaxis, :]

    # Replace NaNs/Infs safely
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    # Remove DC offset per channel
    x = x - np.mean(x, axis=1, keepdims=True)

    nyq = 0.5 * fs
    # Notch filter at 50 Hz if Nyquist allows
    if notch_freq > 0 and notch_freq < nyq - 1.0 and x.shape[1] > 15:
        b_n, a_n = signal.iirnotch(notch_freq / nyq, Q=30.0)
        x = signal.filtfilt(b_n, a_n, x, axis=1)

    # Bandpass filter
    hi = min(highcut, nyq - 1.0)
    lo = max(lowcut, 0.1)
    if hi > lo and x.shape[1] > 27:
        sos = signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        x = signal.sosfiltfilt(sos, x, axis=1)

    return x


def compute_psd(window: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch PSD for window of shape (n_channels, n_samples)."""
    n_samples = window.shape[1]
    nperseg = min(n_samples, int(fs * 2))
    nperseg = max(nperseg, min(64, n_samples))
    freqs, psd = signal.welch(window, fs=fs, nperseg=nperseg, axis=1)
    return freqs, np.maximum(psd, 1e-12)


def compute_band_powers(freqs: np.ndarray, psd: np.ndarray) -> dict[str, np.ndarray]:
    """Compute absolute and relative band powers per channel."""
    total_mask = (freqs >= 0.5) & (freqs <= 45.0)
    total_power = np.trapezoid(psd[:, total_mask], freqs[total_mask], axis=1) + 1e-12

    abs_powers = {}
    rel_powers = {}
    for name, (f_lo, f_hi) in BANDS.items():
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if np.any(mask):
            p = np.trapezoid(psd[:, mask], freqs[mask], axis=1)
        else:
            p = np.zeros(psd.shape[0])
        abs_powers[name] = p
        rel_powers[name] = p / total_power
    return {"abs": abs_powers, "rel": rel_powers}


def compute_iaf(freqs: np.ndarray, mean_psd: np.ndarray) -> float:
    """Estimate Individual Alpha Frequency (peak center of gravity in 7.5-13.5 Hz)."""
    mask = (freqs >= 7.5) & (freqs <= 13.5)
    if not np.any(mask):
        return 10.0
    f_sub = freqs[mask]
    p_sub = mean_psd[mask]
    # Center of gravity (more robust than raw argmax on short windows)
    denom = float(np.sum(p_sub)) + 1e-12
    iaf = float(np.sum(f_sub * p_sub) / denom)
    return float(np.clip(iaf, 7.5, 13.5))


def compute_aperiodic_slope(freqs: np.ndarray, mean_psd: np.ndarray) -> tuple[float, float]:
    """
    Estimate 1/f aperiodic spectral exponent (slope) and offset in log-log space (2-40 Hz).
    Returns (slope, offset). Typical physiological EEG has slope around -1.0 to -2.5.
    """
    mask = (freqs >= 2.0) & (freqs <= 40.0)
    if np.sum(mask) < 4:
        return -1.5, 0.0
    log_f = np.log10(freqs[mask])
    log_p = np.log10(mean_psd[mask] + 1e-12)
    slope, offset = np.polyfit(log_f, log_p, 1)
    return float(slope), float(offset)


def compute_hjorth(window: np.ndarray) -> tuple[float, float, float]:
    """Compute mean Hjorth parameters (activity, mobility, complexity) across channels."""
    diff1 = np.diff(window, axis=1)
    diff2 = np.diff(diff1, axis=1)

    var0 = np.var(window, axis=1) + 1e-12
    var1 = np.var(diff1, axis=1) + 1e-12
    var2 = np.var(diff2, axis=1) + 1e-12

    activity = np.log1p(var0)
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / (mobility + 1e-12)
    return float(np.mean(activity)), float(np.mean(mobility)), float(np.mean(complexity))


def compute_spectral_entropy(freqs: np.ndarray, mean_psd: np.ndarray) -> float:
    """Normalized Shannon entropy of the 0.5-45 Hz PSD."""
    mask = (freqs >= 0.5) & (freqs <= 45.0)
    p = mean_psd[mask]
    p_norm = p / (np.sum(p) + 1e-12)
    ent = -np.sum(p_norm * np.log2(p_norm + 1e-12))
    max_ent = np.log2(len(p_norm)) + 1e-12
    return float(np.clip(ent / max_ent, 0.0, 1.0))


def compute_connectivity(window: np.ndarray) -> tuple[float, list[list[float]]]:
    """
    Compute inter-channel functional connectivity (absolute Pearson correlation matrix).
    Returns (mean_off_diagonal_connectivity, matrix_as_list).
    """
    n_ch = window.shape[0]
    if n_ch < 2:
        return 1.0, [[1.0]]
    corr = np.corrcoef(window)
    corr = np.nan_to_num(corr, nan=0.0)
    abs_corr = np.abs(corr)
    off_diag = abs_corr[~np.eye(n_ch, dtype=bool)]
    mean_conn = float(np.mean(off_diag)) if len(off_diag) > 0 else 1.0
    return mean_conn, np.round(corr, 3).tolist()


def extract_window_features(window: np.ndarray, fs: float) -> dict:
    """
    Extract full biophysical feature dictionary and flat feature vector from one EEG window.
    Shape of window: (n_channels, n_samples).
    """
    freqs, psd = compute_psd(window, fs)
    mean_psd = np.mean(psd, axis=0)
    bp = compute_band_powers(freqs, psd)

    rel_mean = {k: float(np.mean(bp["rel"][k])) for k in BAND_NAMES}
    abs_log_mean = {k: float(np.mean(np.log1p(bp["abs"][k]))) for k in BAND_NAMES}

    # Classic neurophysiological ratios
    alpha_val = rel_mean["alpha"] + 1e-6
    beta_val = rel_mean["beta"] + 1e-6
    theta_val = rel_mean["theta"] + 1e-6

    beta_alpha = float(beta_val / alpha_val)
    theta_beta = float(theta_val / beta_val)
    engagement = float(beta_val / (alpha_val + theta_val))

    # Hemispheric / frontal asymmetry proxy (first vs second channel if >=2 channels)
    if window.shape[0] >= 2:
        alpha_asym = float(
            np.log(bp["abs"]["alpha"][1] + 1e-9) - np.log(bp["abs"]["alpha"][0] + 1e-9)
        )
        beta_asym = float(
            np.log(bp["abs"]["beta"][1] + 1e-9) - np.log(bp["abs"]["beta"][0] + 1e-9)
        )
    else:
        alpha_asym = 0.0
        beta_asym = 0.0

    iaf = compute_iaf(freqs, mean_psd)
    slope, offset = compute_aperiodic_slope(freqs, mean_psd)
    h_act, h_mob, h_comp = compute_hjorth(window)
    spec_ent = compute_spectral_entropy(freqs, mean_psd)
    mean_conn, conn_matrix = compute_connectivity(window)

    # Compact PSD summary (32 bins between 1 and 44 Hz) for visualization & dream validation
    grid_freqs = np.linspace(1.0, 44.0, 32)
    grid_psd = np.interp(grid_freqs, freqs, np.log10(mean_psd + 1e-12))

    # Named feature vector for ML (interpretable for feature importance!)
    named_features = {
        "Rel_Delta": rel_mean["delta"],
        "Rel_Theta": rel_mean["theta"],
        "Rel_Alpha": rel_mean["alpha"],
        "Rel_Beta": rel_mean["beta"],
        "Rel_Gamma": rel_mean["gamma"],
        "Log_Delta": abs_log_mean["delta"],
        "Log_Theta": abs_log_mean["theta"],
        "Log_Alpha": abs_log_mean["alpha"],
        "Log_Beta": abs_log_mean["beta"],
        "Log_Gamma": abs_log_mean["gamma"],
        "Beta/Alpha": beta_alpha,
        "Theta/Beta": theta_beta,
        "Engagement_Idx": engagement,
        "IAF_Hz": iaf,
        "Slope_1_over_f": slope,
        "Offset_1_over_f": offset,
        "Hjorth_Activity": h_act,
        "Hjorth_Mobility": h_mob,
        "Hjorth_Complexity": h_comp,
        "Spectral_Entropy": spec_ent,
        "Alpha_Asymmetry": alpha_asym,
        "Beta_Asymmetry": beta_asym,
        "Connectivity": mean_conn,
    }

    # Heuristic baseline indices (used as fallback or ground-truth reference when labels aren't given)
    heuristic_attention = float(np.clip(1.0 / (1.0 + np.exp(-2.2 * (engagement - 0.55))), 0.0, 1.0))
    heuristic_load = float(
        np.clip(
            0.55 * np.tanh(beta_alpha * 0.7) + 0.45 * np.tanh(theta_val * 2.5),
            0.0,
            1.0,
        )
    )

    # Downsampled raw preview (64 points from channel 0) for live oscilloscope
    ch0 = window[0]
    preview_idx = np.linspace(0, len(ch0) - 1, 64, dtype=int)
    std0 = float(np.std(ch0)) + 1e-6
    raw_preview = np.round(np.clip(ch0[preview_idx] / (2.5 * std0), -1.0, 1.0), 3).tolist()

    return {
        "bands": {k: round(v, 4) for k, v in rel_mean.items()},
        "iaf": round(iaf, 2),
        "slope": round(slope, 3),
        "connectivity": round(mean_conn, 3),
        "conn_matrix": conn_matrix,
        "named_features": named_features,
        "feature_vector": np.array(list(named_features.values()), dtype=np.float64),
        "feature_names": list(named_features.keys()),
        "psd_freqs": np.round(grid_freqs, 2).tolist(),
        "psd_log": np.round(grid_psd, 3).tolist(),
        "raw_preview": raw_preview,
        "heuristic_attention": round(heuristic_attention, 3),
        "heuristic_load": round(heuristic_load, 3),
    }


def slice_eeg_windows(
    eeg: np.ndarray,
    fs: float,
    window_sec: float = 2.0,
    step_sec: float = 0.5,
) -> list[tuple[float, np.ndarray]]:
    """Slice preprocessed EEG (n_channels, n_samples) into (center_time_sec, window) tuples."""
    n_samples = eeg.shape[1]
    win_len = max(int(window_sec * fs), 32)
    step_len = max(int(step_sec * fs), 16)

    if n_samples < win_len:
        pad = win_len - n_samples
        eeg = np.pad(eeg, ((0, 0), (0, pad)), mode="edge")
        n_samples = eeg.shape[1]

    windows = []
    for start in range(0, n_samples - win_len + 1, step_len):
        end = start + win_len
        t_center = (start + end) / (2.0 * fs)
        windows.append((round(t_center, 3), eeg[:, start:end]))
    return windows
