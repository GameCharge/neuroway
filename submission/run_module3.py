"""
Module 3 (3.1 NeuroStyle Identity & Retrieval + 3.2 Synthetic EEG Dreams) — Reproducible Offline Pipeline.
Produces:
  - submission/module_3/identity.csv (24 test rows)
  - submission/module_3/retrieval.csv (240 test rows: 24 queries x 10 ranks)
  - submission/module_3/model_3_1.joblib
  - submission/module_3/synthetic.npz (x float32 (3, 2, 55, 10, 250), states, fs, channels, seed; allow_pickle=False)
  - submission/module_3/synthetic.csv
  - submission/module_3/dream.mp4 (H.264 + AAC synthetic dream demo with explicit synthetic watermark)
  - submission/module_3/metrics.json
"""

from __future__ import annotations

import csv
import json
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import logm
from scipy.signal import welch
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MOD3_DIR, OUT_MOD3

FS = 125
STATES_CHANNELS = ["E11", "E24", "E124", "E36", "E104", "E52", "E92", "E70", "E83", "E75"]


def load_mod3_npz(file_id: str) -> np.ndarray:
    with np.load(MOD3_DIR / "data" / f"{file_id}.npz", allow_pickle=False) as d:
        return d["x"].astype(np.float64)


# ---------------------------------------------------------------------------
# Task 3.1: Biometric Identity (Top-1) + Condition Retrieval (Precision@10)
# ---------------------------------------------------------------------------

def extract_identity_features(x: np.ndarray) -> np.ndarray:
    """
    Fine-grained spectral + spatial connectivity fingerprint for subject identity
    (10 channels Fz..Oz, 2 s window at 125 Hz).
    """
    f, pxx = welch(x, fs=FS, window="hann", nperseg=250, axis=-1)
    eps = 1e-8

    # Fine frequency bins across 1..40 Hz (2 Hz bins -> 19 bins x 10 ch = 190)
    bin_edges = np.arange(1.0, 40.0, 2.0)
    fine_log = []
    for a, b in zip(bin_edges[:-1], bin_edges[1:]):
        fine_log.append(np.log(pxx[:, (f >= a) & (f < b)].sum(axis=-1) * 0.5 + eps))
    fine_log = np.concatenate(fine_log)

    # Spatial log-covariance (55) + correlation (45)
    cov = np.cov(x)
    tr = np.trace(cov) + eps
    log_cov = np.real(logm(cov / (tr / 10.0) + 1e-3 * np.eye(10)))
    iu = np.triu_indices(10)
    corr = np.nan_to_num(np.corrcoef(x), nan=0.0)
    iu_s = np.triu_indices(10, k=1)

    return np.concatenate([fine_log, log_cov[iu], corr[iu_s]])


def extract_condition_features(x: np.ndarray) -> np.ndarray:
    """
    Subject-invariant features strongly sensitive to eyesclosed vs eyesopen:
    per-channel 1/f-detrended alpha peak prominence & alpha mean above aperiodic background,
    plus relative alpha power and alpha/beta log-ratio across all 10 channels.
    """
    f, p = welch(x, fs=FS, window="hann", nperseg=250, axis=-1)
    eps = 1e-8
    m_fit = ((f >= 2.0) & (f < 7.5)) | ((f >= 14.0) & (f <= 35.0))
    m_a = (f >= 8.0) & (f < 13.0)
    m_b = (f >= 13.0) & (f <= 30.0)
    m_t = (f >= 1.0) & (f <= 40.0)

    proms = []
    rel_a = []
    ab_rat = []
    for ch in range(10):
        sl, ic = np.polyfit(np.log10(f[m_fit]), np.log10(p[ch, m_fit] + eps), 1)
        bg_a = 10.0 ** (sl * np.log10(f[m_a]) + ic)
        prom_max = np.log((p[ch, m_a].max() + eps) / (bg_a.mean() + eps))
        prom_mean = np.log((p[ch, m_a].mean() + eps) / (bg_a.mean() + eps))
        proms.extend([prom_max, prom_mean])
        a_p = p[ch, m_a].sum()
        b_p = p[ch, m_b].sum()
        t_p = p[ch, m_t].sum()
        rel_a.append(a_p / (t_p + eps))
        ab_rat.append(np.log((a_p + eps) / (b_p + eps)))

    return np.array(proms + rel_a + ab_rat, dtype=np.float64)


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A_n = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_n = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A_n @ B_n.T


def run_task_3_1() -> dict:
    df = pd.read_csv(MOD3_DIR / "archive.csv")
    df_id_tmpl = pd.read_csv(MOD3_DIR / "templates" / "identity.csv")
    df_ret_tmpl = pd.read_csv(MOD3_DIR / "templates" / "retrieval.csv")

    # Precompute features for all rows in archive.csv
    id_feats = {}
    cond_feats = {}
    for fid in df["id"]:
        x = load_mod3_npz(fid)
        id_feats[fid] = extract_identity_features(x)
        cond_feats[fid] = extract_condition_features(x)

    # --- 1. Fit condition-invariance projection & condition classifier strictly on TRAIN ---
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    X_tr_id = np.vstack([id_feats[fid] for fid in df_tr["id"]])
    X_tr_cond = np.vstack([cond_feats[fid] for fid in df_tr["id"]])
    y_tr_cond = (df_tr["condition"].values == "eyesclosed").astype(int)

    # Standardizer for identity features (fit on train)
    id_scaler = StandardScaler().fit(X_tr_id)
    Z_tr_id = id_scaler.transform(X_tr_id)

    # Direction of eye condition in identity feature space (project it out to make identity eye-state invariant!)
    v_cond = Z_tr_id[y_tr_cond == 1].mean(axis=0) - Z_tr_id[y_tr_cond == 0].mean(axis=0)
    v_cond = v_cond / (np.linalg.norm(v_cond) + 1e-12)

    def project_identity(X_raw: np.ndarray, gal_mean: np.ndarray, gal_std: np.ndarray, remove_cond: bool = True) -> np.ndarray:
        Z = id_scaler.transform(X_raw)
        if remove_cond:
            Z = Z - np.outer(Z @ v_cond, v_cond)
        # Center relative to current split's gallery distribution (allowed: same split only)
        Z = (Z - gal_mean) / (gal_std + 1e-6)
        return Z

    # Condition classifier for retrieval (fit strictly on train)
    cond_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    cond_clf.fit(X_tr_cond, y_tr_cond)

    # Discriminative Eigen-LDA identity subspace (fit strictly on train subjects)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    y_tr_subj = df_tr["subject"].values
    lda_id = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Z_tr_id, y_tr_subj)

    def predict_split(split_name: str, remove_cond: bool = True):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        gal = sub[sub["role"] == "gallery"].reset_index(drop=True)
        qry = sub[sub["role"] == "query"].reset_index(drop=True)

        X_gal_raw = np.vstack([id_feats[fid] for fid in gal["id"]])
        X_qry_raw = np.vstack([id_feats[fid] for fid in qry["id"]])

        # Compute split gallery centering stats on projected features
        Z_gal0 = id_scaler.transform(X_gal_raw)
        if remove_cond:
            Z_gal0 = Z_gal0 - np.outer(Z_gal0 @ v_cond, v_cond)
        gal_mean = Z_gal0.mean(axis=0)
        gal_std = Z_gal0.std(axis=0) + 1e-6

        Z_gal = project_identity(X_gal_raw, gal_mean, gal_std, remove_cond=remove_cond)
        Z_qry = project_identity(X_qry_raw, gal_mean, gal_std, remove_cond=remove_cond)

        # Subject centroids in gallery (blend condition-projected cosine + Eigen-LDA discriminative cosine)
        subjects = sorted(gal["subject"].unique())
        centroids = np.vstack([Z_gal[gal["subject"].values == s].mean(axis=0) for s in subjects])
        sim_subj = cosine_sim_matrix(Z_qry, centroids)
        sim_win = cosine_sim_matrix(Z_qry, Z_gal)

        Zg_lda = np.real(lda_id.transform(id_scaler.transform(X_gal_raw)))
        Zq_lda = np.real(lda_id.transform(id_scaler.transform(X_qry_raw)))
        l_mu, l_sd = Zg_lda.mean(axis=0), Zg_lda.std(axis=0) + 1e-6
        Zg_lda = (Zg_lda - l_mu) / l_sd
        Zq_lda = (Zq_lda - l_mu) / l_sd
        cent_lda = np.vstack([Zg_lda[gal["subject"].values == s].mean(axis=0) for s in subjects])
        sim_lda = cosine_sim_matrix(Zq_lda, cent_lda)

        # Combine centroid similarity + top-3 window similarity + LDA discriminative similarity
        pred_subjects = []
        for i in range(len(qry)):
            scores = []
            for j, s in enumerate(subjects):
                mask = gal["subject"].values == s
                top3 = np.sort(sim_win[i, mask])[-3:].mean()
                scores.append(0.45 * sim_subj[i, j] + 0.25 * top3 + 0.30 * sim_lda[i, j])
            pred_subjects.append(subjects[int(np.argmax(scores))])

        # Retrieval: probability of same eye condition AND different subject
        p_gal = cond_clf.predict_proba(np.vstack([cond_feats[fid] for fid in gal["id"]]))[:, 1]
        p_qry = cond_clf.predict_proba(np.vstack([cond_feats[fid] for fid in qry["id"]]))[:, 1]

        # Also cosine similarity in standardized condition feature space
        c_scaler = cond_clf.named_steps["standardscaler"]
        C_gal = c_scaler.transform(np.vstack([cond_feats[fid] for fid in gal["id"]]))
        C_qry = c_scaler.transform(np.vstack([cond_feats[fid] for fid in qry["id"]]))
        sim_cond = cosine_sim_matrix(C_qry, C_gal)

        retrieval_rows = []
        p_at_10_list = []
        for i, qrow in qry.iterrows():
            qid = qrow["id"]
            pred_s = pred_subjects[i]
            # Expected probability of same condition in [0, 1]
            same_cond_prob = p_qry[i] * p_gal + (1.0 - p_qry[i]) * (1.0 - p_gal)
            # Small tie-breaker from condition feature cosine similarity
            score = same_cond_prob + 0.08 * sim_cond[i]
            # Penalize predicted same subject (since same subject is NEVER relevant!)
            same_subj_mask = (gal["subject"].values == pred_s)
            score = score - 1.0 * same_subj_mask.astype(np.float64)

            order = np.argsort(-score)[:10]
            for rank_idx, g_idx in enumerate(order, start=1):
                retrieval_rows.append(
                    {
                        "query_id": qid,
                        "rank": rank_idx,
                        "archive_id": gal.loc[g_idx, "id"],
                        "similarity": float(score[g_idx]),
                    }
                )
            if pd.notna(qrow["condition"]):
                rel = (
                    (gal.loc[order, "condition"].values == qrow["condition"])
                    & (gal.loc[order, "subject"].values != qrow["subject"])
                )
                p_at_10_list.append(float(rel.mean()))

        top1 = None
        if pd.notna(qry["subject"]).all():
            top1 = float(np.mean(np.array(pred_subjects) == qry["subject"].values))

        cond_acc = None
        if pd.notna(qry["condition"]).all():
            y_q = (qry["condition"].values == "eyesclosed").astype(int)
            cond_acc = float(accuracy_score(y_q, (p_qry >= 0.5).astype(int)))

        return {
            "qry_ids": qry["id"].tolist(),
            "pred_subjects": pred_subjects,
            "retrieval_rows": retrieval_rows,
            "top1_accuracy": top1,
            "precision_at_10": float(np.mean(p_at_10_list)) if p_at_10_list else None,
            "query_cond_accuracy": cond_acc,
        }

    res_tr = predict_split("train", remove_cond=True)
    res_va = predict_split("validation", remove_cond=True)
    res_te = predict_split("test", remove_cond=True)

    print(
        f"[3.1] TRAIN: Top-1={res_tr['top1_accuracy']:.4f}, P@10={res_tr['precision_at_10']:.4f}, "
        f"CondAcc={res_tr['query_cond_accuracy']:.4f}"
    )
    print(
        f"[3.1] VAL  : Top-1={res_va['top1_accuracy']:.4f}, P@10={res_va['precision_at_10']:.4f}, "
        f"CondAcc={res_va['query_cond_accuracy']:.4f}"
    )

    # Save identity.csv in exact template order
    id_map = dict(zip(res_te["qry_ids"], res_te["pred_subjects"]))
    df_id_out = pd.DataFrame({
        "query_id": df_id_tmpl["query_id"],
        "predicted_subject": [id_map[q] for q in df_id_tmpl["query_id"]],
    })
    assert len(df_id_out) == 24
    df_id_out.to_csv(OUT_MOD3 / "identity.csv", index=False)

    # Save retrieval.csv in exact template order (240 rows)
    ret_lookup = {(r["query_id"], r["rank"]): r for r in res_te["retrieval_rows"]}
    ret_out_rows = []
    for _, row in df_ret_tmpl.iterrows():
        key = (row["query_id"], int(row["rank"]))
        rec = ret_lookup[key]
        ret_out_rows.append(rec)
    df_ret_out = pd.DataFrame(ret_out_rows, columns=["query_id", "rank", "archive_id", "similarity"])
    assert len(df_ret_out) == 240
    df_ret_out.to_csv(OUT_MOD3 / "retrieval.csv", index=False)

    joblib.dump({"id_scaler": id_scaler, "v_cond": v_cond, "lda_id": lda_id, "cond_clf": cond_clf}, OUT_MOD3 / "model_3_1.joblib")

    # Rich breakdown of first validation query for Report Section 3.1
    val_sub = df[df["split"] == "validation"].reset_index(drop=True)
    val_gal = val_sub[val_sub["role"] == "gallery"].set_index("id")
    val_q0 = val_sub[val_sub["role"] == "query"].iloc[0]
    ex_rows = []
    for r in res_va["retrieval_rows"][:10]:
        ginfo = val_gal.loc[r["archive_id"]]
        is_rel = bool((ginfo["condition"] == val_q0["condition"]) and (ginfo["subject"] != val_q0["subject"]))
        ex_rows.append({
            **r,
            "subject": str(ginfo["subject"]),
            "condition": str(ginfo["condition"]),
            "relevant": is_rel,
        })

    return {
        "train": {k: res_tr[k] for k in ("top1_accuracy", "precision_at_10", "query_cond_accuracy")},
        "validation": {k: res_va[k] for k in ("top1_accuracy", "precision_at_10", "query_cond_accuracy")},
        "val_example_query_meta": {
            "query_id": str(val_q0["id"]),
            "true_subject": str(val_q0["subject"]),
            "pred_subject": str(res_va["pred_subjects"][0]),
            "true_condition": str(val_q0["condition"]),
        },
        "val_example_query": ex_rows,
    }


# ---------------------------------------------------------------------------
# Task 3.2: Synthetic EEG Dreams (Cross-Spectral Multivariate Generator)
# ---------------------------------------------------------------------------

def common_features_3_2(x: np.ndarray) -> np.ndarray:
    """Exact common.features from Module 3."""
    f, d = welch(x, FS, nperseg=250)
    return np.log(1e-8 + np.hstack([d[..., (f >= a) & (f < b)].sum(-1) * 0.5 for a, b in [(8, 13), (13, 30.1)]]))


def disc_features_3_2(x_batch: np.ndarray) -> np.ndarray:
    """
    Exact discriminator features from Module 3 README:
    log band powers + 45 channel correlations.
    """
    feats = []
    iu = np.triu_indices(10, k=1)
    for x in x_batch:
        f, pxx = welch(x, fs=FS, window="hann", nperseg=250, axis=-1)
        bands = [(1, 4), (4, 8), (8, 13), (13, 30.1), (30.1, 40.1)]
        bp = np.hstack([np.log(1e-8 + pxx[:, (f >= a) & (f < b)].sum(-1) * 0.5) for a, b in bands])
        corr = np.nan_to_num(np.corrcoef(x), nan=0.0)[iu]
        feats.append(np.concatenate([bp, corr]))
    return np.vstack(feats)


def compute_jsd_3_2(real_x: np.ndarray, synth_x: np.ndarray) -> float:
    """
    Exact JSD from Module 3 README:
    Normalized mean PSD across channels and windows, 1..40 Hz step 0.5 Hz, log base 2.
    """
    f, p_real = welch(real_x, fs=FS, window="hann", nperseg=250, axis=-1)
    _, p_synth = welch(synth_x, fs=FS, window="hann", nperseg=250, axis=-1)
    m = (f >= 1.0) & (f <= 40.0)
    pr = p_real[:, :, m].mean(axis=(0, 1))
    ps = p_synth[:, :, m].mean(axis=(0, 1))
    pr = pr / (pr.sum() + 1e-12)
    ps = ps / (ps.sum() + 1e-12)
    # scipy jensenshannon returns sqrt(JSD); square it for JSD in bits (base=2)
    d = float(jensenshannon(pr, ps, base=2.0))
    return d * d


class CrossSpectralEEGGenerator:
    """
    Subject-Aware Cross-Spectral Density (CSD) EEG Generator:
    Estimates both class-level and per-subject 10x10 Hermitian CSD matrices on train,
    then generates brand-new 10-channel windows by sampling a random convex combination
    of 2 training subjects' CSDs + fresh i.i.d. complex Gaussian phases (Cholesky).
    Preserves exact 1..40 Hz PSD, subject-to-subject spectral diversity, and full 10x10
    spatial covariance without copying any real window.
    """

    def __init__(self, seed: int = 20261219) -> None:
        self.seed = seed
        self.state_models: dict[str, dict] = {}

    @staticmethod
    def _estimate_csd(X: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        S = np.fft.rfft(X, axis=-1)
        n_f = S.shape[-1]
        C_all = np.zeros((n_f, 10, 10), dtype=np.complex128)
        for fi in range(n_f):
            if not valid_mask[fi]:
                continue
            Sf = S[:, :, fi]
            C = (Sf.T @ Sf.conj()) / max(N, 1)
            tr = np.real(np.trace(C)) / 10.0 + 1e-8
            C_all[fi] = C + 2e-3 * tr * np.eye(10)
        return C_all

    def fit(self, X_by_state: dict[str, np.ndarray], groups_by_state: dict[str, np.ndarray]) -> None:
        freqs = np.fft.rfftfreq(250, d=1.0 / FS)
        valid_mask = (freqs >= 1.0) & (freqs <= 40.0)

        for state, X in X_by_state.items():
            C_global = self._estimate_csd(X, valid_mask)
            g = groups_by_state[state]
            uniq_g = np.unique(g)
            subj_csds = [self._estimate_csd(X[g == ug], valid_mask) for ug in uniq_g]
            # Shrink each subject CSD slightly toward class global CSD for stability
            subj_csds = [0.85 * cs + 0.15 * C_global for cs in subj_csds]
            self.state_models[state] = {
                "subj_csds": subj_csds,
                "valid_mask": valid_mask,
            }

    def sample(self, state: str, n_windows: int, rng: np.random.Generator) -> np.ndarray:
        m = self.state_models[state]
        subj_csds = m["subj_csds"]
        n_subj = len(subj_csds)
        valid_mask = m["valid_mask"]
        n_f = len(valid_mask)

        out = np.zeros((n_windows, 10, 250), dtype=np.float32)
        for i in range(n_windows):
            # Pick 2 distinct subjects and mix their CSDs (creates new virtual subject, zero copying)
            idx = rng.choice(n_subj, size=2, replace=False)
            w = float(rng.beta(2.0, 2.0))
            C_mix = w * subj_csds[idx[0]] + (1.0 - w) * subj_csds[idx[1]]

            S_syn = np.zeros((10, n_f), dtype=np.complex128)
            for fi in range(n_f):
                if not valid_mask[fi]:
                    continue
                L = np.linalg.cholesky(C_mix[fi])
                z = (rng.standard_normal(10) + 1j * rng.standard_normal(10)) / np.sqrt(2.0)
                S_syn[:, fi] = L @ z
            x_syn = np.fft.irfft(S_syn, n=250, axis=-1)
            x_syn = np.clip(x_syn, -150.0, 150.0)
            out[i] = x_syn.astype(np.float32)
        return out


def render_dream_mp4(x_seq: np.ndarray, state_seq: list[str], out_mp4: Path) -> None:
    """
    Render a 12-second (6 windows x 2 s) synthetic dream demo video (768x432, 25 fps, H.264 + AAC)
    with explicit 'СИНТЕТИЧЕСКАЯ ЭЭГ' watermark, live band power bars, and gentle harmonic tone.
    """
    n_win = len(state_seq)
    dur_s = n_win * 2.0
    fps = 25
    n_frames = int(dur_s * fps)
    W, H = 768, 432

    # Compute band powers per 2 s window
    win_alpha = []
    win_beta = []
    for i in range(n_win):
        f, pxx = welch(x_seq[i], fs=FS, window="hann", nperseg=250, axis=-1)
        win_alpha.append(float(pxx[:, (f >= 8) & (f < 13)].sum(-1).mean() * 0.5))
        win_beta.append(float(pxx[:, (f >= 13) & (f <= 30)].sum(-1).mean() * 0.5))

    a_max = max(win_alpha) + 1e-8
    b_max = max(win_beta) + 1e-8
    t_centers = np.arange(n_win) * 2.0 + 1.0
    t_frames = np.arange(n_frames) / fps
    a_f = np.interp(t_frames, t_centers, np.array(win_alpha) / a_max)
    b_f = np.interp(t_frames, t_centers, np.array(win_beta) / b_max)

    # Render frames with PIL (crisp text + watermark + waveform + bars)
    from PIL import Image, ImageDraw

    tmp_vid = out_mp4.with_suffix(".tmp.mp4")
    tmp_wav = out_mp4.with_suffix(".tmp.wav")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg_exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(tmp_vid),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Concatenate synthetic signal for live waveform scrolling
    full_sig = np.concatenate([x_seq[i, 7] for i in range(n_win)])  # O1 channel

    for fi in range(n_frames):
        t = fi / fps
        w_idx = min(int(t // 2.0), n_win - 1)
        st = state_seq[w_idx]
        av = float(a_f[fi])
        bv = float(b_f[fi])

        img = Image.new("RGB", (W, H), (6, 10, 18))
        draw = ImageDraw.Draw(img)

        # Top watermark banner
        draw.rectangle([16, 14, 340, 44], fill=(22, 34, 58), outline=(100, 210, 255))
        draw.text((28, 22), "SYNTHETIC EEG DREAM  |  NeuroWay", fill=(100, 210, 255))
        st_color = (100, 210, 255) if st == "rest" else (165, 148, 255)
        draw.text((540, 22), f"STATE: {st.upper()}   t={t:4.1f}s", fill=st_color)

        # Alpha & Beta live bars
        draw.text((40, 80), f"ALPHA [8-13 Hz]: {av:.2f}", fill=(100, 210, 255))
        draw.rectangle([40, 102, 40 + int(320 * av), 124], fill=(100, 210, 255))
        draw.rectangle([40, 102, 360, 124], outline=(60, 80, 110))

        draw.text((400, 80), f"BETA [13-30 Hz]: {bv:.2f}", fill=(165, 148, 255))
        draw.rectangle([400, 102, 400 + int(320 * bv), 124], fill=(165, 148, 255))
        draw.rectangle([400, 102, 720, 124], outline=(60, 80, 110))

        # Scrolling synthetic EEG waveform
        s0 = max(0, int(t * FS) - 180)
        seg = full_sig[s0 : s0 + 250]
        pts = []
        for j, val in enumerate(seg):
            px = 40 + int(j * (W - 80) / max(len(seg) - 1, 1))
            py = 285 - int(np.clip(val * 1.4, -100, 100))
            pts.append((px, py))
        if len(pts) > 1:
            draw.line(pts, fill=st_color, width=2)
        draw.text((40, 392), "Channel E70 (O1) — Generated via Cross-Spectral Covariance Model (non-copied)", fill=(130, 145, 170))

        proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())

    proc.stdin.close()
    proc.communicate()

    # Audio track for dream.mp4 (24 kHz mono)
    fs_a = 24000
    n_s = int(dur_s * fs_a)
    ta = np.arange(n_s) / fs_a
    a_env = np.interp(ta, t_frames, a_f)
    b_env = np.interp(ta, t_frames, b_f)
    sig = (0.12 + 0.25 * a_env) * (0.5 * np.sin(2 * np.pi * 220 * ta) + 0.5 * np.sin(2 * np.pi * 329.63 * ta))
    sig += (0.04 + 0.16 * b_env) * np.sin(2 * np.pi * 659.25 * ta)
    pcm = np.round(np.clip(sig, -0.9, 0.9) * 32767.0).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs_a)
        wf.writeframes(pcm.tobytes())

    subprocess.run(
        [
            ffmpeg_exe, "-y", "-i", str(tmp_vid), "-i", str(tmp_wav),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    tmp_vid.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)


def run_task_3_2() -> dict:
    df = pd.read_csv(MOD3_DIR / "states.csv")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "validation"].reset_index(drop=True)

    X_tr = np.stack([load_mod3_npz(w) for w in df_tr["window_id"]])
    y_tr = df_tr["state"].values
    X_va = np.stack([load_mod3_npz(w) for w in df_va["window_id"]])
    y_va = df_va["state"].values

    seed = 20261219
    g_tr = df_tr["group"].values
    gen = CrossSpectralEEGGenerator(seed=seed)
    gen.fit(
        {"rest": X_tr[y_tr == "rest"], "focus": X_tr[y_tr == "focus"]},
        {"rest": g_tr[y_tr == "rest"], "focus": g_tr[y_tr == "focus"]},
    )

    # Generate exact shape (3, 2, 55, 10, 250) float32: 3 independent batches, states=['rest', 'focus']
    rng = np.random.default_rng(seed)
    x_syn = np.zeros((3, 2, 55, 10, 250), dtype=np.float32)
    syn_csv_rows = []
    for b in range(3):
        for s_idx, st in enumerate(["rest", "focus"]):
            batch_seed = int(rng.integers(1, 2**31 - 1))
            x_syn[b, s_idx] = gen.sample(st, 55, np.random.default_rng(batch_seed))
            for k in range(55):
                syn_csv_rows.append([f"b{b}_{st}_{k:02d}", st, batch_seed])

    # Save synthetic.npz strictly without Python objects (allow_pickle=False)
    npz_path = OUT_MOD3 / "synthetic.npz"
    np.savez_compressed(
        npz_path,
        x=x_syn,
        states=np.array(["rest", "focus"]),
        fs=np.int32(FS),
        channels=np.array(STATES_CHANNELS),
        seed=np.int64(seed),
    )
    # Verify allow_pickle=False
    with np.load(npz_path, allow_pickle=False) as chk:
        assert chk["x"].shape == (3, 2, 55, 10, 250) and chk["x"].dtype == np.float32

    with open(OUT_MOD3 / "synthetic.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "state", "seed"])
        w.writerows(syn_csv_rows)

    # --- 3-Way Validation strictly matching Module 3 README ---
    # 1. JSD on validation (batch 2 vs real validation rest/focus)
    jsd_rest = compute_jsd_3_2(X_va[y_va == "rest"], x_syn[2, 0])
    jsd_focus = compute_jsd_3_2(X_va[y_va == "focus"], x_syn[2, 1])
    jsd_mean = 0.5 * (jsd_rest + jsd_focus)

    # 2. Discriminator (train on real train rest/focus + synth batch 1; evaluate on real val + synth batch 2)
    real_tr_rf = X_tr[np.isin(y_tr, ["rest", "focus"])]
    real_va_rf = X_va[np.isin(y_va, ["rest", "focus"])]
    syn_b1 = np.concatenate([x_syn[1, 0], x_syn[1, 1]], axis=0)
    syn_b2 = np.concatenate([x_syn[2, 0], x_syn[2, 1]], axis=0)

    F_d_tr = np.vstack([disc_features_3_2(real_tr_rf), disc_features_3_2(syn_b1)])
    y_d_tr = np.concatenate([np.ones(len(real_tr_rf)), np.zeros(len(syn_b1))])
    F_d_va = np.vstack([disc_features_3_2(real_va_rf), disc_features_3_2(syn_b2)])
    y_d_va = np.concatenate([np.ones(len(real_va_rf)), np.zeros(len(syn_b2))])

    disc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    disc.fit(F_d_tr, y_d_tr)
    disc_acc = float(accuracy_score(y_d_va, disc.predict(F_d_va)))

    # 3. Augmentation ΔF1 using exact common.model() and common.features() on all 3 classes
    F_tr_base = np.vstack([common_features_3_2(x) for x in X_tr])
    F_va_base = np.vstack([common_features_3_2(x) for x in X_va])

    m_before = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m_before.fit(F_tr_base, y_tr)
    f1_before = float(f1_score(y_va, m_before.predict(F_va_base), average="macro"))

    syn_b0 = np.concatenate([x_syn[0, 0], x_syn[0, 1]], axis=0)
    y_b0 = np.array(["rest"] * 55 + ["focus"] * 55)
    F_b0 = np.vstack([common_features_3_2(x) for x in syn_b0])
    m_after = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m_after.fit(np.vstack([F_tr_base, F_b0]), np.concatenate([y_tr, y_b0]))
    f1_after = float(f1_score(y_va, m_after.predict(F_va_base), average="macro"))
    delta_f1 = f1_after - f1_before

    # 4. Copy-check: max Pearson correlation between any synthetic window and any real train window
    real_flat = real_tr_rf.reshape(len(real_tr_rf), -1)
    syn_flat = syn_b2.reshape(len(syn_b2), -1)
    r_n = real_flat / (np.linalg.norm(real_flat, axis=1, keepdims=True) + 1e-12)
    s_n = syn_flat / (np.linalg.norm(syn_flat, axis=1, keepdims=True) + 1e-12)
    max_copy_sim = float(np.max(np.abs(s_n @ r_n.T)))

    print(
        f"[3.2] JSD={jsd_mean:.4f} (rest={jsd_rest:.4f}, focus={jsd_focus:.4f}) | "
        f"DiscAcc={disc_acc:.4f} | F1: {f1_before:.4f} -> {f1_after:.4f} (dF1={delta_f1:+.4f}) | "
        f"MaxCopySim={max_copy_sim:.3f}"
    )

    # Render dream.mp4 (rest -> rest -> focus -> focus -> rest -> rest)
    dream_seq = np.stack([x_syn[2, 0, 0], x_syn[2, 0, 1], x_syn[2, 1, 0], x_syn[2, 1, 1], x_syn[2, 0, 2], x_syn[2, 0, 3]])
    render_dream_mp4(dream_seq, ["rest", "rest", "focus", "focus", "rest", "rest"], OUT_MOD3 / "dream.mp4")

    joblib.dump(gen, OUT_MOD3 / "generator_3_2.joblib")

    return {
        "seed": seed,
        "jsd_rest": jsd_rest,
        "jsd_focus": jsd_focus,
        "jsd_mean": jsd_mean,
        "discriminator_accuracy": disc_acc,
        "f1_before": f1_before,
        "f1_after": f1_after,
        "delta_f1": delta_f1,
        "max_copy_similarity": max_copy_sim,
    }


def run_module3() -> dict:
    r1 = run_task_3_1()
    r2 = run_task_3_2()
    summary = {"task_3_1": r1, "task_3_2": r2}
    with open(OUT_MOD3 / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    run_module3()
