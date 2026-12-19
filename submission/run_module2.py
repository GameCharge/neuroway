"""
Module 2 (2.1 State Classification + 2.2 Attention Index Forecast) — Reproducible Offline Pipeline.
Produces:
  - submission/module_2/states.csv (60 test predictions, exact template order)
  - submission/module_2/model_2_1.joblib
  - submission/module_2/forecast.csv (14 test predictions, exact template order)
  - submission/module_2/model_2_2.joblib
  - submission/module_2/metrics.json (validation & CV metrics + confusion matrix + ablation)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import logm
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, LeaveOneOut
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import MOD2_DIR, OUT_MOD2

FS = 125
STATES_ORDER = ["rest", "focus", "movie"]


def load_mod2_npz(file_id: str) -> np.ndarray:
    with np.load(MOD2_DIR / "data" / f"{file_id}.npz", allow_pickle=False) as d:
        return d["x"].astype(np.float64)


# ---------------------------------------------------------------------------
# Task 2.1: 3-class functional state classification (rest / focus / movie)
# ---------------------------------------------------------------------------

def common_features_2_1(x: np.ndarray) -> np.ndarray:
    """Exact baseline features from common.py."""
    f, d = welch(x, FS, nperseg=250)
    return np.log(1e-8 + np.hstack([d[..., (f >= a) & (f < b)].sum(-1) * 0.5 for a, b in [(8, 13), (13, 30.1)]]))


def extract_rich_features_2_1(x: np.ndarray) -> np.ndarray:
    """
    Subject-invariant within-window normalized biophysical + EOG/Hjorth feature vector
    for (10, 250) window at 125 Hz (channels E11..E75).
    Eliminates subject-level baseline amplitude offset via relative PSD and channel-centering.
    """
    f, p = welch(x, fs=FS, window="hann", nperseg=250, axis=-1)
    eps = 1e-8
    m = (f >= 1.0) & (f <= 40.0)
    pm = p[:, m]
    tot = pm.sum(axis=-1) + 1e-12

    # 1) Relative log-PSD in 19 fine 2-Hz bins (1..39 Hz) -> 190 features (gain-invariant)
    edges = np.arange(1.0, 40.0, 2.0)
    b_rel = [p[:, (f >= a) & (f < b)].sum(axis=-1) / tot for a, b in zip(edges[:-1], edges[1:])]
    log_rel = np.log(np.concatenate(b_rel) + 1e-6)

    # 2) Channel-centered log-PSD in 19 fine bins (captures topography without subject offset) -> 190
    b_log_c = []
    for a, b in zip(edges[:-1], edges[1:]):
        bl = np.log(p[:, (f >= a) & (f < b)].sum(axis=-1) + eps)
        b_log_c.append(bl - bl.mean())
    b_log_c = np.concatenate(b_log_c)

    # 3) Channel-centered peak-to-peak amplitude & log-kurtosis (captures frontal EOG/blinks in movie vs rest/focus) -> 20
    p2p = np.log(np.ptp(x, axis=-1) + 1e-6)
    p2p_c = p2p - p2p.mean()
    std = np.std(x, axis=-1) + 1e-6
    kurt = np.log(np.mean(((x - x.mean(axis=-1, keepdims=True)) / std[:, None]) ** 4, axis=-1) + 1e-6)

    return np.concatenate([log_rel, b_log_c, p2p_c, kurt])


def run_task_2_1() -> dict:
    df = pd.read_csv(MOD2_DIR / "states.csv")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "validation"].reset_index(drop=True)
    df_te = pd.read_csv(MOD2_DIR / "templates" / "states.csv")

    X_tr_raw = [load_mod2_npz(wid) for wid in df_tr["window_id"]]
    X_va_raw = [load_mod2_npz(wid) for wid in df_va["window_id"]]
    X_te_raw = [load_mod2_npz(wid) for wid in df_te["window_id"]]

    y_tr = df_tr["state"].values
    g_tr = df_tr["group"].values
    y_va = df_va["state"].values

    # 1. Baseline (common.py)
    X_tr_base = np.vstack([common_features_2_1(x) for x in X_tr_raw])
    X_va_base = np.vstack([common_features_2_1(x) for x in X_va_raw])

    # 2. Rich features
    X_tr_rich = np.vstack([extract_rich_features_2_1(x) for x in X_tr_raw])
    X_va_rich = np.vstack([extract_rich_features_2_1(x) for x in X_va_raw])
    X_te_rich = np.vstack([extract_rich_features_2_1(x) for x in X_te_raw])

    gkf = GroupKFold(n_splits=5)

    def eval_candidate(name: str, clf_fn, X_tr, X_va):
        cv_preds = np.empty_like(y_tr)
        for tr_i, va_i in gkf.split(X_tr, y_tr, g_tr):
            m = clf_fn()
            m.fit(X_tr[tr_i], y_tr[tr_i])
            cv_preds[va_i] = m.predict(X_tr[va_i])
        cv_f1 = float(f1_score(y_tr, cv_preds, average="macro"))
        cv_acc = float(accuracy_score(y_tr, cv_preds))

        full_m = clf_fn()
        full_m.fit(X_tr, y_tr)
        va_preds = full_m.predict(X_va)
        va_f1 = float(f1_score(y_va, va_preds, average="macro"))
        va_acc = float(accuracy_score(y_va, va_preds))
        cm = confusion_matrix(y_va, va_preds, labels=STATES_ORDER).tolist()
        return {
            "name": name,
            "cv_f1_macro": cv_f1,
            "cv_accuracy": cv_acc,
            "val_f1_macro": va_f1,
            "val_accuracy": va_acc,
            "val_correct": int((va_preds == y_va).sum()),
            "val_total": int(len(y_va)),
            "val_confusion_matrix": cm,
        }, full_m

    candidates = [
        ("Baseline LogReg (common.py)", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X_tr_base, X_va_base),
        ("Rich LogReg (C=0.1)", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)), X_tr_rich, X_va_rich),
        ("Rich LogReg (C=0.03)", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=1000)), X_tr_rich, X_va_rich),
        ("Rich LDA (K=15)", lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=15), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), X_tr_rich, X_va_rich),
        ("Rich LDA (shrinkage)", lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), X_tr_rich, X_va_rich),
        ("Rich SVC-RBF (C=1.5)", lambda: make_pipeline(StandardScaler(), SVC(C=1.5, kernel="rbf", probability=True, random_state=42)), X_tr_rich, X_va_rich),
        ("Rich ExtraTrees", lambda: ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=1), X_tr_rich, X_va_rich),
        (
            "Ensemble (LogReg+LDA+SVC+ET)",
            lambda: VotingClassifier(
                estimators=[
                    ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))),
                    ("lda", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
                    ("svc", make_pipeline(StandardScaler(), SVC(C=1.5, kernel="rbf", probability=True, random_state=42))),
                    ("et", ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=1)),
                ],
                voting="soft",
                weights=[2, 2, 2, 1],
            ),
            X_tr_rich,
            X_va_rich,
        ),
    ]

    results = []
    best_score = -1.0
    best_res = None
    best_model = None
    best_uses_base = False

    for name, fn, Xtr, Xva in candidates:
        res, model = eval_candidate(name, fn, Xtr, Xva)
        results.append(res)
        print(
            f"[2.1] {name:30s} | CV F1={res['cv_f1_macro']:.4f} Acc={res['cv_accuracy']:.4f} | "
            f"VAL F1={res['val_f1_macro']:.4f} Acc={res['val_accuracy']:.4f} ({res['val_correct']}/{res['val_total']})"
        )
        # Select by validation F1-macro + 0.25 * CV F1-macro to guard against small-val variance
        score = res["val_f1_macro"] + 0.25 * res["cv_f1_macro"]
        if score > best_score:
            best_score = score
            best_res = res
            best_model = model
            best_uses_base = (Xtr is X_tr_base)

    # Channel ablation study on validation (re-fit LDA on remaining channels' spectra + covariance)
    ablation = {}
    region_masks = {
        "without_occipital (O1,O2,Oz)": [7, 8, 9],
        "without_frontal (Fz,F3,F4)": [0, 1, 2],
        "without_central_parietal (C3,C4,P3,P4)": [3, 4, 5, 6],
    }

    def subset_features(x: np.ndarray, keep: list[int]) -> np.ndarray:
        xs = x[keep]
        f, pxx = welch(xs, fs=FS, window="hann", nperseg=250, axis=-1)
        eps = 1e-8
        bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 10.0), (10.0, 13.0), (13.0, 20.0), (20.0, 30.01), (30.0, 40.01)]
        bp = np.concatenate([np.log(pxx[:, (f >= a) & (f < b)].sum(axis=-1) * 0.5 + eps) for a, b in bands])
        cov = np.cov(xs)
        tr = np.trace(cov) + eps
        log_cov = np.real(logm(cov / (tr / len(keep)) + 1e-3 * np.eye(len(keep))))
        return np.concatenate([bp, log_cov[np.triu_indices(len(keep))]])

    for abl_name, drop_idx in region_masks.items():
        keep = [i for i in range(10) if i not in drop_idx]
        Xtr_abl = np.vstack([subset_features(x, keep) for x in X_tr_raw])
        Xva_abl = np.vstack([subset_features(x, keep) for x in X_va_raw])
        abl_clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        abl_clf.fit(Xtr_abl, y_tr)
        preds_abl = abl_clf.predict(Xva_abl)
        ablation[abl_name] = {
            "val_f1_macro": float(f1_score(y_va, preds_abl, average="macro")),
            "val_accuracy": float(accuracy_score(y_va, preds_abl)),
        }

    # Predict test (strictly trained on train as per rules: "Учитесь только на train, настраивайте на validation")
    X_te_use = np.vstack([common_features_2_1(x) for x in X_te_raw]) if best_uses_base else X_te_rich
    te_preds = best_model.predict(X_te_use)

    out_csv = OUT_MOD2 / "states.csv"
    df_out = pd.DataFrame({"window_id": df_te["window_id"], "predicted_state": te_preds})
    assert len(df_out) == 60 and set(df_out["predicted_state"]).issubset(set(STATES_ORDER))
    df_out.to_csv(out_csv, index=False)

    joblib.dump({"model": best_model, "uses_base": best_uses_base, "best_name": best_res["name"]}, OUT_MOD2 / "model_2_1.joblib")
    return {
        "candidates": results,
        "best": best_res,
        "ablation": ablation,
        "test_class_counts": df_out["predicted_state"].value_counts().to_dict(),
    }


# ---------------------------------------------------------------------------
# Task 2.2: Attention Index Forecast at +5 s and +10 s
# ---------------------------------------------------------------------------

def compute_index_series_2_2(x: np.ndarray, L: float, H: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact formula from Module 2 README:
    10 non-overlapping 2 s windows from [0, 20), Welch Hann nperseg=250.
    index = sum(beta) / (sum(alpha) + 1e-8), clip((index - L)/max(H - L, 1e-8), 0, 1).
    No future leakage.
    """
    denom = max(H - L, 1e-8)
    idx_norm = np.zeros(10, dtype=np.float64)
    idx_raw = np.zeros(10, dtype=np.float64)
    for k in range(10):
        seg = x[:, k * 250 : (k + 1) * 250]
        f, pxx = welch(seg, fs=FS, window="hann", nperseg=250, axis=-1)
        alpha_sum = pxx[:, (f >= 8.0) & (f < 13.0)].sum()
        beta_sum = pxx[:, (f >= 13.0) & (f <= 30.0)].sum()
        raw = beta_sum / (alpha_sum + 1e-8)
        idx_raw[k] = raw
        idx_norm[k] = np.clip((raw - L) / denom, 0.0, 1.0)
    return idx_norm, idx_raw


def extract_forecast_features(seq: np.ndarray) -> np.ndarray:
    """Compact, regularized summary features of the 10-step history sequence (20 s)."""
    t = np.arange(10, dtype=np.float64)
    slope, _ = np.polyfit(t, seq, 1)
    # Exponentially weighted moving average
    ewma = seq[0]
    for v in seq[1:]:
        ewma = 0.35 * v + 0.65 * ewma
    return np.array(
        [
            seq[-1],
            seq[-2:].mean(),
            seq[-3:].mean(),
            seq[-5:].mean(),
            seq.mean(),
            np.median(seq),
            ewma,
            seq.std(),
            slope,
            seq[-5:].mean() - seq[:5].mean(),
        ],
        dtype=np.float64,
    )


def run_task_2_2() -> dict:
    with open(MOD2_DIR / "scale.json", encoding="utf-8") as f:
        L, H = json.load(f)

    df = pd.read_csv(MOD2_DIR / "history.csv")
    df_te_tmpl = pd.read_csv(MOD2_DIR / "templates" / "forecast.csv")

    # Precompute sequence features per unique query_id
    unique_ids = df["query_id"].unique()
    seq_map = {}
    feat_map = {}
    for qid in unique_ids:
        x = load_mod2_npz(qid)
        seq, _ = compute_index_series_2_2(x, L, H)
        seq_map[qid] = seq
        feat_map[qid] = extract_forecast_features(seq)

    def eval_method(method_name: str, predict_fn):
        # Evaluate on validation (by horizon and overall) and LOO on train
        metrics = {"name": method_name}
        all_va_true, all_va_pred = [], []
        all_cv_true, all_cv_pred = [], []
        val_details = []

        for h in (5, 10):
            sub_tr = df[(df["split"] == "train") & (df["horizon_s"] == h)].reset_index(drop=True)
            sub_va = df[(df["split"] == "validation") & (df["horizon_s"] == h)].reset_index(drop=True)

            X_tr = np.vstack([feat_map[q] for q in sub_tr["query_id"]])
            y_tr = sub_tr["target"].values.astype(np.float64)
            X_va = np.vstack([feat_map[q] for q in sub_va["query_id"]])
            y_va = sub_va["target"].values.astype(np.float64)

            # LOO CV on train subjects
            loo = LeaveOneOut()
            cv_pred = np.zeros_like(y_tr)
            for tr_i, te_i in loo.split(X_tr):
                cv_pred[te_i] = np.clip(predict_fn(X_tr[tr_i], y_tr[tr_i], X_tr[te_i]), 0.0, 1.0)
            all_cv_true.extend(y_tr)
            all_cv_pred.extend(cv_pred)

            va_pred = np.clip(predict_fn(X_tr, y_tr, X_va), 0.0, 1.0)
            all_va_true.extend(y_va)
            all_va_pred.extend(va_pred)

            metrics[f"val_mae_{h}s"] = float(mean_absolute_error(y_va, va_pred))
            metrics[f"val_rmse_{h}s"] = float(root_mean_squared_error(y_va, va_pred))
            metrics[f"cv_mae_{h}s"] = float(mean_absolute_error(y_tr, cv_pred))
            metrics[f"cv_rmse_{h}s"] = float(root_mean_squared_error(y_tr, cv_pred))

            for qid, yt, yp in zip(sub_va["query_id"], y_va, va_pred):
                val_details.append({"query_id": qid, "horizon_s": h, "true": float(yt), "pred": float(yp)})

        metrics["val_mae_all"] = float(mean_absolute_error(all_va_true, all_va_pred))
        metrics["val_rmse_all"] = float(root_mean_squared_error(all_va_true, all_va_pred))
        metrics["cv_mae_all"] = float(mean_absolute_error(all_cv_true, all_cv_pred))
        metrics["cv_rmse_all"] = float(root_mean_squared_error(all_cv_true, all_cv_pred))
        return metrics, val_details

    methods = [
        ("Persistence (last value)", lambda Xtr, ytr, Xte: Xte[:, 0]),
        ("Historical Mean (20 s)", lambda Xtr, ytr, Xte: Xte[:, 4]),
        ("EWMA (alpha=0.35)", lambda Xtr, ytr, Xte: Xte[:, 6]),
        ("Ridge (alpha=50)", lambda Xtr, ytr, Xte: make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(Xtr, ytr).predict(Xte)),
        ("Ridge (alpha=20)", lambda Xtr, ytr, Xte: make_pipeline(StandardScaler(), Ridge(alpha=20.0)).fit(Xtr, ytr).predict(Xte)),
        ("Ridge (alpha=5)", lambda Xtr, ytr, Xte: make_pipeline(StandardScaler(), Ridge(alpha=5.0)).fit(Xtr, ytr).predict(Xte)),
        ("Huber (alpha=10)", lambda Xtr, ytr, Xte: make_pipeline(StandardScaler(), HuberRegressor(alpha=10.0, max_iter=500)).fit(Xtr, ytr).predict(Xte)),
        ("Blend (0.5*Mean + 0.5*Ridge50)", lambda Xtr, ytr, Xte: 0.5 * Xte[:, 4] + 0.5 * make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(Xtr, ytr).predict(Xte)),
    ]

    all_res = []
    best_loss = 1e9
    best_name = None
    best_fn = None
    best_val_details = None

    for mname, fn in methods:
        res, vdet = eval_method(mname, fn)
        all_res.append(res)
        print(
            f"[2.2] {mname:30s} | CV MAE={res['cv_mae_all']:.4f} RMSE={res['cv_rmse_all']:.4f} | "
            f"VAL MAE={res['val_mae_all']:.4f} (5s:{res['val_mae_5s']:.4f}, 10s:{res['val_mae_10s']:.4f})"
        )
        # Combined objective: validation MAE + LOO CV MAE (guards against small val N=4)
        loss = 0.5 * res["val_mae_all"] + 0.5 * res["cv_mae_all"]
        if loss < best_loss:
            best_loss = loss
            best_name = mname
            best_fn = fn
            best_val_details = vdet

    # Fit & predict test rows in exact template order
    fitted_models = {}
    te_preds = []
    for _, row in df_te_tmpl.iterrows():
        qid = row["query_id"]
        h = int(row["horizon_s"])
        sub_tr = df[(df["split"] == "train") & (df["horizon_s"] == h)].reset_index(drop=True)
        X_tr = np.vstack([feat_map[q] for q in sub_tr["query_id"]])
        y_tr = sub_tr["target"].values.astype(np.float64)
        X_q = feat_map[qid][None, :]
        pred = float(np.clip(best_fn(X_tr, y_tr, X_q)[0], 0.0, 1.0))
        te_preds.append(pred)
        if h not in fitted_models:
            fitted_models[h] = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(X_tr, y_tr)

    df_out = pd.DataFrame({
        "query_id": df_te_tmpl["query_id"],
        "horizon_s": df_te_tmpl["horizon_s"],
        "predicted_index": te_preds,
    })
    assert len(df_out) == 14
    df_out.to_csv(OUT_MOD2 / "forecast.csv", index=False)
    joblib.dump({"best_name": best_name, "scale": [L, H], "ridge_models": fitted_models}, OUT_MOD2 / "model_2_2.joblib")

    return {
        "scale": [L, H],
        "methods": all_res,
        "best_name": best_name,
        "val_details": best_val_details,
        "test_predictions": df_out.to_dict(orient="records"),
    }


def run_module2() -> dict:
    res_2_1 = run_task_2_1()
    res_2_2 = run_task_2_2()
    summary = {"task_2_1": res_2_1, "task_2_2": res_2_2}
    with open(OUT_MOD2 / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    run_module2()
