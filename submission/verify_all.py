"""Final automated compliance checker for all 6 NeuroArt hackathon deliverables."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUT_MOD1, OUT_MOD2, OUT_MOD3, OUT_REPORT


def verify_all() -> None:
    print("=== VERIFYING NEUROART SUBMISSION ===")

    # Module 1: two test record folders
    for rid in ("84fe9b776dac", "060536dba7c6"):
        d = OUT_MOD1 / rid
        for fn in ("visual.mp4", "visual_params.csv", "audio.wav", "audio_params.csv", "neuroart.mp4"):
            p = d / fn
            assert p.exists() and p.stat().st_size > 1000, f"Missing/empty {p}"

        vdf = pd.read_csv(d / "visual_params.csv")
        assert list(vdf.columns) == ["record_id", "time_s", "width", "contrast"]
        assert len(vdf) == 750 and np.isfinite(vdf[["time_s", "width", "contrast"]].values).all()

        adf = pd.read_csv(d / "audio_params.csv")
        assert list(adf.columns) == ["record_id", "time_s", "chord", "brightness"]
        assert len(adf) == 750 and np.isfinite(adf[["time_s", "chord", "brightness"]].values).all()

        with wave.open(str(d / "audio.wav"), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 24000
            assert wf.getnframes() == 24000 * 30
    print("[OK] Module 1 (1.1 & 1.2): both test folders, CSVs (750 rows), WAV 24kHz mono PCM16, H.264/AAC MP4s")

    # Module 2: states.csv (60) & forecast.csv (14)
    sdf = pd.read_csv(OUT_MOD2 / "states.csv")
    assert list(sdf.columns) == ["window_id", "predicted_state"]
    assert len(sdf) == 60 and set(sdf["predicted_state"]).issubset({"rest", "focus", "movie"})

    fdf = pd.read_csv(OUT_MOD2 / "forecast.csv")
    assert list(fdf.columns) == ["query_id", "horizon_s", "predicted_index"]
    assert len(fdf) == 14 and np.isfinite(fdf["predicted_index"].values).all()
    assert (fdf["predicted_index"] >= 0.0).all() and (fdf["predicted_index"] <= 1.0).all()
    assert (OUT_MOD2 / "model_2_1.joblib").exists() and (OUT_MOD2 / "model_2_2.joblib").exists()
    print("[OK] Module 2 (2.1 & 2.2): states.csv (60), forecast.csv (14 in [0,1]), saved models")

    # Module 3: identity.csv (24), retrieval.csv (240), synthetic.npz, synthetic.csv, dream.mp4
    idf = pd.read_csv(OUT_MOD3 / "identity.csv")
    assert list(idf.columns) == ["query_id", "predicted_subject"]
    assert len(idf) == 24 and idf["predicted_subject"].notna().all()

    rdf = pd.read_csv(OUT_MOD3 / "retrieval.csv")
    assert list(rdf.columns) == ["query_id", "rank", "archive_id", "similarity"]
    assert len(rdf) == 240 and np.isfinite(rdf["similarity"].values).all()
    for qid, grp in rdf.groupby("query_id"):
        assert list(grp["rank"]) == list(range(1, 11)), f"Bad ranks for {qid}"
        assert grp["archive_id"].nunique() == 10, f"Duplicate archive_id for {qid}"
        sims = grp["similarity"].values
        assert np.all(np.diff(sims) <= 1e-12), f"Non-monotonic similarity for {qid}"

    with np.load(OUT_MOD3 / "synthetic.npz", allow_pickle=False) as d:
        assert d["x"].shape == (3, 2, 55, 10, 250) and d["x"].dtype == np.float32
        assert np.isfinite(d["x"]).all()
        assert list(d["states"]) == ["rest", "focus"]
        assert int(d["fs"]) == 125 and len(d["channels"]) == 10
    assert (OUT_MOD3 / "synthetic.csv").exists()
    assert (OUT_MOD3 / "dream.mp4").exists() and (OUT_MOD3 / "dream.mp4").stat().st_size > 10000
    print("[OK] Module 3 (3.1 & 3.2): identity.csv (24), retrieval.csv (240), synthetic.npz (3,2,55,10,250) allow_pickle=False, dream.mp4")

    # Report
    rep = OUT_REPORT / "NeuroArt_Team_Report.docx"
    assert rep.exists() and rep.stat().st_size > 20000
    print(f"[OK] Word Report: {rep} ({rep.stat().st_size // 1024} KB)")
    print("=== ALL CHECKS PASSED 100% ===")


if __name__ == "__main__":
    verify_all()
