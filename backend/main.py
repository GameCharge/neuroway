"""
NeuroArt Studio — FastAPI Backend Server.
Connects DSP, Module 2 (NeuroAnalytics), Module 3 (NeuroArchive & Synthetic Dreams),
and serves the Museum-grade WebGL/GLSL + Web Audio Frontend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .data_loader import EEGRecording, build_demo_archive, load_hackathon_dataset, load_uploaded_eeg
from .dsp import extract_window_features, slice_eeg_windows
from .ml_models import NeuroAnalyticsEngine
from .neuro_archive import NeuroArchiveEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="NeuroArt: Brain Activity & Art-Science", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    def __init__(self) -> None:
        self.recordings: dict[str, EEGRecording] = {}
        self.analyzed_cache: dict[str, dict] = {}
        self.ml_engine = NeuroAnalyticsEngine()
        self.archive_engine = NeuroArchiveEngine()
        self.feature_names: list[str] = []

    def initialize(self) -> None:
        """Load real hackathon dataset (or fallback demo archive), extract features, and train Module 2 & 3."""
        hack = load_hackathon_dataset()
        if hack is not None and hack["recordings"] and hack["states_windows"] and hack["archive_windows"]:
            for r in hack["recordings"]:
                self.recordings[r.recording_id] = r

            # Module 2: train on real labeled 2s windows from states.csv (rest / focus / movie)
            X_m2, y_st_m2, y_att_m2, y_ld_m2, g_m2 = [], [], [], [], []
            for item in hack["states_windows"]:
                feat = extract_window_features(item["data"], fs=item["fs"])
                if not self.feature_names:
                    self.feature_names = feat["feature_names"]
                X_m2.append(feat["feature_vector"])
                y_st_m2.append(item["state"])
                y_att_m2.append(float(feat["heuristic_attention"]))
                y_ld_m2.append(float(feat["heuristic_load"]))
                g_m2.append(item["group"])

            self.ml_engine.fit(
                X=np.vstack(X_m2),
                y_state=np.array(y_st_m2),
                y_att=np.array(y_att_m2),
                y_load=np.array(y_ld_m2),
                groups=np.array(g_m2),
                feature_names=self.feature_names,
            )

            # Module 3: fit NeuroArchive on real labeled windows from archive.csv (15 subjects)
            X_m3 = []
            archive_meta = []
            for idx, item in enumerate(hack["archive_windows"]):
                feat = extract_window_features(item["data"], fs=item["fs"])
                X_m3.append(feat["feature_vector"])
                st_label = "rest" if item["condition"] == "eyesclosed" else "focus"
                archive_meta.append(
                    {
                        "recording_id": f"{item['subject_id']}_{item['role']}",
                        "title": f"{item['subject_id']} ({item['role']} · {item['condition']})",
                        "subject_id": item["subject_id"],
                        "t": float((idx % 10) * 2.0),
                        "true_state": st_label,
                        "state": st_label,
                        "iaf": feat["iaf"],
                        "slope": feat["slope"],
                        "connectivity": feat["connectivity"],
                        "bands": feat["bands"],
                        "psd_log": feat["psd_log"],
                    }
                )
            self.archive_engine.fit(
                X=np.vstack(X_m3),
                window_meta=archive_meta,
                feature_names=self.feature_names,
            )
            return

        # Fallback: built-in demo archive
        recs = build_demo_archive()
        for r in recs:
            self.recordings[r.recording_id] = r

        X_all = []
        y_state_all = []
        y_att_all = []
        y_load_all = []
        groups_all = []
        archive_meta = []

        for rec in recs:
            windows = slice_eeg_windows(rec.raw_data, fs=rec.fs, window_sec=2.0, step_sec=0.5)
            for t_center, win in windows:
                feat = extract_window_features(win, fs=rec.fs)
                if not self.feature_names:
                    self.feature_names = feat["feature_names"]
                sample_idx = min(int(t_center * rec.fs), rec.raw_data.shape[1] - 1)
                st = rec.state_timeline[sample_idx] if rec.state_timeline else "relax"
                att = float(rec.attention_timeline[sample_idx]) if rec.attention_timeline is not None else feat["heuristic_attention"]
                ld = float(rec.load_timeline[sample_idx]) if rec.load_timeline is not None else feat["heuristic_load"]

                X_all.append(feat["feature_vector"])
                y_state_all.append(st)
                y_att_all.append(att)
                y_load_all.append(ld)
                groups_all.append(rec.subject_id)
                archive_meta.append(
                    {
                        "recording_id": rec.recording_id,
                        "title": rec.title,
                        "subject_id": rec.subject_id,
                        "t": t_center,
                        "true_state": st,
                        "state": st,
                        "iaf": feat["iaf"],
                        "slope": feat["slope"],
                        "connectivity": feat["connectivity"],
                        "bands": feat["bands"],
                        "psd_log": feat["psd_log"],
                    }
                )

        X_mat = np.vstack(X_all)
        self.ml_engine.fit(
            X=X_mat,
            y_state=np.array(y_state_all),
            y_att=np.array(y_att_all),
            y_load=np.array(y_load_all),
            groups=np.array(groups_all),
            feature_names=self.feature_names,
        )
        self.archive_engine.fit(
            X=X_mat,
            window_meta=archive_meta,
            feature_names=self.feature_names,
        )

    def analyze_recording(self, rec: EEGRecording) -> dict:
        """Run full DSP + Module 2 + Module 3 analysis for a recording and return unified timeline."""
        if rec.recording_id in self.analyzed_cache:
            return self.analyzed_cache[rec.recording_id]

        windows = slice_eeg_windows(rec.raw_data, fs=rec.fs, window_sec=2.0, step_sec=0.25)
        feats = [extract_window_features(win, fs=rec.fs) for _, win in windows]
        X_rec = np.vstack([f["feature_vector"] for f in feats])

        ml_preds = self.ml_engine.predict_windows(X_rec)
        identity = self.archive_engine.identify_recording(X_rec)

        frames = []
        for (t_center, _), feat, pred in zip(windows, feats, ml_preds):
            sample_idx = min(int(t_center * rec.fs), rec.raw_data.shape[1] - 1)
            true_state = rec.state_timeline[sample_idx] if rec.state_timeline else None
            true_att = round(float(rec.attention_timeline[sample_idx]), 3) if rec.attention_timeline is not None else None
            true_load = round(float(rec.load_timeline[sample_idx]), 3) if rec.load_timeline is not None else None

            frames.append(
                {
                    "t": t_center,
                    "bands": feat["bands"],
                    "iaf": feat["iaf"],
                    "slope": feat["slope"],
                    "connectivity": feat["connectivity"],
                    "conn_matrix": feat["conn_matrix"],
                    "raw_preview": feat["raw_preview"],
                    "psd_log": feat["psd_log"],
                    "attention": pred["attention"],
                    "cognitive_load": pred["cognitive_load"],
                    "state": pred["state"],
                    "state_probs": pred["state_probs"],
                    "true_state": true_state,
                    "true_attention": true_att,
                    "true_load": true_load,
                    "is_synthetic": rec.is_synthetic,
                }
            )

        mean_psd = np.mean([f["psd_log"] for f in feats], axis=0)
        mean_iaf = round(float(np.mean([f["iaf"] for f in feats])), 2)
        mean_slope = round(float(np.mean([f["slope"] for f in feats])), 3)
        mean_conn = round(float(np.mean([f["connectivity"] for f in feats])), 3)
        mean_att = round(float(np.mean([p["attention"] for p in ml_preds])), 3)
        mean_load = round(float(np.mean([p["cognitive_load"] for p in ml_preds])), 3)

        # Dominant state
        state_counts: dict[str, int] = {}
        for p in ml_preds:
            state_counts[p["state"]] = state_counts.get(p["state"], 0) + 1
        dominant_state = max(state_counts, key=state_counts.get) if state_counts else "relax"

        # Mean bands across recording
        band_keys = ["delta", "theta", "alpha", "beta", "gamma"]
        mean_bands = {
            k: round(float(np.mean([f["bands"][k] for f in feats])), 4) for k in band_keys
        }

        payload = {
            "recording_id": rec.recording_id,
            "title": rec.title,
            "subject_id": rec.subject_id,
            "fs": rec.fs,
            "channels": rec.channels,
            "duration_sec": round(rec.raw_data.shape[1] / rec.fs, 2),
            "is_synthetic": rec.is_synthetic,
            "summary": {
                "dominant_state": dominant_state,
                "state_distribution": state_counts,
                "mean_attention": mean_att,
                "mean_cognitive_load": mean_load,
                "mean_iaf_hz": mean_iaf,
                "mean_slope": mean_slope,
                "mean_connectivity": mean_conn,
                "mean_bands": mean_bands,
                "psd_freqs": feats[0]["psd_freqs"] if feats else [],
                "mean_psd_log": np.round(mean_psd, 3).tolist(),
            },
            "identity": identity,
            "frames": frames,
            "_feature_matrix": X_rec,  # internal, stripped before JSON response
        }
        self.analyzed_cache[rec.recording_id] = payload
        return payload


STATE = AppState()


@app.on_event("startup")
def startup_event() -> None:
    STATE.initialize()


# ── API Endpoints ──────────────────────────────────────────────────────────────


@app.get("/api/recordings")
def list_recordings() -> dict:
    items = [
        {
            "recording_id": r.recording_id,
            "title": r.title,
            "subject_id": r.subject_id,
            "duration_sec": round(r.raw_data.shape[1] / r.fs, 1),
            "fs": r.fs,
            "n_channels": len(r.channels),
            "is_synthetic": r.is_synthetic,
        }
        for r in STATE.recordings.values()
    ]
    return {"recordings": items}


@app.get("/api/recording/{recording_id}")
def get_recording_analysis(recording_id: str) -> dict:
    rec = STATE.recordings.get(recording_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Recording '{recording_id}' not found.")
    data = STATE.analyze_recording(rec)
    return {k: v for k, v in data.items() if not k.startswith("_")}


@app.get("/api/metrics")
def get_global_metrics() -> dict:
    return {
        "module2": STATE.ml_engine.metrics_report,
        "module3": STATE.archive_engine.id_metrics,
        "archive_map": STATE.archive_engine.get_archive_map(),
        "subjects": list(STATE.archive_engine.subject_profiles.values()),
    }


@app.get("/api/hackathon-summary")
def get_hackathon_summary() -> dict:
    """Return official hackathon submission metrics from Modules 1, 2, and 3."""
    import json

    out: dict = {}
    for key, rel in [
        ("module1", "submission/module_1/metrics.json"),
        ("module2", "submission/module_2/metrics.json"),
        ("module3", "submission/module_3/metrics.json"),
    ]:
        p = ROOT_DIR / rel
        if p.exists():
            with open(p, encoding="utf-8") as f:
                out[key] = json.load(f)
        else:
            out[key] = None
    return out


class SearchRequest(BaseModel):
    recording_id: str
    frame_index: int
    top_k: int = 4


@app.post("/api/archive/search")
def search_archive(req: SearchRequest) -> dict:
    rec = STATE.recordings.get(req.recording_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Recording not found.")
    analyzed = STATE.analyze_recording(rec)
    X_rec = analyzed["_feature_matrix"]
    idx = int(np.clip(req.frame_index, 0, len(X_rec) - 1))
    query_vec = X_rec[idx]
    query_frame = analyzed["frames"][idx]

    result = STATE.archive_engine.search_similar(
        query_vec=query_vec,
        exclude_recording_id=req.recording_id,
        top_k=req.top_k,
    )
    result["query_frame"] = {
        "t": query_frame["t"],
        "state": query_frame["state"],
        "iaf": query_frame["iaf"],
        "bands": query_frame["bands"],
        "psd_log": query_frame["psd_log"],
        "psd_freqs": analyzed["summary"]["psd_freqs"],
    }
    return result


class DreamRequest(BaseModel):
    trajectory: list[str] = ["rest", "focus", "movie", "rest"]
    duration_sec: float = 24.0
    creativity: float = 0.35
    subject_style: Optional[str] = None


@app.post("/api/dream/synthesize")
def synthesize_dream(req: DreamRequest) -> dict:
    duration = float(np.clip(req.duration_sec, 8.0, 60.0))
    creativity = float(np.clip(req.creativity, 0.05, 1.0))
    rec, validation = STATE.archive_engine.synthesize_dream(
        trajectory=req.trajectory,
        duration_sec=duration,
        creativity=creativity,
        subject_style=req.subject_style,
        ml_engine=STATE.ml_engine,
    )
    STATE.recordings[rec.recording_id] = rec
    analyzed = STATE.analyze_recording(rec)
    clean_analyzed = {k: v for k, v in analyzed.items() if not k.startswith("_")}
    return {
        "recording": clean_analyzed,
        "validation": validation,
    }


@app.post("/api/upload")
async def upload_eeg(
    file: UploadFile = File(...),
    fs: float = Form(250.0),
    subject_id: str = Form("Uploaded_Subject"),
) -> dict:
    content = await file.read()
    try:
        rec = load_uploaded_eeg(file.filename or "upload.csv", content, fs=fs, subject_id=subject_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATE.recordings[rec.recording_id] = rec
    # Invalidate cache if re-uploaded with same name
    STATE.analyzed_cache.pop(rec.recording_id, None)
    analyzed = STATE.analyze_recording(rec)
    return {k: v for k, v in analyzed.items() if not k.startswith("_")}


# ── Module 1 Real WebGL -> MP4 Deterministic Exporter ──────────────────────────

@app.get("/api/export/module1/params/{record_id}")
def get_module1_export_params(record_id: str) -> dict:
    """Return exact 750-frame alpha/beta parameters from submission/module_1 for WebGL rendering."""
    import csv

    sub_root = ROOT_DIR / "submission" / "module_1"
    rec_dir = sub_root / record_id
    if not rec_dir.exists():
        rec_dir = sub_root / f"_validation_{record_id}"
    csv_path = rec_dir / "visual_params.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail=f"visual_params.csv not found for {record_id}")

    widths, contrasts, times = [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            times.append(float(row["time_s"]))
            widths.append(float(row["width"]))
            contrasts.append(float(row["contrast"]))

    w_arr = np.array(widths, dtype=np.float64)
    c_arr = np.array(contrasts, dtype=np.float64)
    a_norm = (w_arr - w_arr.min()) / max(float(w_arr.max() - w_arr.min()), 1e-6)
    b_norm = (c_arr - c_arr.min()) / max(float(c_arr.max() - c_arr.min()), 1e-6)
    return {
        "record_id": record_id,
        "n_frames": len(times),
        "times": times,
        "alpha_norm": np.round(a_norm, 5).tolist(),
        "beta_norm": np.round(b_norm, 5).tolist(),
    }


@app.websocket("/ws/export_module1/{record_id}")
async def ws_export_module1(websocket: WebSocket, record_id: str) -> None:
    """
    Receive 750 deterministic 768x432 RGBA frames directly from the browser's WebGL GPU canvas,
    stamp exact white sync squares on frames 100, 375, 650, encode H.264 visual.mp4,
    and mux with audio.wav into neuroart.mp4 (AAC, zero sync offset).
    """
    import subprocess
    import imageio_ffmpeg

    await websocket.accept()
    sub_root = ROOT_DIR / "submission" / "module_1"
    rec_dir = sub_root / record_id
    if not rec_dir.exists():
        rec_dir = sub_root / f"_validation_{record_id}"
    rec_dir.mkdir(parents=True, exist_ok=True)

    W, H, FPS = 768, 432, 25
    SYNC_FRAMES = {100, 375, 650}
    vis_mp4 = rec_dir / "visual.mp4"
    aud_wav = rec_dir / "audio.wav"
    mux_mp4 = rec_dir / "neuroart.mp4"

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-an",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        str(vis_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    frame_idx = 0
    try:
        while True:
            msg = await websocket.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                raw = np.frombuffer(msg["bytes"], dtype=np.uint8)
                if raw.size != W * H * 4:
                    continue
                # WebGL readPixels is bottom-up -> flip vertically to top-down RGB
                rgb = raw.reshape(H, W, 4)[::-1, :, :3].copy()
                # Keep sync corner clean and stamp exact white square on frames 100, 375, 650
                rgb[16:48, 714:746, :] = (4, 6, 11)
                if frame_idx in SYNC_FRAMES:
                    rgb[20:45, 718:743, :] = 255
                proc.stdin.write(rgb.tobytes())
                frame_idx += 1
            elif "text" in msg and msg["text"] == "DONE":
                break
    finally:
        proc.stdin.close()
        proc.wait()

    if aud_wav.exists() and proc.returncode == 0:
        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-i", str(vis_mp4), "-i", str(aud_wav),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                "-ar", "24000", "-ac", "1", "-shortest",
                str(mux_mp4),
            ],
            check=True,
            capture_output=True,
        )

    await websocket.send_json({
        "ok": proc.returncode == 0,
        "record_id": record_id,
        "frames": frame_idx,
        "visual_mp4": str(vis_mp4),
        "neuroart_mp4": str(mux_mp4),
    })
    await websocket.close()


# ── Static Frontend ────────────────────────────────────────────────────────────

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))
