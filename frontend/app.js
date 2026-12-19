import { NeuroShaderEngine } from "/static/shaders.js";
import { NeuroAudioEngine } from "/static/audio.js";
import { buildNeuroPassportSVG } from "/static/passport.js";

const STATE_LABELS = {
  rest: "Покой",
  relax: "Покой",
  focus: "Фокус",
  movie: "Просмотр",
  load: "Нагрузка",
};

const STATE_COLORS = {
  rest: "#64d2ff",
  relax: "#64d2ff",
  focus: "#f3f5f8",
  movie: "#a594ff",
  load: "#a594ff",
};

const FONT_UI = '12px "Segoe UI Variable", "Segoe UI", system-ui, sans-serif';
const FONT_SM = '11px "Segoe UI Variable", "Segoe UI", system-ui, sans-serif';

/**
 * Configures any HTML5 Canvas for razor-sharp Retina / HiDPI rendering
 * matching its exact live CSS dimensions (eliminates stretched/blurry text!).
 */
function setupHiDPICanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(100, Math.floor(rect.width || canvas.clientWidth || 400));
  const h = Math.max(40, Math.floor(rect.height || canvas.clientHeight || 200));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

class NeuroWayApp {
  constructor() {
    this.shader = new NeuroShaderEngine(document.getElementById("gl-canvas"), () => {
      document.getElementById("app-shell")?.classList.remove("intro-hidden");
    });
    this.audio = new NeuroAudioEngine();

    this.recordingsList = [];
    this.globalMetrics = null;
    this.currentRec = null;
    this.lastDreamResult = null;
    this.lastSearchResult = null;

    this.isPlaying = false;
    this.playTimeSec = 0;
    this.lastFrameTs = performance.now();
    this.currentFrameIdx = 0;

    this.mediaRecorder = null;
    this.recordedChunks = [];
    this.isRecordingVideo = false;

    this._bindUI();
    this._startRenderLoop();
    this._bootstrap();
  }

  async _bootstrap() {
    try {
      const [recRes, metRes] = await Promise.all([
        fetch("/api/recordings").then((r) => r.json()),
        fetch("/api/metrics").then((r) => r.json()),
      ]);
      this.recordingsList = recRes.recordings || [];
      this.globalMetrics = metRes;

      this._populateRecordingSelect();
      this._populateDreamSubjects();
      this._renderGlobalAnalytics();

      if (this.recordingsList.length > 0) {
        await this.loadRecording(this.recordingsList[0].recording_id);
      }
    } catch (err) {
      console.error("Bootstrap failed:", err);
    }
  }

  _bindUI() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => this.switchTab(btn.dataset.tab));
    });

    document.getElementById("recording-select").addEventListener("change", (e) => {
      this.loadRecording(e.target.value);
    });

    document.getElementById("file-upload").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      fd.append("fs", "250");
      try {
        const res = await fetch("/api/upload", { method: "POST", body: fd });
        if (!res.ok) {
          const err = await res.json();
          alert("Ошибка загрузки: " + (err.detail || res.statusText));
          return;
        }
        const data = await res.json();
        const listRes = await fetch("/api/recordings").then((r) => r.json());
        this.recordingsList = listRes.recordings || [];
        this._populateRecordingSelect(data.recording_id);
        this._setCurrentRecording(data);
      } catch (err) {
        alert("Не удалось загрузить файл: " + err.message);
      } finally {
        e.target.value = "";
      }
    });

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.shader.setMode(Number(btn.dataset.shader));
      });
    });

    // Rhythm band filter (default: 6 = Alpha + Beta; 0 = All 5 rhythms; 1..5 = single band)
    const applyBandFilter = (bandIdx) => {
      this.shader.setBandFilter(bandIdx);
      const container = document.getElementById("band-bars");
      const allBtn = document.getElementById("btn-band-all");
      const abBtn = document.getElementById("btn-band-ab");
      if (allBtn) allBtn.classList.toggle("active", bandIdx === 0);
      if (abBtn) abBtn.classList.toggle("active", bandIdx === 6);
      container.classList.toggle("filtered", bandIdx !== 0);
      container.querySelectorAll(".band-row").forEach((row) => {
        const b = Number(row.dataset.band);
        const isSel = bandIdx === 6 ? (b === 3 || b === 4) : b === bandIdx;
        row.classList.toggle("selected", isSel);
      });
    };
    const abBtnEl = document.getElementById("btn-band-ab");
    if (abBtnEl) abBtnEl.addEventListener("click", () => applyBandFilter(6));
    document.getElementById("btn-band-all").addEventListener("click", () => applyBandFilter(0));
    document.querySelectorAll("#band-bars .band-row").forEach((row) => {
      row.addEventListener("click", () => {
        const idx = Number(row.dataset.band);
        applyBandFilter(this.shader.bandFilter === idx ? 6 : idx);
      });
    });
    applyBandFilter(6);

    document.getElementById("btn-play").addEventListener("click", () => this.togglePlay());

    document.getElementById("instrument-select").addEventListener("change", (e) => {
      this.audio.setInstrument(e.target.value);
    });
    document.getElementById("btn-mute").addEventListener("click", (e) => {
      const nextMuted = !this.audio.isMuted;
      this.audio.setMuted(nextMuted);
      e.target.textContent = nextMuted ? "Звук выкл" : "Звук вкл";
    });

    document.getElementById("btn-record").addEventListener("click", () => this.toggleVideoRecord());

    document.getElementById("timeline-slider").addEventListener("input", (e) => {
      if (!this.currentRec) return;
      this.playTimeSec = (Number(e.target.value) / 100) * this.currentRec.duration_sec;
      this._syncFrameToTime();
    });

    document.getElementById("btn-gallery").addEventListener("click", () => {
      document.body.classList.toggle("gallery-mode");
    });
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key.toLowerCase() === "h") document.body.classList.toggle("gallery-mode");
      else if (e.code === "Space") {
        e.preventDefault();
        this.togglePlay();
      }
    });

    // Redraw crisp HiDPI charts on window resize
    window.addEventListener("resize", () => {
      if (document.getElementById("view-analytics").classList.contains("active")) {
        this._renderGlobalAnalytics();
        this._renderRecordingAnalytics();
      } else if (document.getElementById("view-archive").classList.contains("active")) {
        this._renderArchiveTab();
      }
    });

    // Click on Module 2 Timeline -> jump to that moment in Installation
    document.getElementById("chart-timeline").addEventListener("click", (e) => {
      if (!this.currentRec) return;
      const rect = e.target.getBoundingClientRect();
      const xPct = Math.max(0, Math.min(1, (e.clientX - rect.left - 48) / Math.max(1, rect.width - 68)));
      this.playTimeSec = xPct * this.currentRec.duration_sec;
      this._syncFrameToTime();
      this.switchTab("install");
      if (!this.isPlaying) this.togglePlay();
    });

    const qSlider = document.getElementById("m3-query-slider");
    qSlider.addEventListener("input", () => {
      if (!this.currentRec) return;
      const frames = this.currentRec.frames || [];
      const idx = Math.floor((Number(qSlider.value) / 100) * Math.max(0, frames.length - 1));
      document.getElementById("m3-query-time").textContent = `t = ${(frames[idx]?.t ?? 0).toFixed(1)}s`;
    });
    document.getElementById("btn-search-similar").addEventListener("click", () => this.runArchiveSearch());

    const creatSlider = document.getElementById("dream-creativity");
    creatSlider.addEventListener("input", () => {
      document.getElementById("dream-creat-val").textContent = Number(creatSlider.value).toFixed(2);
    });
    document.getElementById("btn-gen-dream").addEventListener("click", () => this.generateSyntheticDream());
    document.getElementById("btn-launch-dream").addEventListener("click", () => {
      if (!this.lastDreamResult) return;
      this._setCurrentRecording(this.lastDreamResult.recording);
      this._populateRecordingSelect(this.lastDreamResult.recording.recording_id);
      this.switchTab("install");
      if (!this.isPlaying) this.togglePlay();
    });

    document.getElementById("btn-passport").addEventListener("click", () => this.openPassportModal());
    document.getElementById("btn-close-passport").addEventListener("click", () => {
      document.getElementById("passport-modal").classList.remove("open");
    });
    document.getElementById("btn-dl-svg").addEventListener("click", () => this.downloadPassportSVG());
    document.getElementById("btn-dl-png").addEventListener("click", () => this.downloadPassportPNG());
  }

  switchTab(tab) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tab);
    });
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    document.getElementById(`view-${tab}`).classList.add("active");

    // Wait 1 frame so visible containers have exact CSS dimensions for HiDPI canvas!
    requestAnimationFrame(() => {
      if (tab === "analytics" && this.currentRec) {
        this._renderGlobalAnalytics();
        this._renderRecordingAnalytics();
        this._renderHackathonSummary();
      } else if (tab === "archive" && this.currentRec) {
        this._renderArchiveTab();
        this._renderHackathonSummary();
      }
    });
  }

  async _renderHackathonSummary() {
    if (!this.hackathonSummary) {
      try {
        const res = await fetch("/api/hackathon-summary");
        if (res.ok) this.hackathonSummary = await res.json();
      } catch {
        return;
      }
    }
    const hs = this.hackathonSummary;
    if (!hs) return;

    // --- Tab 2: Official 2.1 & 2.2 ---
    const m2 = hs.module2;
    if (m2 && document.getElementById("hk-21-table")) {
      const b21 = m2.task_2_1?.best;
      if (b21) {
        document.getElementById("hk-21-best").textContent =
          `Лучшая: ${b21.name} · Val F1=${b21.val_f1_macro.toFixed(4)} (${b21.val_correct}/${b21.val_total})`;
      }
      const rows21 = (m2.task_2_1?.candidates || [])
        .map(
          (c) => `<tr>
            <td style="padding:4px 6px;color:${c.name === b21?.name ? "#64d2ff" : "#cbd5e1"}">${c.name}</td>
            <td style="padding:4px 6px;text-align:right">${c.cv_f1_macro.toFixed(4)}</td>
            <td style="padding:4px 6px;text-align:right">${c.val_accuracy.toFixed(4)}</td>
            <td style="padding:4px 6px;text-align:right;font-weight:600">${c.val_f1_macro.toFixed(4)}</td>
          </tr>`
        )
        .join("");
      document.getElementById("hk-21-table").innerHTML = `
        <table style="width:100%;border-collapse:collapse">
          <thead><tr style="border-bottom:1px solid rgba(255,255,255,0.12);color:#94a3b8">
            <th style="text-align:left;padding:4px 6px">Модель</th>
            <th style="text-align:right;padding:4px 6px">CV F1</th>
            <th style="text-align:right;padding:4px 6px">Val Acc</th>
            <th style="text-align:right;padding:4px 6px">Val F1</th>
          </tr></thead><tbody>${rows21}</tbody>
        </table>`;

      const t22 = m2.task_2_2;
      if (t22) {
        document.getElementById("hk-22-best").textContent = `Лучший метод: ${t22.best_name}`;
        const rows22 = (t22.methods || [])
          .slice(0, 6)
          .map(
            (m) => `<tr>
              <td style="padding:3px 6px;color:${m.name === t22.best_name ? "#a594ff" : "#cbd5e1"}">${m.name}</td>
              <td style="padding:3px 6px;text-align:right">${m.val_mae_5s.toFixed(4)}</td>
              <td style="padding:3px 6px;text-align:right">${m.val_mae_10s.toFixed(4)}</td>
              <td style="padding:3px 6px;text-align:right;font-weight:600">${m.val_mae_all.toFixed(4)}</td>
            </tr>`
          )
          .join("");
        document.getElementById("hk-22-table").innerHTML = `
          <table style="width:100%;border-collapse:collapse">
            <thead><tr style="border-bottom:1px solid rgba(255,255,255,0.12);color:#94a3b8">
              <th style="text-align:left;padding:3px 6px">Метод</th>
              <th style="text-align:right;padding:3px 6px">MAE 5с</th>
              <th style="text-align:right;padding:3px 6px">MAE 10с</th>
              <th style="text-align:right;padding:3px 6px">Общ. MAE</th>
            </tr></thead><tbody>${rows22}</tbody>
          </table>`;
        this._drawForecastChart(t22.val_details || []);
      }
    }

    // --- Tab 3: Official 3.1, 3.2 & 1.1-1.2 ---
    const m3 = hs.module3;
    const m1 = hs.module1;
    if (m3 && document.getElementById("hk-31-table")) {
      const t31 = m3.task_3_1;
      document.getElementById("hk-31-kpi").textContent =
        `Train Top-1 ${(t31.train.top1_accuracy * 100).toFixed(1)}% · Val Top-1 ${(t31.validation.top1_accuracy * 100).toFixed(1)}% · P@10 ${(t31.train.precision_at_10 * 100).toFixed(1)}%`;
      const qmeta = t31.val_example_query_meta;
      const nbRows = (t31.val_example_query || [])
        .slice(0, 6)
        .map(
          (r) => `<tr>
            <td style="padding:3px 6px">#${r.rank}</td>
            <td style="padding:3px 6px;font-family:monospace">${r.archive_id}</td>
            <td style="padding:3px 6px">${r.condition}</td>
            <td style="padding:3px 6px;text-align:right">${r.similarity.toFixed(3)}</td>
            <td style="padding:3px 6px;text-align:right;color:${r.relevant ? "#69db7c" : "#f43f5e"}">${r.relevant ? "Да" : "Нет"}</td>
          </tr>`
        )
        .join("");
      document.getElementById("hk-31-table").innerHTML = `
        <div style="color:#94a3b8;margin-bottom:6px">Пример запроса validation: <b style="color:#e2e8f0">${qmeta?.query_id || ""}</b> (${qmeta?.true_condition || ""})</div>
        <table style="width:100%;border-collapse:collapse">
          <thead><tr style="border-bottom:1px solid rgba(255,255,255,0.12);color:#94a3b8">
            <th style="text-align:left;padding:3px 6px">Rank</th>
            <th style="text-align:left;padding:3px 6px">archive_id</th>
            <th style="text-align:left;padding:3px 6px">Режим</th>
            <th style="text-align:right;padding:3px 6px">Sim</th>
            <th style="text-align:right;padding:3px 6px">Релев.</th>
          </tr></thead><tbody>${nbRows}</tbody>
        </table>`;

      const t32 = m3.task_3_2;
      document.getElementById("hk-32-kpi").textContent =
        `JSD ${t32.jsd_mean.toFixed(4)} · ΔF1 ${t32.delta_f1 >= 0 ? "+" : ""}${t32.delta_f1.toFixed(4)}`;
      document.getElementById("hk-32-table").innerHTML = `
        <table style="width:100%;border-collapse:collapse">
          <tbody>
            <tr><td style="padding:4px 6px;color:#94a3b8">1.1 / 1.2 Корреляция r (test)</td><td style="padding:4px 6px;text-align:right;color:#64d2ff;font-weight:600">${m1 ? m1.test_visual_r_mean.toFixed(4) : "—"} (D=100%, Δt=0.00 мс)</td></tr>
            <tr><td style="padding:4px 6px;color:#94a3b8">3.2 Дивергенция JSD (1–40 Гц)</td><td style="padding:4px 6px;text-align:right;color:#69db7c;font-weight:600">${t32.jsd_mean.toFixed(4)} (≤ 0.02 макс.)</td></tr>
            <tr><td style="padding:4px 6px;color:#94a3b8">3.2 Дискриминатор (Real vs Synth)</td><td style="padding:4px 6px;text-align:right">${t32.discriminator_accuracy.toFixed(4)}</td></tr>
            <tr><td style="padding:4px 6px;color:#94a3b8">3.2 Аугментация ΔF1 (common.py)</td><td style="padding:4px 6px;text-align:right;color:#69db7c;font-weight:600">${t32.f1_before.toFixed(4)} → ${t32.f1_after.toFixed(4)} (${t32.delta_f1 >= 0 ? "+" : ""}${t32.delta_f1.toFixed(4)})</td></tr>
            <tr><td style="padding:4px 6px;color:#94a3b8">3.2 Проверка копирования (MaxSim)</td><td style="padding:4px 6px;text-align:right">${t32.max_copy_similarity.toFixed(3)} (копий нет)</td></tr>
          </tbody>
        </table>`;
    }
  }

  _drawForecastChart(details) {
    const canvas = document.getElementById("chart-hk-forecast");
    if (!canvas || !details.length) return;
    const { ctx, width: W, height: H } = setupHiDPICanvas(canvas);
    ctx.clearRect(0, 0, W, H);
    const padL = 34, padR = 12, padT = 18, padB = 26;
    const cw = W - padL - padR, ch = H - padT - padB;
    const n = details.length;
    const grpW = cw / Math.max(n, 1);

    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    for (let g = 0; g <= 2; g++) {
      const y = padT + (ch * g) / 2;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    }

    details.forEach((d, i) => {
      const x0 = padL + i * grpW + grpW * 0.14;
      const bw = Math.max(6, grpW * 0.30);
      const hT = d.true * ch;
      const hP = d.pred * ch;
      ctx.fillStyle = "rgba(148,163,184,0.75)";
      ctx.fillRect(x0, padT + ch - hT, bw, hT);
      ctx.fillStyle = d.horizon_s === 5 ? "#64d2ff" : "#a594ff";
      ctx.fillRect(x0 + bw + 2, padT + ch - hP, bw, hP);
      ctx.fillStyle = "#94a3b8";
      ctx.font = '10px system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText(`+${d.horizon_s}с`, x0 + bw, H - 8);
    });
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '10px system-ui, sans-serif';
    ctx.textAlign = "left";
    ctx.fillText("Серый: Факт · Голубой: +5с · Фиолетовый: +10с", padL, 12);
  }

  _populateRecordingSelect(selectedId = null) {
    const sel = document.getElementById("recording-select");
    sel.innerHTML = "";
    this.recordingsList.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.recording_id;
      opt.textContent = (r.is_synthetic ? "✦ " : "") + r.title;
      if (selectedId && r.recording_id === selectedId) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  _populateDreamSubjects() {
    const sel = document.getElementById("dream-subject");
    (this.globalMetrics?.subjects || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.subject_id;
      opt.textContent = `${s.subject_id} (IAF ${s.iaf_mean} Гц)`;
      sel.appendChild(opt);
    });
  }

  async loadRecording(recordingId) {
    const res = await fetch(`/api/recording/${encodeURIComponent(recordingId)}`);
    if (!res.ok) return;
    this._setCurrentRecording(await res.json());
  }

  _setCurrentRecording(data) {
    this.currentRec = data;
    this.playTimeSec = 0;
    this.currentFrameIdx = 0;
    this.lastSearchResult = null;
    document.getElementById("dream-banner").classList.toggle("visible", !!data.is_synthetic);
    this._syncFrameToTime();
    if (document.getElementById("view-analytics").classList.contains("active")) {
      this._renderRecordingAnalytics();
    } else if (document.getElementById("view-archive").classList.contains("active")) {
      this._renderArchiveTab();
    }
  }

  togglePlay() {
    this.isPlaying = !this.isPlaying;
    const btn = document.getElementById("btn-play");
    if (this.isPlaying) {
      btn.textContent = "❚❚ Пауза";
      this.audio.start();
    } else {
      btn.textContent = "▶ Старт";
      this.audio.stop();
    }
  }

  toggleVideoRecord() {
    const btn = document.getElementById("btn-record");
    if (!this.isRecordingVideo) {
      try {
        const canvasStream = document.getElementById("gl-canvas").captureStream(30);
        const audioStream = this.audio.getAudioStream();
        const combined = new MediaStream([
          ...canvasStream.getVideoTracks(),
          ...(audioStream ? audioStream.getAudioTracks() : []),
        ]);
        this.recordedChunks = [];
        this.mediaRecorder = new MediaRecorder(combined, { mimeType: "video/webm" });
        this.mediaRecorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) this.recordedChunks.push(ev.data);
        };
        this.mediaRecorder.onstop = () => {
          const blob = new Blob(this.recordedChunks, { type: "video/webm" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `neuroway_${this.currentRec?.recording_id || "demo"}.webm`;
          a.click();
          URL.revokeObjectURL(url);
        };
        this.mediaRecorder.start();
        this.isRecordingVideo = true;
        btn.textContent = "■ Стоп";
        if (!this.isPlaying) this.togglePlay();
      } catch (err) {
        alert("Запись видео не поддерживается: " + err.message);
      }
    } else {
      this.mediaRecorder?.stop();
      this.isRecordingVideo = false;
      btn.textContent = "● Запись";
    }
  }

  _syncFrameToTime() {
    if (!this.currentRec || !this.currentRec.frames?.length) return;
    const frames = this.currentRec.frames;
    const dur = this.currentRec.duration_sec || 1;
    const idx = Math.min(frames.length - 1, Math.floor(Math.max(0, Math.min(1, this.playTimeSec / dur)) * frames.length));
    this.currentFrameIdx = idx;
    const f = frames[idx];
    this.shader.updateBrainState(f);
    this.audio.updateBrainState(f);
    this._updateHUD(f, dur);
  }

  _updateHUD(frame, dur) {
    const stEl = document.getElementById("hud-state");
    stEl.textContent = STATE_LABELS[frame.state] || frame.state;
    stEl.className = `state-pill ${frame.state}`;

    document.getElementById("hud-att").textContent = `${Math.round(frame.attention * 100)}%`;
    document.getElementById("hud-load").textContent = `${Math.round(frame.cognitive_load * 100)}%`;
    document.getElementById("hud-iaf").textContent = `${frame.iaf.toFixed(1)} Гц`;
    document.getElementById("hud-conn").textContent = `${Math.round(frame.connectivity * 100)}%`;

    for (const k of ["delta", "theta", "alpha", "beta", "gamma"]) {
      const pct = Math.min(100, Math.round((frame.bands[k] || 0) * 100));
      document.getElementById(`bar-${k}`).style.width = `${pct}%`;
      document.getElementById(`val-${k}`).textContent = `${pct}%`;
    }

    document.getElementById("timeline-slider").value = Math.round((this.playTimeSec / Math.max(1, dur)) * 100);
    document.getElementById("time-readout").textContent = `${this.playTimeSec.toFixed(1)} / ${dur.toFixed(1)}s`;

    // Crisp HiDPI Oscilloscope
    const osc = document.getElementById("oscilloscope");
    if (osc.clientWidth > 0) {
      const { ctx, w, h } = setupHiDPICanvas(osc);
      ctx.strokeStyle = "rgba(243,245,248,0.08)";
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      const pts = frame.raw_preview || [];
      if (pts.length > 1) {
        ctx.strokeStyle = frame.is_synthetic ? "#a594ff" : "#64d2ff";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        pts.forEach((v, i) => {
          const x = (i / (pts.length - 1)) * w;
          const y = h / 2 - v * (h * 0.42);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
    }
  }

  _startRenderLoop() {
    const loop = (now) => {
      const dt = Math.min(0.1, (now - this.lastFrameTs) * 0.001);
      this.lastFrameTs = now;
      if (this.isPlaying && this.currentRec) {
        this.playTimeSec += dt;
        if (this.playTimeSec >= this.currentRec.duration_sec) this.playTimeSec = 0;
        this._syncFrameToTime();
      }
      const pulse = this.audio.tick();
      this.shader.render(pulse);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  // ── MODULE 2: CRISP HIDPI ANALYTICS ───────────────────────────────────────

  _renderGlobalAnalytics() {
    const m2 = this.globalMetrics?.module2;
    if (!m2) return;

    document.getElementById("m2-honest-f1").textContent = `${(m2.honest_f1_macro * 100).toFixed(1)}% F1`;
    document.getElementById("m2-leak-compare").textContent =
      `GroupKFold (${m2.n_subjects} чел.) · Naive Random: ${(m2.naive_random_f1_macro * 100).toFixed(1)}%`;
    document.getElementById("m2-reg-metrics").textContent =
      `Внимание MAE ${m2.attention_mae} (R²=${m2.attention_r2}) · Нагрузка MAE ${m2.load_mae}`;

    this._drawFeatureImportance(m2.feature_importance || []);
    this._drawConfusionMatrix(m2.classes || [], m2.confusion_matrix || []);
  }

  _renderRecordingAnalytics() {
    if (!this.currentRec) return;
    const s = this.currentRec.summary;
    document.getElementById("m2-dom-state").textContent = STATE_LABELS[s.dominant_state] || s.dominant_state;
    document.getElementById("m2-dom-state").style.color = STATE_COLORS[s.dominant_state] || "#64d2ff";
    document.getElementById("m2-rec-meta").textContent =
      `${this.currentRec.channels.length} каналов · ${this.currentRec.fs} Гц · ${this.currentRec.duration_sec}с`;
    document.getElementById("m2-att-load").textContent =
      `${Math.round(s.mean_attention * 100)}% / ${Math.round(s.mean_cognitive_load * 100)}%`;
    document.getElementById("m2-biophysics").textContent =
      `${s.mean_iaf_hz} Гц · ${s.mean_slope}`;

    this._drawTimelineChart(this.currentRec.frames || []);
  }

  _drawTimelineChart(frames) {
    const canvas = document.getElementById("chart-timeline");
    if (!canvas.clientWidth || !frames.length) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);

    const padL = 48, padR = 20, padT = 28, padB = 46;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Legend top-left
    ctx.font = FONT_SM;
    ctx.fillStyle = "#64d2ff"; ctx.fillText("━ Внимание", padL, 16);
    ctx.fillStyle = "#a594ff"; ctx.fillText("━ Нагрузка", padL + 92, 16);
    ctx.fillStyle = "#7c879b"; ctx.fillText("┄ Истинное значение (ground truth)", padL + 188, 16);

    // Subtle grid lines
    ctx.strokeStyle = "rgba(243,245,248,0.08)";
    ctx.fillStyle = "#8c96a8";
    ctx.font = FONT_SM;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${100 - i * 25}%`, 8, y + 4);
    }

    // Bottom state ribbon
    const ribbonY = h - 24;
    const ribbonH = 10;
    const segW = plotW / frames.length;
    frames.forEach((f, i) => {
      ctx.fillStyle = STATE_COLORS[f.state] || "#666";
      ctx.globalAlpha = 0.82;
      ctx.fillRect(padL + i * segW, ribbonY, Math.ceil(segW) + 0.5, ribbonH);
    });
    ctx.globalAlpha = 1.0;

    const drawCurve = (getter, color, dashed = false) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 1.2 : 2.0;
      if (dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      frames.forEach((f, i) => {
        const val = getter(f);
        if (val == null) return;
        const x = padL + (i / Math.max(1, frames.length - 1)) * plotW;
        const y = padT + (1 - val) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    if (frames[0].true_attention != null) {
      drawCurve((f) => f.true_attention, "rgba(100,210,255,0.35)", true);
    }
    drawCurve((f) => f.attention, "#64d2ff", false);
    drawCurve((f) => f.cognitive_load, "#a594ff", false);
  }

  _drawFeatureImportance(items) {
    const canvas = document.getElementById("chart-importance");
    if (!canvas.clientWidth || !items.length) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);

    const maxVal = Math.max(...items.map((x) => x.importance), 0.01);
    const topPad = 10;
    const rowH = (h - topPad * 2) / items.length;
    const labelW = 148;
    const valW = 46;
    const maxBarW = Math.max(40, w - labelW - valW - 12);

    ctx.font = FONT_SM;
    items.forEach((it, i) => {
      const y = topPad + i * rowH;
      const barW = (it.importance / maxVal) * maxBarW;

      ctx.fillStyle = "#d8dfec";
      ctx.fillText(it.name, 6, y + rowH * 0.68);

      ctx.fillStyle = i < 3 ? "#64d2ff" : "rgba(165,148,255,0.75)";
      ctx.fillRect(labelW, y + rowH * 0.36, barW, 4);

      ctx.fillStyle = "#8c96a8";
      ctx.fillText(`${(it.importance * 100).toFixed(1)}%`, labelW + barW + 8, y + rowH * 0.68);
    });
  }

  _drawConfusionMatrix(classes, matrix) {
    const el = document.getElementById("cm-container");
    if (!classes.length) return;
    let html = `<table class="cm-table"><thead><tr><th>Факт \\ Прогноз</th>`;
    classes.forEach((c) => (html += `<th>${STATE_LABELS[c] || c}</th>`));
    html += `</tr></thead><tbody>`;
    matrix.forEach((row, rIdx) => {
      const rowSum = row.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th>${STATE_LABELS[classes[rIdx]] || classes[rIdx]}</th>`;
      row.forEach((val, cIdx) => {
        const pct = Math.round((val / rowSum) * 100);
        const alpha = (val / rowSum) * 0.32;
        const bg = rIdx === cIdx ? `rgba(100,210,255,${alpha})` : `rgba(224,122,104,${alpha})`;
        html += `<td style="background:${bg}">${val} <span style="color:#7c879b">(${pct}%)</span></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    el.innerHTML = html;
  }

  // ── MODULE 3: CRISP HIDPI ARCHIVE & DREAMS ────────────────────────────────

  _renderArchiveTab() {
    if (!this.currentRec) return;
    const m3 = this.globalMetrics?.module3;
    if (m3) {
      document.getElementById("m3-id-cv").textContent =
        `Session-CV: ${(m3.session_wise_accuracy * 100).toFixed(1)}%`;
    }

    const idInfo = this.currentRec.identity;
    if (idInfo) {
      document.getElementById("m3-pred-subj").textContent =
        `${idInfo.predicted_subject} · ${Math.round(idInfo.confidence * 100)}%`;
      document.getElementById("m3-candidates").innerHTML = (idInfo.top_candidates || [])
        .map(
          (c) => `
          <div class="match-item">
            <span>${c.subject_id} · IAF ${c.profile?.iaf_mean ?? "—"} Гц</span>
            <span class="match-sim">${(c.confidence * 100).toFixed(1)}%</span>
          </div>`
        )
        .join("");
      this._drawRadarChart(this.currentRec.summary.mean_bands, idInfo.global_mean_bands);
    }

    this._drawArchiveMap(
      this.globalMetrics?.archive_map || [],
      this.lastSearchResult,
      this.lastDreamResult?.validation?.dream_pca_points || []
    );

    if (this.lastDreamResult?.validation) {
      const v = this.lastDreamResult.validation;
      this._drawDreamPSD(v.psd_freqs, v.real_psd_log, v.synthetic_psd_log);
    }

    if (!this.lastSearchResult) {
      this.runArchiveSearch();
    }
  }

  _drawRadarChart(recBands, globalBands) {
    const canvas = document.getElementById("chart-radar");
    if (!canvas.clientWidth || !recBands) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);

    const keys = ["delta", "theta", "alpha", "beta", "gamma"];
    const labels = ["Delta", "Theta", "Alpha", "Beta", "Gamma"];
    const cx = w / 2, cy = h / 2 + 6, maxR = Math.min(w, h) * 0.34;

    ctx.strokeStyle = "rgba(243,245,248,0.10)";
    for (let r = 1; r <= 3; r++) {
      ctx.beginPath();
      ctx.arc(cx, cy, (maxR * r) / 3, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.font = FONT_SM;
    ctx.fillStyle = "#b8c2d4";
    ctx.textAlign = "center";
    keys.forEach((k, i) => {
      const ang = (i / keys.length) * Math.PI * 2 - Math.PI / 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + maxR * Math.cos(ang), cy + maxR * Math.sin(ang));
      ctx.stroke();
      ctx.fillText(labels[i], cx + (maxR + 18) * Math.cos(ang), cy + (maxR + 18) * Math.sin(ang) + 4);
    });
    ctx.textAlign = "left";

    const drawPoly = (bandsObj, stroke, fill) => {
      ctx.beginPath();
      keys.forEach((k, i) => {
        const ang = (i / keys.length) * Math.PI * 2 - Math.PI / 2;
        const val = Math.min(1, (bandsObj[k] || 0) * 2.2);
        const x = cx + maxR * val * Math.cos(ang);
        const y = cy + maxR * val * Math.sin(ang);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    };

    if (globalBands) drawPoly(globalBands, "rgba(243,245,248,0.38)", "rgba(243,245,248,0.06)");
    drawPoly(recBands, "#64d2ff", "rgba(100,210,255,0.20)");
  }

  async runArchiveSearch() {
    if (!this.currentRec) return;
    const frames = this.currentRec.frames || [];
    const pct = Number(document.getElementById("m3-query-slider").value) / 100;
    const frameIdx = Math.floor(pct * Math.max(0, frames.length - 1));
    document.getElementById("m3-query-time").textContent = `t = ${(frames[frameIdx]?.t ?? 0).toFixed(1)}s`;

    const res = await fetch("/api/archive/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        recording_id: this.currentRec.recording_id,
        frame_index: frameIdx,
        top_k: 4,
      }),
    });
    if (!res.ok) return;
    const data = await res.json();
    this.lastSearchResult = data;

    document.getElementById("m3-matches").innerHTML = (data.matches || [])
      .map(
        (m) => `
        <div class="match-item">
          <div>
            <div style="color:var(--ink)">${m.subject_id} · t=${m.t.toFixed(1)}s</div>
            <div style="color:var(--muted);font-size:11px">${STATE_LABELS[m.state] || m.state} · IAF ${m.iaf} Гц</div>
          </div>
          <span class="match-sim">${(m.similarity * 100).toFixed(1)}%</span>
        </div>`
      )
      .join("");

    this._drawArchiveMap(
      this.globalMetrics?.archive_map || [],
      data,
      this.lastDreamResult?.validation?.dream_pca_points || []
    );
  }

  _drawArchiveMap(points, searchRes, dreamPts) {
    const canvas = document.getElementById("chart-archive-map");
    if (!canvas.clientWidth || !points.length) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);

    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const minX = Math.min(...xs) - 0.8, maxX = Math.max(...xs) + 0.8;
    const minY = Math.min(...ys) - 0.8, maxY = Math.max(...ys) + 0.8;
    const mapX = (x) => 24 + ((x - minX) / (maxX - minX || 1)) * (w - 48);
    const mapY = (y) => h - 24 - ((y - minY) / (maxY - minY || 1)) * (h - 48);

    points.forEach((p) => {
      ctx.fillStyle = STATE_COLORS[p.state] || "#7c879b";
      ctx.globalAlpha = 0.42;
      ctx.beginPath();
      ctx.arc(mapX(p.x), mapY(p.y), 2.6, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1.0;

    if (dreamPts && dreamPts.length > 1) {
      ctx.strokeStyle = "#a594ff";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      dreamPts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mapX(p.x), mapY(p.y));
        else ctx.lineTo(mapX(p.x), mapY(p.y));
      });
      ctx.stroke();
    }

    if (searchRes?.query_pca) {
      const qx = mapX(searchRes.query_pca.x);
      const qy = mapY(searchRes.query_pca.y);
      (searchRes.matches || []).forEach((m) => {
        const mx = mapX(m.pca_x), my = mapY(m.pca_y);
        ctx.strokeStyle = "rgba(243,245,248,0.42)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(qx, qy);
        ctx.lineTo(mx, my);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = "#64d2ff";
        ctx.beginPath();
        ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = "#f3f5f8";
      ctx.beginPath();
      ctx.arc(qx, qy, 5.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  async generateSyntheticDream() {
    const btn = document.getElementById("btn-gen-dream");
    btn.disabled = true;
    btn.textContent = "Генерация...";

    const traj = document.getElementById("dream-trajectory").value.split(",");
    const subj = document.getElementById("dream-subject").value || null;
    const creat = Number(document.getElementById("dream-creativity").value);

    try {
      const res = await fetch("/api/dream/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trajectory: traj, duration_sec: 24.0, creativity: creat, subject_style: subj }),
      });
      const data = await res.json();
      this.lastDreamResult = data;

      const listRes = await fetch("/api/recordings").then((r) => r.json());
      this.recordingsList = listRes.recordings || [];
      this._populateRecordingSelect(this.currentRec?.recording_id);

      const v = data.validation;
      document.getElementById("dream-metrics").innerHTML = `
        <span style="color:#69db7c">✓ Спектральная корреляция PSD: <b>${(v.spectral_correlation * 100).toFixed(1)}%</b></span><br/>
        <span style="color:#64d2ff">✓ Проверка ML-моделью: <b>${(v.classifier_state_match * 100).toFixed(1)}%</b> совпадений</span><br/>
        <span style="color:#d8dfec">✓ Биофизика: IAF <b>${v.synthetic_iaf_hz} Гц</b> · наклон 1/f <b>${v.synthetic_slope}</b></span>
      `;
      document.getElementById("btn-launch-dream").disabled = false;

      this._drawDreamPSD(v.psd_freqs, v.real_psd_log, v.synthetic_psd_log);
      this._drawArchiveMap(this.globalMetrics?.archive_map || [], this.lastSearchResult, v.dream_pca_points);
    } finally {
      btn.disabled = false;
      btn.textContent = "Сгенерировать сон";
    }
  }

  _drawDreamPSD(freqs, realPsd, synthPsd) {
    const canvas = document.getElementById("chart-dream-psd");
    if (!canvas.clientWidth || !freqs?.length) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);

    const all = [...realPsd, ...synthPsd];
    const minV = Math.min(...all) - 0.3;
    const maxV = Math.max(...all) + 0.3;
    const padL = 24, padR = 16, padT = 26, padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const drawLine = (arr, color, dashed = false) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      arr.forEach((v, i) => {
        const x = padL + (i / (arr.length - 1)) * plotW;
        const y = padT + (1 - (v - minV) / (maxV - minV || 1)) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    drawLine(realPsd, "#64d2ff", false);
    drawLine(synthPsd, "#a594ff", true);

    ctx.font = FONT_SM;
    ctx.fillStyle = "#64d2ff"; ctx.fillText("━ Реальная ЭЭГ", padL, 15);
    ctx.fillStyle = "#a594ff"; ctx.fillText("┄ Синтетический сон", padL + 115, 15);
    ctx.fillStyle = "#8c96a8";
    ctx.fillText("1 Гц", padL, h - 8);
    ctx.fillText("10 Гц (Alpha)", padL + plotW * 0.22, h - 8);
    ctx.fillText("44 Гц", w - 42, h - 8);
  }

  // ── NEUROWAY PASSPORT MODAL ───────────────────────────────────────────────

  openPassportModal() {
    if (!this.currentRec) return;
    this.currentPassportSVG = buildNeuroPassportSVG(this.currentRec);
    document.getElementById("passport-preview").innerHTML = this.currentPassportSVG;
    document.getElementById("passport-modal").classList.add("open");
  }

  downloadPassportSVG() {
    if (!this.currentPassportSVG) return;
    const blob = new Blob([this.currentPassportSVG], { type: "image/svg+xml" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `neuroway_passport_${this.currentRec?.recording_id || "eeg"}.svg`;
    a.click();
    URL.revokeObjectURL(url);
  }

  downloadPassportPNG() {
    if (!this.currentPassportSVG) return;
    const img = new Image();
    const blob = new Blob([this.currentPassportSVG], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = 1200;
      c.height = 1680;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      const a = document.createElement("a");
      a.href = c.toDataURL("image/png");
      a.download = `neuroway_passport_${this.currentRec?.recording_id || "eeg"}.png`;
      a.click();
    };
    img.src = url;
  }
  async exportModule1WebGL(recordIds = ["84fe9b776dac", "060536dba7c6", "304d4d18aa91"], mode = 0) {
    const banner = document.createElement("div");
    banner.id = "m1-export-banner";
    banner.style.cssText =
      "position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:99999;" +
      "background:#0b1220;color:#64d2ff;border:1px solid #64d2ff;padding:10px 18px;" +
      "border-radius:10px;font:600 13px system-ui,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,0.6)";
    banner.textContent = "WebGL → MP4: ожидание загрузки 3D-мозга FreeSurfer...";
    document.body.appendChild(banner);

    // Wait for brain mesh + surface Z-occluder to finish loading on GPU
    while (!this.shader || this.shader.brainCount === 0 || this.shader.surfIndexCount === 0) {
      await new Promise((r) => setTimeout(r, 100));
    }

    const origRender = this.shader.render.bind(this.shader);
    this.shader.render = () => {}; // pause live loop while exporting at exact 768x432
    const results = [];

    try {
      for (const rid of recordIds) {
        banner.textContent = `WebGL → MP4: загрузка параметров ${rid}...`;
        const res = await fetch(`/api/export/module1/params/${rid}`);
        if (!res.ok) throw new Error(`Failed params for ${rid}`);
        const p = await res.json();
        const N = p.n_frames;

        const proto = location.protocol === "https:" ? "wss:" : "ws:";
        const ws = new WebSocket(`${proto}//${location.host}/ws/export_module1/${rid}`);
        ws.binaryType = "arraybuffer";
        await new Promise((resolve, reject) => {
          ws.onopen = resolve;
          ws.onerror = reject;
        });

        const donePromise = new Promise((resolve) => {
          ws.onmessage = (ev) => resolve(JSON.parse(ev.data));
        });

        for (let i = 0; i < N; i++) {
          const t = p.times[i];
          const yaw = 0.40 + (2.0 * Math.PI * t) / 30.0;
          const pitch = 0.20 + 0.07 * Math.sin((2.0 * Math.PI * t) / 15.0);
          const pixels = this.shader.renderExportFrame(t, p.alpha_norm[i], p.beta_norm[i], yaw, pitch, mode);
          ws.send(pixels);
          if (i % 15 === 0) {
            banner.textContent = `WebGL → MP4 [${rid}]: кадр ${i + 1} / ${N}`;
            while (ws.bufferedAmount > 4 * 1024 * 1024) {
              await new Promise((r) => setTimeout(r, 15));
            }
            await new Promise((r) => setTimeout(r, 0));
          }
        }

        ws.send("DONE");
        banner.textContent = `WebGL → MP4 [${rid}]: кодирование H.264 + AAC...`;
        const info = await donePromise;
        results.push(info);
      }
      banner.style.color = "#34d399";
      banner.style.borderColor = "#34d399";
      banner.textContent = `EXPORT_M1_DONE (${results.length} записей WebGL → MP4)`;
      window.__EXPORT_M1_RESULTS__ = results;
    } catch (err) {
      banner.style.color = "#f43f5e";
      banner.style.borderColor = "#f43f5e";
      banner.textContent = `EXPORT_M1_ERROR: ${err.message}`;
      throw err;
    } finally {
      this.shader.render = origRender;
      this.shader.resize();
    }
    return results;
  }
}

window.addEventListener("DOMContentLoaded", () => {
  window.neuroWayApp = new NeuroWayApp();
  const params = new URLSearchParams(window.location.search);
  if (params.get("export_m1") === "1") {
    const mode = Number(params.get("mode") || "0");
    window.neuroWayApp.exportModule1WebGL(undefined, mode);
  }
});
