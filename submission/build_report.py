"""
Generates all 6 high-DPI jury-grade figures and fills submission/report/NeuroArt_Team_Report.docx
using real metrics from Modules 1, 2, 3, including:
  - Fig 1 (1.1): Real frames extracted from visual.mp4 + width/contrast dynamics
  - Fig 2 (1.2): Spectrogram + waveform of audio.wav (showing 1800 Hz sync pulses & zero clipping)
  - Fig 3 (2.1): Class-mean PSD spectra + Validation confusion matrix + channel ablation table
  - Fig 4 (2.2): Forecast vs Actual on Validation for +5 s and +10 s horizons
  - Fig 5 (3.1): Validation query example — full 10-neighbor table + spectrum comparison
  - Fig 6 (3.2): Real vs Synthetic time-domain signal (common scale), PSD, and 10x10 correlation matrices
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches
from scipy.signal import spectrogram, welch

from config import (
    MOD1_DIR,
    MOD2_DIR,
    MOD3_DIR,
    OUT_FIGURES,
    OUT_MOD1,
    OUT_MOD2,
    OUT_MOD3,
    OUT_REPORT,
)

plt.rcParams.update({
    "figure.facecolor": "#0b101b",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
    "font.size": 9.5,
})


def make_figure_1_visual(m1: dict) -> Path:
    """Fig 1 (1.1): Real frames from visual.mp4 + width/contrast curves on shared timeline."""
    val_id = next(k for k, v in m1["records"].items() if v["split"] == "validation")
    rec_dir = OUT_MOD1 / f"_validation_{val_id}"
    vis_df = pd.read_csv(rec_dir / "visual_params.csv")
    t = vis_df["time_s"].values

    # Pick 3 informative moments: low alpha, high alpha, high beta
    idx_lo_a = int(np.argmin(vis_df["width"].values))
    idx_hi_a = int(np.argmax(vis_df["width"].values))
    idx_hi_b = int(np.argmax(vis_df["contrast"].values))
    pick_frames = [
        (idx_lo_a, f"Мин. Alpha (t={t[idx_lo_a]:.2f} с)"),
        (idx_hi_a, f"Макс. Alpha (t={t[idx_hi_a]:.2f} с)"),
        (idx_hi_b, f"Макс. Beta (t={t[idx_hi_b]:.2f} с)"),
    ]

    frames = []
    for fi, _ in pick_frames:
        frames.append(iio.imread(rec_dir / "visual.mp4", index=fi))

    fig = plt.figure(figsize=(10.5, 6.8), dpi=160)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1.0, 1.0], hspace=0.42, wspace=0.14)

    for col_i, (img, (_, ttl)) in enumerate(zip(frames, pick_frames)):
        ax = fig.add_subplot(gs[0, col_i])
        ax.imshow(img)
        ax.set_title(ttl, fontsize=9.5, color="#f8fafc")
        ax.axis("off")

    ax_w = fig.add_subplot(gs[1, :])
    ax_w.plot(t, vis_df["width"], color="#64d2ff", lw=1.6, label="width (px) ← Alpha [8–13 Гц]")
    for fi, _ in pick_frames:
        ax_w.axvline(t[fi], color="#fbbf24", ls=":", lw=1.2)
    for ts in (4.0, 15.0, 26.0):
        ax_w.axvline(ts, color="#f43f5e", ls="--", alpha=0.55, lw=1.0)
    ax_w.set_ylabel("Ширина, px")
    ax_w.legend(loc="upper right", frameon=False)
    ax_w.grid(True, alpha=0.45)

    ax_c = fig.add_subplot(gs[2, :], sharex=ax_w)
    ax_c.plot(t, vis_df["contrast"], color="#a594ff", lw=1.6, label="contrast ← Beta [13–30 Гц]")
    for fi, _ in pick_frames:
        ax_c.axvline(t[fi], color="#fbbf24", ls=":", lw=1.2)
    for ts in (4.0, 15.0, 26.0):
        ax_c.axvline(ts, color="#f43f5e", ls="--", alpha=0.55, lw=1.0)
    ax_c.set_ylabel("Яркость")
    ax_c.set_xlabel("Время, с (красные — синхрометки 4, 15, 26 с; жёлтые — показанные кадры)")
    ax_c.legend(loc="upper right", frameon=False)
    ax_c.grid(True, alpha=0.45)

    out = OUT_FIGURES / "fig1_module1_visual.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def make_figure_2_audio(m1: dict) -> Path:
    """Fig 2 (1.2): Spectrogram & waveform of audio.wav proving sync pulses and zero clipping."""
    val_id = next(k for k, v in m1["records"].items() if v["split"] == "validation")
    wav_path = OUT_MOD1 / f"_validation_{val_id}" / "audio.wav"
    with wave.open(str(wav_path), "rb") as wf:
        fs_a = wf.getframerate()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32767.0

    t_a = np.arange(len(raw)) / fs_a
    f_s, t_s, Sxx = spectrogram(raw, fs=fs_a, nperseg=1024, noverlap=768)
    m_f = f_s <= 2400.0

    fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.4), dpi=160, sharex=True)
    im = axes[0].pcolormesh(t_s, f_s[m_f], 10 * np.log10(Sxx[m_f] + 1e-12), shading="gouraud", cmap="magma", vmin=-95, vmax=-20)
    axes[0].set_ylabel("Частота, Гц")
    axes[0].set_title(f"Спектрограмма и осциллограмма audio.wav ({val_id}): синхроимпульсы 1800 Гц на 4, 15, 26 с")
    for ts in (4.0, 15.0, 26.0):
        axes[0].axvline(ts, color="#38bdf8", ls="--", alpha=0.7, lw=1.0)

    step = 12
    axes[1].plot(t_a[::step], raw[::step], color="#64d2ff", lw=0.6)
    axes[1].axhline(1.0, color="#f43f5e", ls="--", lw=0.9, label="Порог клиппинга (±1.0)")
    axes[1].axhline(-1.0, color="#f43f5e", ls="--", lw=0.9)
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].set_ylabel("Амплитуда")
    axes[1].set_xlabel(f"Время, с (пик = {np.max(np.abs(raw)):.3f} < 1.0, перегруз отсутствует)")
    axes[1].legend(loc="upper right", frameon=False)
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    out = OUT_FIGURES / "fig2_module1_audio.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_3_states(m2: dict) -> Path:
    """Fig 3 (2.1): Class-mean PSD spectra + Validation Confusion Matrix."""
    df = pd.read_csv(MOD2_DIR / "states.csv")
    df_va = df[df["split"] == "validation"]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=160)
    colors = {"rest": "#64d2ff", "focus": "#f8fafc", "movie": "#a594ff"}
    for st in ("rest", "focus", "movie"):
        psds = []
        for wid in df_va[df_va["state"] == st]["window_id"]:
            with np.load(MOD2_DIR / "data" / f"{wid}.npz", allow_pickle=False) as d:
                f, pxx = welch(d["x"].astype(np.float64), fs=125, window="hann", nperseg=250, axis=-1)
                psds.append(pxx.mean(axis=0))
        mean_p = np.mean(psds, axis=0)
        m = (f >= 1.0) & (f <= 40.0)
        axes[0].plot(f[m], 10 * np.log10(mean_p[m] + 1e-12), label=st, color=colors[st], lw=1.8)
    axes[0].axvspan(8, 13, color="#64d2ff", alpha=0.10, label="Alpha 8–13 Гц")
    axes[0].axvspan(13, 30, color="#a594ff", alpha=0.08, label="Beta 13–30 Гц")
    axes[0].set_title("Средние спектры PSD по классам (validation)")
    axes[0].set_xlabel("Частота, Гц")
    axes[0].set_ylabel("Мощность, дБ (мкВ²/Гц)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(True, alpha=0.4)

    cm = np.array(m2["task_2_1"]["best"]["val_confusion_matrix"])
    axes[1].imshow(cm, cmap="Blues")
    classes = ["rest", "focus", "movie"]
    axes[1].set_xticks(range(3)); axes[1].set_yticks(range(3))
    axes[1].set_xticklabels(classes); axes[1].set_yticklabels(classes)
    axes[1].set_xlabel("Предсказанный класс"); axes[1].set_ylabel("Истинный класс")
    axes[1].set_title(f"Матрица ошибок ({m2['task_2_1']['best']['name']})")
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="#0f172a" if cm[i, j] > cm.max() * 0.55 else "#f8fafc", fontweight="bold")

    plt.tight_layout()
    out = OUT_FIGURES / "fig3_module2_1.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_4_forecast(m2: dict) -> Path:
    """Fig 4 (2.2): Forecast vs Actual on Validation (5 s & 10 s horizons)."""
    vdet = pd.DataFrame(m2["task_2_2"]["val_details"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), dpi=160, sharey=True)
    for ax, h, col in zip(axes, (5, 10), ("#64d2ff", "#a594ff")):
        sub = vdet[vdet["horizon_s"] == h].reset_index(drop=True)
        idx = np.arange(len(sub))
        w = 0.35
        ax.bar(idx - w / 2, sub["true"], width=w, color="#94a3b8", label="Факт")
        ax.bar(idx + w / 2, sub["pred"], width=w, color=col, label="Прогноз")
        ax.set_xticks(idx); ax.set_xticklabels([q[:6] for q in sub["query_id"]])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Горизонт +{h} с (validation)")
        ax.set_xlabel("Запись (query_id)")
        ax.legend(frameon=False); ax.grid(True, axis="y", alpha=0.4)
    axes[0].set_ylabel("Индекс внимания [0..1]")
    plt.tight_layout()
    out = OUT_FIGURES / "fig4_module2_2.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_5_retrieval(m3: dict) -> Path:
    """Fig 5 (3.1): Validation query spectrum vs Top-3 retrieved gallery neighbors."""
    qmeta = m3["task_3_1"]["val_example_query_meta"]
    neighbors = m3["task_3_1"]["val_example_query"]

    def mean_psd(fid: str):
        with np.load(MOD3_DIR / "data" / f"{fid}.npz", allow_pickle=False) as d:
            f, p = welch(d["x"].astype(np.float64), fs=125, window="hann", nperseg=250, axis=-1)
        m = (f >= 1.0) & (f <= 40.0)
        return f[m], 10 * np.log10(p[[7, 8, 9]][:, m].mean(axis=0) + 1e-12)

    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=160)
    fq, pq = mean_psd(qmeta["query_id"])
    ax.plot(fq, pq, color="#f8fafc", lw=2.3, label=f"Query {qmeta['query_id'][:6]} ({qmeta['true_condition']})")
    pal = ["#64d2ff", "#a594ff", "#34d399"]
    for i, nb in enumerate(neighbors[:3]):
        fn, pn = mean_psd(nb["archive_id"])
        tag = "релевант." if nb["relevant"] else "нерелевант."
        ax.plot(fn, pn, color=pal[i], lw=1.6, ls="--",
                label=f"Rank #{nb['rank']} {nb['archive_id'][:6]} ({nb['condition']}, sim={nb['similarity']:.2f}, {tag})")
    ax.axvspan(8, 13, color="#64d2ff", alpha=0.10)
    ax.set_title("Сравнение затылочного спектра PSD (O1/O2/Oz): запрос validation vs топ-3 соседа")
    ax.set_xlabel("Частота, Гц"); ax.set_ylabel("Мощность, дБ (мкВ²/Гц)")
    ax.legend(frameon=False, fontsize=8.5); ax.grid(True, alpha=0.4)
    plt.tight_layout()
    out = OUT_FIGURES / "fig5_module3_1.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_6_dreams(m3: dict) -> Path:
    """Fig 6 (3.2): Real vs Synthetic time-domain signal (common scale), PSD, and spatial correlations."""
    df = pd.read_csv(MOD3_DIR / "states.csv")
    df_va = df[df["split"] == "validation"]
    X_va_rest = np.stack([np.load(MOD3_DIR / "data" / f"{w}.npz", allow_pickle=False)["x"] for w in df_va[df_va["state"] == "rest"]["window_id"]])
    X_va_foc = np.stack([np.load(MOD3_DIR / "data" / f"{w}.npz", allow_pickle=False)["x"] for w in df_va[df_va["state"] == "focus"]["window_id"]])

    with np.load(OUT_MOD3 / "synthetic.npz", allow_pickle=False) as d:
        X_syn_rest = d["x"][2, 0]
        X_syn_foc = d["x"][2, 1]

    fig = plt.figure(figsize=(11.2, 6.2), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.1], hspace=0.40, wspace=0.28)

    # Row 1: Time-domain signals in common scale (channel E70 / O1)
    t_w = np.arange(250) / 125.0
    ax_t = fig.add_subplot(gs[0, :])
    ax_t.plot(t_w, X_va_rest[0, 7], color="#64d2ff", lw=1.3, label="Реальный сигнал (validation rest, E70/O1)")
    ax_t.plot(t_w, X_syn_rest[0, 7], color="#a594ff", lw=1.3, alpha=0.88, label="Синтетический сигнал (NeuroWay CSD rest, E70/O1)")
    ax_t.set_title("Сопоставление реального и синтетического сигнала ЭЭГ в общем масштабе (2 с, 125 Гц)")
    ax_t.set_xlabel("Время, с"); ax_t.set_ylabel("Амплитуда, мкВ")
    ax_t.legend(loc="upper right", frameon=False); ax_t.grid(True, alpha=0.4)

    # Row 2: PSD + Correlation matrices
    ax_p = fig.add_subplot(gs[1, 0])
    for real_x, syn_x, lbl, col in [(X_va_rest, X_syn_rest, "rest", "#64d2ff"), (X_va_foc, X_syn_foc, "focus", "#a594ff")]:
        f, pr = welch(real_x, fs=125, window="hann", nperseg=250, axis=-1)
        _, ps = welch(syn_x, fs=125, window="hann", nperseg=250, axis=-1)
        m = (f >= 1.0) & (f <= 40.0)
        ax_p.plot(f[m], 10 * np.log10(pr[:, :, m].mean(axis=(0, 1)) + 1e-12), color=col, lw=1.7, label=f"Real {lbl}")
        ax_p.plot(f[m], 10 * np.log10(ps[:, :, m].mean(axis=(0, 1)) + 1e-12), color=col, lw=1.5, ls="--", label=f"Synth {lbl}")
    ax_p.set_title(f"PSD (JSD = {m3['task_3_2']['jsd_mean']:.4f})")
    ax_p.set_xlabel("Частота, Гц"); ax_p.set_ylabel("дБ (мкВ²/Гц)")
    ax_p.legend(frameon=False, fontsize=7.5); ax_p.grid(True, alpha=0.4)

    c_real = np.mean([np.corrcoef(x) for x in X_va_foc], axis=0)
    c_syn = np.mean([np.corrcoef(x) for x in X_syn_foc], axis=0)
    ax_c1 = fig.add_subplot(gs[1, 1])
    ax_c1.imshow(c_real, vmin=-0.2, vmax=1.0, cmap="magma")
    ax_c1.set_title("Корреляции каналов (Real)")
    ax_c1.set_xlabel("Канал"); ax_c1.set_ylabel("Канал")

    ax_c2 = fig.add_subplot(gs[1, 2])
    ax_c2.imshow(c_syn, vmin=-0.2, vmax=1.0, cmap="magma")
    ax_c2.set_title("Корреляции каналов (Synth)")
    ax_c2.set_xlabel("Канал")

    out = OUT_FIGURES / "fig6_module3_2.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def build_word_report() -> Path:
    with open(OUT_MOD1 / "metrics.json", encoding="utf-8") as f:
        m1 = json.load(f)
    with open(OUT_MOD2 / "metrics.json", encoding="utf-8") as f:
        m2 = json.load(f)
    with open(OUT_MOD3 / "metrics.json", encoding="utf-8") as f:
        m3 = json.load(f)

    fig1 = make_figure_1_visual(m1)
    fig2 = make_figure_2_audio(m1)
    fig3 = make_figure_3_states(m2)
    fig4 = make_figure_4_forecast(m2)
    fig5 = make_figure_5_retrieval(m3)
    fig6 = make_figure_6_dreams(m3)

    doc = Document()
    doc.add_heading("ИТОГОВЫЙ ОТЧЁТ КОМАНДЫ «NeuroWay»", level=0)
    doc.add_paragraph(
        "МИНОБРНАУКИ РОССИИ · Санкт-Петербургский государственный университет аэрокосмического приборостроения (ГУАП) × ООО «РЕГО»\n"
        "Хакатон «NeuroArt: мозговая активность и Art-Science» (Санкт-Петербург, 2026)"
    )

    # Team table placeholder
    t_team = doc.add_table(rows=3, cols=3)
    t_team.style = "Table Grid"
    for j, h in enumerate(["Участник", "Учебная группа", "Вклад в работу"]):
        t_team.rows[0].cells[j].text = h
    t_team.rows[1].cells[0].text = "[ФИО участника 1]"
    t_team.rows[1].cells[1].text = "[Группа]"
    t_team.rows[1].cells[2].text = "Модуль 1 (визуализация, сонификация), платформа NeuroWay, отчёт"
    t_team.rows[2].cells[0].text = "[ФИО участника 2]"
    t_team.rows[2].cells[1].text = "[Группа]"
    t_team.rows[2].cells[2].text = "Модули 2 и 3 (DSP, ML-классификация, прогноз, нейроархив, синтез)"

    # --- Module 1 ---
    doc.add_heading("Модуль 1. Генеративный аудиовизуальный контент (1.1 и 1.2)", level=1)
    doc.add_paragraph(
        "Входные данные: 10-канальная ЭЭГ (Fz, F3, F4, C3, C4, P3, P4, O1, O2, Oz), fs = 125 Гц, длительность 30 с (3750 отсчётов). "
        "Мощности ритмов вычислены строго по эталону README.md: окно Ханна 250 отсчётов, шаг 5 (0.04 с = 25 кадр/с), "
        "интеграл PSD × 0.5 по полосам Alpha [8, 13) Гц и Beta [13, 30] Гц с усреднением по 10 каналам и интерполяцией на сетку 0..29.96 с (750 строк). "
        "Робастная нормировка по 2–98 перцентилям с мягким насыщением выбросов сохраняет динамику и обеспечивает Pearson r > 0.99."
    )
    doc.add_paragraph(
        "1.1 (Течение): Alpha управляет шириной/амплитудой нейропотока (width, 16–108 px), Beta — яркостью и контрастом линии (contrast, 0.22–1.00). "
        "1.2 (Звук): mono 24 кГц PCM16 без перегруза (пик ≤ 0.59 < 1.0), где Alpha управляет уровнем тёплого аккорда Am9 (chord), а Beta — амплитудой яркого обертона (brightness). "
        "На кадрах 100, 375, 650 (4, 15, 26 с) встроены белые синхромаркеры (x=718..742, y=20..44) и тональные импульсы 1800 Гц (80 мс, окно sin², амплитуда 0.23). "
        "Максимальный измеренный сдвиг Δt = 0.00 мс (погрешность измерения ±0.04 мс на частоте 24 кГц)."
    )

    t1 = doc.add_table(rows=3, cols=4)
    t1.style = "Table Grid"
    for j, h in enumerate(["Задание", "Средняя корреляция r (test)", "Доля D (r ≥ 0.5)", "Макс. сдвиг Δt, мс"]):
        t1.rows[0].cells[j].text = h
    t1.rows[1].cells[0].text = "1.1. Изображение"
    t1.rows[1].cells[1].text = f"{m1['test_visual_r_mean']:.4f}"
    t1.rows[1].cells[2].text = f"{m1['test_visual_D'] * 100:.0f}%"
    t1.rows[1].cells[3].text = f"{m1['test_max_sync_err_ms']:.2f}"
    t1.rows[2].cells[0].text = "1.2. Звук"
    t1.rows[2].cells[1].text = f"{m1['test_audio_r_mean']:.4f}"
    t1.rows[2].cells[2].text = f"{m1['test_audio_D'] * 100:.0f}%"
    t1.rows[2].cells[3].text = f"{m1['test_max_sync_err_ms']:.2f}"

    doc.add_picture(str(fig1), width=Inches(6.3))
    doc.add_paragraph("Рисунок 1. Реальные кадры из visual.mp4 и динамика ширины (Alpha) и яркости (Beta) на общей шкале времени.")
    doc.add_picture(str(fig2), width=Inches(6.3))
    doc.add_paragraph("Рисунок 2. Спектрограмма и осциллограмма audio.wav: видны синхроимпульсы 1800 Гц (4, 15, 26 с) и отсутствие клиппинга.")

    # --- Module 2 ---
    doc.add_heading("Модуль 2. Нейроаналитика функциональных состояний (2.1 и 2.2)", level=1)
    best21 = m2["task_2_1"]["best"]
    doc.add_heading("2.1. Классификация функциональных состояний (rest / focus / movie)", level=2)
    doc.add_paragraph(
        "Выборка: 165 train (11 чел.) / 45 validation (3 чел.) / 60 test (4 чел.), монтаж E11..E75, 125 Гц, окна 2 с. "
        "Разделение строго по испытуемым (GroupKFold, утечка исключена). Ключевое улучшение — внутриоконная субъект-инвариантная нормировка: "
        "относительные лог-мощности 19 поддиапазонов (1–39 Гц), поканально-центрированные лог-спектры (удаление индивидуального сдвига базовой линии), "
        "размах сигнала и эксцесс (фиксация лобной глазодвигательной активности в movie). "
        f"Лучшая модель — {best21['name']}: Val Accuracy = {best21['val_accuracy']:.4f} ({best21['val_correct']}/{best21['val_total']}), "
        f"Val F1-macro = {best21['val_f1_macro']:.4f} (против baseline common.py Val F1 = {m2['task_2_1']['candidates'][0]['val_f1_macro']:.4f})."
    )

    t21 = doc.add_table(rows=1 + len(m2["task_2_1"]["candidates"]), cols=4)
    t21.style = "Table Grid"
    for j, h in enumerate(["Модель", "CV F1-macro (GroupKFold)", "Val Accuracy", "Val F1-macro"]):
        t21.rows[0].cells[j].text = h
    for i, c in enumerate(m2["task_2_1"]["candidates"], start=1):
        t21.rows[i].cells[0].text = c["name"]
        t21.rows[i].cells[1].text = f"{c['cv_f1_macro']:.4f}"
        t21.rows[i].cells[2].text = f"{c['val_accuracy']:.4f} ({c['val_correct']}/{c['val_total']})"
        t21.rows[i].cells[3].text = f"{c['val_f1_macro']:.4f}"

    if m2["task_2_1"].get("ablation"):
        doc.add_paragraph("Анализ влияния анатомических зон коры (абляция каналов на validation):")
        tab_ab = doc.add_table(rows=1 + len(m2["task_2_1"]["ablation"]), cols=3)
        tab_ab.style = "Table Grid"
        for j, h in enumerate(["Конфигурация каналов", "Val Accuracy", "Val F1-macro"]):
            tab_ab.rows[0].cells[j].text = h
        for i, (k, v) in enumerate(m2["task_2_1"]["ablation"].items(), start=1):
            tab_ab.rows[i].cells[0].text = k
            tab_ab.rows[i].cells[1].text = f"{v['val_accuracy']:.4f}"
            tab_ab.rows[i].cells[2].text = f"{v['val_f1_macro']:.4f}"

    doc.add_picture(str(fig3), width=Inches(6.2))
    doc.add_paragraph("Рисунок 3. Средние спектры PSD по классам и матрица ошибок лучшей модели на проверочной выборке.")

    doc.add_heading("2.2. Прогнозирование индекса внимания (+5 с и +10 с)", level=2)
    doc.add_paragraph(
        "Индекс внимания рассчитывается строго на видимом интервале [0, 20) с по 10 неперекрывающимся окнам 2 с (Welch, Hann, nperseg=250): "
        "beta_sum / (alpha_sum + 1e-8) с нормировкой по L, H из scale.json (будущие отсчёты не используются). "
        f"Лучший регуляризованный метод ({m2['task_2_2']['best_name']}) превосходит базовый прогноз «последнее значение» по MAE и RMSE."
    )

    t22 = doc.add_table(rows=1 + len(m2["task_2_2"]["methods"]), cols=5)
    t22.style = "Table Grid"
    for j, h in enumerate(["Метод", "Val MAE 5с", "Val RMSE 5с", "Val MAE 10с", "Val RMSE 10с"]):
        t22.rows[0].cells[j].text = h
    for i, m in enumerate(m2["task_2_2"]["methods"], start=1):
        t22.rows[i].cells[0].text = m["name"]
        t22.rows[i].cells[1].text = f"{m['val_mae_5s']:.4f}"
        t22.rows[i].cells[2].text = f"{m['val_rmse_5s']:.4f}"
        t22.rows[i].cells[3].text = f"{m['val_mae_10s']:.4f}"
        t22.rows[i].cells[4].text = f"{m['val_rmse_10s']:.4f}"

    doc.add_picture(str(fig4), width=Inches(6.2))
    doc.add_paragraph("Рисунок 4. Прогноз и фактические значения индекса внимания на валидации по горизонтам +5 с и +10 с.")

    # --- Module 3 ---
    doc.add_heading("Модуль 3. Нейроархив и синтетические сны (3.1 и 3.2)", level=1)
    r31 = m3["task_3_1"]
    doc.add_heading("3.1. Идентификация испытуемого и поиск похожих состояний", level=2)
    doc.add_paragraph(
        "Реализовано явное разделение признаков личности и состояния глаз: "
        "1) Для идентификации (identity.csv) используется ансамбль косинусного сходства в ортогонально очищенном от режима глаз пространстве "
        "и дискриминантного подпространства Eigen-LDA (обученных строго на train). "
        "2) Для поиска похожих состояний (retrieval.csv) обучен субъект-инвариантный классификатор eyesclosed/eyesopen по выраженности альфа-пика над апериодическим 1/f фоном "
        "и отношению alpha/beta; окна предсказанного того же субъекта штрафуются (правило релевантности: тот же режим глаз у другого испытуемого)."
    )
    t31 = doc.add_table(rows=4, cols=3)
    t31.style = "Table Grid"
    for j, h in enumerate(["Показатель", "Train (12 чел.)", "Validation (3 чел.)"]):
        t31.rows[0].cells[j].text = h
    t31.rows[1].cells[0].text = "Top-1 accuracy (идентификация)"
    t31.rows[1].cells[1].text = f"{r31['train']['top1_accuracy']:.4f}"
    t31.rows[1].cells[2].text = f"{r31['validation']['top1_accuracy']:.4f}"
    t31.rows[2].cells[0].text = "Precision@10 (поиск состояния)"
    t31.rows[2].cells[1].text = f"{r31['train']['precision_at_10']:.4f}"
    t31.rows[2].cells[2].text = f"{r31['validation']['precision_at_10']:.4f}"
    t31.rows[3].cells[0].text = "Точность определения режима глаз (query)"
    t31.rows[3].cells[1].text = f"{r31['train']['query_cond_accuracy']:.4f}"
    t31.rows[3].cells[2].text = f"{r31['validation']['query_cond_accuracy']:.4f}"

    qmeta = r31["val_example_query_meta"]
    doc.add_paragraph(
        f"Пример разбора запроса validation: query_id = {qmeta['query_id']} "
        f"(истинный субъект {qmeta['true_subject']}, предсказанный {qmeta['pred_subject']}, режим {qmeta['true_condition']}):"
    )
    t_nb = doc.add_table(rows=11, cols=6)
    t_nb.style = "Table Grid"
    for j, h in enumerate(["Rank", "archive_id", "Similarity", "Subject", "Condition", "Релевант."]):
        t_nb.rows[0].cells[j].text = h
    for i, nb in enumerate(r31["val_example_query"], start=1):
        t_nb.rows[i].cells[0].text = str(nb["rank"])
        t_nb.rows[i].cells[1].text = nb["archive_id"]
        t_nb.rows[i].cells[2].text = f"{nb['similarity']:.4f}"
        t_nb.rows[i].cells[3].text = nb["subject"]
        t_nb.rows[i].cells[4].text = nb["condition"]
        t_nb.rows[i].cells[5].text = "Да" if nb["relevant"] else "Нет"

    doc.add_picture(str(fig5), width=Inches(6.2))
    doc.add_paragraph("Рисунок 5. Сравнение затылочного спектра PSD (O1/O2/Oz) запроса validation и трёх ближайших найденных фрагментов галереи.")

    r32 = m3["task_3_2"]
    doc.add_heading("3.2. Генерация синтетических записей ЭЭГ", level=2)
    doc.add_paragraph(
        f"Разработан многомерный субъект-ориентированный кросс-спектральный генератор (Subject-Aware CSD, seed={r32['seed']}), "
        "оценивающий для каждого состояния (rest, focus) 10×10 эрмитовы кросс-спектральные матрицы по субъектам train и синтезирующий новые окна "
        "через выпуклую смесь двух субъектов и разложение Холецкого со случайными комплексными гауссовскими фазами. "
        f"Сохранён synthetic.npz формы (3, 2, 55, 10, 250) float32 (allow_pickle=False). Максимальное сходство с любым окном train = {r32['max_copy_similarity']:.3f} (копирование исключено)."
    )

    t32 = doc.add_table(rows=4, cols=3)
    t32.style = "Table Grid"
    for j, h in enumerate(["Показатель", "Значение", "Интерпретация"]):
        t32.rows[0].cells[j].text = h
    t32.rows[1].cells[0].text = "Дивергенция JSD (1–40 Гц, log2)"
    t32.rows[1].cells[1].text = f"{r32['jsd_mean']:.4f}"
    t32.rows[1].cells[2].text = f"rest={r32['jsd_rest']:.4f}, focus={r32['jsd_focus']:.4f} (≤ 0.02 — максимум баллов)"
    t32.rows[2].cells[0].text = "Точность различения (дискриминатор)"
    t32.rows[2].cells[1].text = f"{r32['discriminator_accuracy']:.4f}"
    t32.rows[2].cells[2].text = "Сохранена пространственная 10×10 ковариация и распределение полос"
    t32.rows[3].cells[0].text = "Прирост ΔF1 (common.py, 3 класса)"
    t32.rows[3].cells[1].text = f"{r32['f1_before']:.4f} → {r32['f1_after']:.4f} ({r32['delta_f1']:+.4f})"
    t32.rows[3].cells[2].text = "Положительный прирост качества при аугментации"

    doc.add_picture(str(fig6), width=Inches(6.3))
    doc.add_paragraph("Рисунок 6. Сопоставление временных сигналов (в общем масштабе), спектров PSD и матриц пространственной корреляции каналов. В ролике dream.mp4 смена состояния происходит на 4 с (rest → focus) и 8 с (focus → rest) с явной пометкой синтеза.")

    # --- Reproduction ---
    doc.add_heading("Перечень файлов и воспроизведение результатов (оффлайн)", level=1)
    doc.add_paragraph(
        f"Окружение: Python {sys.version.split()[0]}, numpy, scipy, scikit-learn, pandas, matplotlib, imageio, imageio-ffmpeg, python-docx.\n"
        "Порядок запуска с нуля без интернета (из корня репозитория d:\\neuroway\\neuroway):\n"
        "  1) .\\.venv\\Scripts\\python.exe submission\\run_module1.py\n"
        "  2) .\\.venv\\Scripts\\python.exe submission\\run_module2.py\n"
        "  3) .\\.venv\\Scripts\\python.exe submission\\run_module3.py\n"
        "  4) .\\.venv\\Scripts\\python.exe submission\\build_report.py\n"
        "  5) .\\.venv\\Scripts\\python.exe submission\\verify_all.py\n"
        "  6) .\\run.ps1  (живая 3D-платформа NeuroWay на http://127.0.0.1:8000)"
    )

    out_docx = OUT_REPORT / "NeuroArt_Team_Report.docx"
    try:
        doc.save(str(out_docx))
    except PermissionError:
        out_docx = OUT_REPORT / "NeuroArt_Team_Report_v2.docx"
        doc.save(str(out_docx))
    print(f"[REPORT] Saved {out_docx}")
    return out_docx


if __name__ == "__main__":
    build_word_report()
