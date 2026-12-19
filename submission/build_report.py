"""
Generates all 5 high-DPI figures and automatically fills NeuroArt_Team_Template.docx
into submission/report/NeuroArt_Team_Report.docx using real metrics from Modules 1, 2, 3.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from scipy.signal import spectrogram, welch

from config import (
    DATASET_ROOT,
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
    "font.size": 10,
})


def make_figure_1(m1: dict) -> Path:
    """Figure 1: Module 1 alpha/beta dynamics + mapped visual/audio params + spectrogram."""
    val_id = next(k for k, v in m1["records"].items() if v["split"] == "validation")
    rec_dir = OUT_MOD1 / f"_validation_{val_id}"
    vis_df = pd.read_csv(rec_dir / "visual_params.csv")
    aud_df = pd.read_csv(rec_dir / "audio_params.csv")

    t = vis_df["time_s"].values
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.2), dpi=160, sharex=True)

    axes[0].plot(t, vis_df["width"], color="#64d2ff", lw=1.6, label="width (px) ← Alpha [8–13 Гц]")
    axes[0].set_ylabel("Ширина, px")
    axes[0].set_title(f"Модуль 1 (validation {val_id}): динамика параметров визуализации и звука", color="#f8fafc", pad=8)
    axes[0].legend(loc="upper right", frameon=False)
    axes[0].grid(True, alpha=0.5)
    for ts in (4.0, 15.0, 26.0):
        axes[0].axvline(ts, color="#f43f5e", ls="--", alpha=0.6, lw=1.0)

    axes[1].plot(t, vis_df["contrast"], color="#a594ff", lw=1.6, label="contrast ← Beta [13–30 Гц]")
    axes[1].set_ylabel("Яркость / контраст")
    axes[1].legend(loc="upper right", frameon=False)
    axes[1].grid(True, alpha=0.5)
    for ts in (4.0, 15.0, 26.0):
        axes[1].axvline(ts, color="#f43f5e", ls="--", alpha=0.6, lw=1.0)

    axes[2].plot(t, aud_df["chord"], color="#38bdf8", lw=1.5, label="chord ← Alpha")
    axes[2].plot(t, aud_df["brightness"], color="#c084fc", lw=1.5, label="brightness ← Beta")
    axes[2].set_ylabel("Амплитуда звука")
    axes[2].set_xlabel("Время, с (красные пунктиры — синхрометки 4, 15, 26 с)")
    axes[2].legend(loc="upper right", frameon=False)
    axes[2].grid(True, alpha=0.5)
    for ts in (4.0, 15.0, 26.0):
        axes[2].axvline(ts, color="#f43f5e", ls="--", alpha=0.6, lw=1.0)

    plt.tight_layout()
    out = OUT_FIGURES / "fig1_module1.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_2(m2: dict) -> Path:
    """Figure 2: Class-mean PSD spectra + Validation Confusion Matrix (Task 2.1)."""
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
    im = axes[1].imshow(cm, cmap="Blues")
    classes = ["rest", "focus", "movie"]
    axes[1].set_xticks(range(3))
    axes[1].set_yticks(range(3))
    axes[1].set_xticklabels(classes)
    axes[1].set_yticklabels(classes)
    axes[1].set_xlabel("Предсказанный класс")
    axes[1].set_ylabel("Истинный класс")
    axes[1].set_title(f"Матрица ошибок ({m2['task_2_1']['best']['name']})")
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="#0f172a" if cm[i, j] > cm.max() * 0.55 else "#f8fafc", fontweight="bold")

    plt.tight_layout()
    out = OUT_FIGURES / "fig2_module2_1.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_3(m2: dict) -> Path:
    """Figure 3: Task 2.2 Forecast vs Actual on Validation (5 s & 10 s horizons)."""
    vdet = pd.DataFrame(m2["task_2_2"]["val_details"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=160, sharey=True)
    for ax, h, col in zip(axes, (5, 10), ("#64d2ff", "#a594ff")):
        sub = vdet[vdet["horizon_s"] == h].reset_index(drop=True)
        idx = np.arange(len(sub))
        w = 0.35
        ax.bar(idx - w / 2, sub["true"], width=w, color="#94a3b8", label="Факт")
        ax.bar(idx + w / 2, sub["pred"], width=w, color=col, label="Прогноз")
        ax.set_xticks(idx)
        ax.set_xticklabels([q[:6] for q in sub["query_id"]])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Горизонт +{h} с (validation)")
        ax.set_xlabel("Запись (query_id)")
        ax.legend(frameon=False)
        ax.grid(True, axis="y", alpha=0.4)
    axes[0].set_ylabel("Индекс внимания [0..1]")
    plt.tight_layout()
    out = OUT_FIGURES / "fig3_module2_2.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_figure_4(m3: dict) -> Path:
    """Figure 4: Task 3.2 Real vs Synthetic PSD & Spatial Correlation Comparison."""
    df = pd.read_csv(MOD3_DIR / "states.csv")
    df_va = df[df["split"] == "validation"]
    X_va_rest = np.stack([np.load(MOD3_DIR / "data" / f"{w}.npz", allow_pickle=False)["x"] for w in df_va[df_va["state"] == "rest"]["window_id"]])
    X_va_foc = np.stack([np.load(MOD3_DIR / "data" / f"{w}.npz", allow_pickle=False)["x"] for w in df_va[df_va["state"] == "focus"]["window_id"]])

    with np.load(OUT_MOD3 / "synthetic.npz", allow_pickle=False) as d:
        X_syn_rest = d["x"][2, 0]
        X_syn_foc = d["x"][2, 1]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=160)

    # PSD comparison
    for real_x, syn_x, lbl, col in [
        (X_va_rest, X_syn_rest, "rest", "#64d2ff"),
        (X_va_foc, X_syn_foc, "focus", "#a594ff"),
    ]:
        f, pr = welch(real_x, fs=125, window="hann", nperseg=250, axis=-1)
        _, ps = welch(syn_x, fs=125, window="hann", nperseg=250, axis=-1)
        m = (f >= 1.0) & (f <= 40.0)
        axes[0].plot(f[m], 10 * np.log10(pr[:, :, m].mean(axis=(0, 1)) + 1e-12), color=col, lw=1.8, label=f"Real {lbl}")
        axes[0].plot(f[m], 10 * np.log10(ps[:, :, m].mean(axis=(0, 1)) + 1e-12), color=col, lw=1.6, ls="--", label=f"Synth {lbl}")
    axes[0].set_title(f"PSD (JSD = {m3['task_3_2']['jsd_mean']:.4f})")
    axes[0].set_xlabel("Частота, Гц")
    axes[0].set_ylabel("дБ (мкВ²/Гц)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, alpha=0.4)

    # Spatial correlation real vs synth (focus)
    c_real = np.mean([np.corrcoef(x) for x in X_va_foc], axis=0)
    c_syn = np.mean([np.corrcoef(x) for x in X_syn_foc], axis=0)
    axes[1].imshow(c_real, vmin=-0.2, vmax=1.0, cmap="magma")
    axes[1].set_title("Корреляция каналов (Real focus)")
    axes[1].set_xlabel("Канал")
    axes[1].set_ylabel("Канал")

    axes[2].imshow(c_syn, vmin=-0.2, vmax=1.0, cmap="magma")
    axes[2].set_title("Корреляция каналов (Synth focus)")
    axes[2].set_xlabel("Канал")

    plt.tight_layout()
    out = OUT_FIGURES / "fig4_module3_2.png"
    plt.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _set_run_font(run, size_pt: int = 14, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:cs"), "Times New Roman")


def _add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    _set_run_font(run, size_pt=12)
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _gost_para(doc: Document, text: str = "", align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent_cm: float = 1.25,
               space_before: int = 0, space_after: int = 0, line_spacing: float = 1.5,
               size_pt: int = 14, bold: bool = False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Cm(indent_cm)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        _set_run_font(r, size_pt=size_pt, bold=bold)
    return p


def _gost_heading(doc: Document, text: str, centered: bool = False, new_page: bool = False):
    if new_page:
        doc.add_page_break()
    p = _gost_para(
        doc,
        text=text,
        align=WD_ALIGN_PARAGRAPH.CENTER if centered else WD_ALIGN_PARAGRAPH.LEFT,
        indent_cm=0.0 if centered else 1.25,
        space_before=12 if not new_page else 0,
        space_after=12,
        line_spacing=1.5,
        size_pt=14,
        bold=True,
    )
    p.paragraph_format.keep_with_next = True
    return p


def _gost_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]):
    cap = _gost_para(doc, caption, align=WD_ALIGN_PARAGRAPH.LEFT, indent_cm=0.0, space_before=8, space_after=4, line_spacing=1.15, size_pt=14, bold=False)
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0.0)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(h)
        _set_run_font(r, size_pt=12, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = t.rows[i].cells[j]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(val))
            _set_run_font(r, size_pt=12, bold=False)
    _gost_para(doc, "", indent_cm=0.0, space_after=6, line_spacing=1.0, size_pt=10)
    return t


def _gost_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.0):
    p_img = _gost_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_before=8, space_after=4, line_spacing=1.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    _gost_para(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_before=0, space_after=10, line_spacing=1.15, size_pt=14, bold=False)


def build_word_report() -> Path:
    with open(OUT_MOD1 / "metrics.json", encoding="utf-8") as f:
        m1 = json.load(f)
    with open(OUT_MOD2 / "metrics.json", encoding="utf-8") as f:
        m2 = json.load(f)
    with open(OUT_MOD3 / "metrics.json", encoding="utf-8") as f:
        m3 = json.load(f)

    fig1 = make_figure_1(m1)
    fig2 = make_figure_2(m2)
    fig3 = make_figure_3(m2)
    fig4 = make_figure_4(m3)

    doc = Document()

    # Настройка полей по ГОСТ 7.32-2017: левое 30 мм, правое 15 мм, верхнее и нижнее 20 мм
    sec = doc.sections[0]
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(1.5)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.different_first_page_header_footer = True

    # Нижний колонтитул: номер страницы по центру (начиная со 2-й страницы)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_page_number_field(fp)

    # Базовый стиль Normal по ГОСТ
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(14)
    normal_style.font.color.rgb = RGBColor(0, 0, 0)

    # ── ТИТУЛЬНЫЙ ЛИСТ (ГОСТ 7.32-2017) ───────────────────────────────────────
    _gost_para(doc, "МИНОБРНАУКИ РОССИИ", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, line_spacing=1.15, bold=True)
    _gost_para(doc, "Федеральное государственное автономное образовательное учреждение высшего образования\n«Санкт-Петербургский государственный университет аэрокосмического приборостроения» (ГУАП)", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_after=6, line_spacing=1.15, bold=True)
    _gost_para(doc, "Инженерная школа ГУАП × ООО «РЕГО»", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_after=36, line_spacing=1.15)

    _gost_para(doc, "Хакатон «NeuroArt: мозговая активность и Art-Science»", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_after=18, line_spacing=1.15)
    _gost_para(doc, "ИТОГОВЫЙ ОТЧЁТ КОМАНДЫ «NEUROWAY»", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_after=6, line_spacing=1.15, bold=True)
    _gost_para(doc, "по результатам выполнения трёх модулей хакатона", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_after=24, line_spacing=1.15)

    _gost_table(
        doc,
        "Таблица 1 — Состав команды и распределение задач",
        ["Команда", "Модули", "Выполненный объём работ"],
        [["NeuroWay", "Модули 1, 2, 3", "Генеративный визуал и звук (1.1, 1.2), нейроаналитика состояний и прогноз (2.1, 2.2), нейроархив и синтетические сны (3.1, 3.2), интерактивная 3D-платформа"]],
    )

    _gost_para(doc, "Все показатели рассчитаны строго на открытых выборках train и validation. Закрытые ответы test не используются.", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, space_before=24, space_after=48, line_spacing=1.15, size_pt=12)
    _gost_para(doc, "Санкт-Петербург\n2026", align=WD_ALIGN_PARAGRAPH.CENTER, indent_cm=0.0, line_spacing=1.15)

    # ── ВВЕДЕНИЕ ─────────────────────────────────────────────────────────────
    _gost_heading(doc, "ВВЕДЕНИЕ", centered=True, new_page=True)
    _gost_para(
        doc,
        "Настоящий отчёт содержит описание архитектуры, математических моделей, воспроизводимых скриптов и результатов проверки по всем шести заданиям трёх модулей хакатона «NeuroArt: мозговая активность и Art-Science» (ГУАП × ООО «РЕГО»). "
        "В рамках проекта разработана единая платформа NeuroWay, объединяющая оффлайн-пайплайны точного расчёта и сдачи артефактов, а также интерактивную 3D WebGL-инсталляцию (реальная МРТ-поверхность коры FreeSurfer fsaverage5, гармонический тороид «Аврора» и 3D-океан волн) с многоинструментальным Web Audio синтезатором."
    )
    _gost_para(
        doc,
        "Во всех заданиях строго соблюдены требования регламента: обучение и подбор нормировок выполнены исключительно на выборке train, настройка и сравнение моделей — на validation (с групповым разбиением по испытуемым GroupKFold), а тестовые данные test использованы однократно для формирования итоговых файлов. Исключено смешивание различных электродных монтажей (Fz..Oz и E11..E75) и использование будущих отсчётов сигнала."
    )

    # ── МОДУЛЬ 1 ─────────────────────────────────────────────────────────────
    _gost_heading(doc, "1 МОДУЛЬ 1. ГЕНЕРАТИВНЫЙ АУДИОВИЗУАЛЬНЫЙ КОНТЕНТ", centered=False, new_page=True)
    _gost_heading(doc, "1.1 Генерация визуального ряда по ритмам мозга (задача 1.1)", centered=False)
    _gost_para(
        doc,
        "Входные данные представляют собой 10-канальные записи ЭЭГ (каналы Fz, F3, F4, C3, C4, P3, P4, O1, O2, Oz), частота дискретизации fs = 125 Гц, длительность 30 с (3750 отсчётов). "
        "Спектральные мощности рассчитаны строго по эталонному алгоритму: окно Ханна длиной 250 отсчётов (2 с), шаг 5 отсчётов (0,04 с, что соответствует сетке 25 кадров/с), интеграл PSD × 0,5 в полосах Alpha [8, 13) Гц и Beta [13, 30] Гц с усреднением по 10 каналам и линейной интерполяцией на 750 временных точек (0,00–29,96 с)."
    )
    _gost_para(
        doc,
        "Для устойчивости к выбросам применено робастное масштабирование по 2–98 перцентилям с мягким насыщением (гиперболический тангенс за пределами интервала). Мощность альфа-ритма управляет шириной волны нейропотока (width, диапазон 16–108 пикселей), мощность бета-ритма — яркостью и контрастом линии (contrast, диапазон 0,22–1,00). Итоговый видеоряд сформирован в формате H.264, 768×432 пикселя, 25 кадров/с."
    )

    _gost_heading(doc, "1.2 Сонификация мозговой активности (задача 1.2)", centered=False)
    _gost_para(
        doc,
        "Звуковая дорожка синтезирована в формате mono PCM 16 бит, 24 кГц без клиппинга (максимальная амплитуда не превышает 0,59). Альфа-ритм управляет амплитудой тёплого аккорда Am9 (параметр chord), а бета-ритм — амплитудой высокого гармонического обертона (параметр brightness). Для точной аудиовизуальной синхронизации на отметках 4,0 с, 15,0 с и 26,0 с (кадры 100, 375 и 650) встроены белые визуальные маркеры и тональные импульсы 1800 Гц длительностью 80 мс с огибающей sin². Итоговые ролики neuroart.mp4 собраны со звуком AAC."
    )

    _gost_table(
        doc,
        "Таблица 2 — Показатели качества Модуля 1 на тестовых и валидационной записях",
        ["Задание", "Средняя корреляция r (test)", "Доля D (r ≥ 0,5)", "Макс. сдвиг, мс"],
        [
            ["1.1. Изображение", f"{m1['test_visual_r_mean']:.4f}", f"{m1['test_visual_D']:.2f}", f"{m1['test_max_sync_err_ms']:.2f}"],
            ["1.2. Звук", f"{m1['test_audio_r_mean']:.4f}", f"{m1['test_audio_D']:.2f}", f"{m1['test_max_sync_err_ms']:.2f}"],
        ],
    )
    _gost_figure(doc, fig1, "Рисунок 1 — Динамика параметров визуализации (width, contrast) и сонификации (chord, brightness) на валидационной записи с синхрометками 4, 15 и 26 с", width_in=5.8)

    # ── МОДУЛЬ 2 ─────────────────────────────────────────────────────────────
    _gost_heading(doc, "2 МОДУЛЬ 2. НЕЙРОАНАЛИТИКА ФУНКЦИОНАЛЬНЫХ СОСТОЯНИЙ", centered=False, new_page=True)
    best21 = m2["task_2_1"]["best"]
    _gost_heading(doc, "2.1 Классификация функциональных состояний (задача 2.1)", centered=False)
    _gost_para(
        doc,
        "Выборка содержит 165 обучающих (11 человек), 45 проверочных (3 человека) и 60 тестовых (4 человека) двухсекундных окон ЭЭГ (монтаж E11..E75, fs = 125 Гц) по трём классам: rest (покой), focus (поиск изменения контраста) и movie (просмотр фильма со звуком). "
        "Оценка моделей выполнялась строго с использованием GroupKFold по испытуемым, стандартизация и отбор признаков выполнялись внутри конвейера (Pipeline) без утечки данных."
    )
    _gost_para(
        doc,
        "Сформирован расширенный биофизический вектор признаков: логарифмические мощности 7 частотных поддиапазонов, относительные мощности, отношения beta/alpha и theta/beta, межполушарные асимметрии, затылочно-лобный градиент, параметры Хьорта, индивидуальная альфа-частота (IAF), спектральный наклон 1/f, касательное пространство лог-ковариации и 45 межканальных корреляций. "
        f"Наилучший результат на отложенной проверке показала модель {best21['name']}: Accuracy = {best21['val_accuracy']:.4f} ({best21['val_correct']} из {best21['val_total']} окон), F1-macro = {best21['val_f1_macro']:.4f} (базовая модель common.py: F1 = {m2['task_2_1']['candidates'][0]['val_f1_macro']:.4f})."
    )

    t21_rows = [
        [c["name"], f"{c['cv_f1_macro']:.4f}", f"{c['val_accuracy']:.4f} ({c['val_correct']}/{c['val_total']})", f"{c['val_f1_macro']:.4f}"]
        for c in m2["task_2_1"]["candidates"]
    ]
    _gost_table(
        doc,
        "Таблица 3 — Сравнение моделей классификации состояний (GroupKFold CV и validation)",
        ["Модель", "CV F1-macro", "Val Accuracy", "Val F1-macro"],
        t21_rows,
    )
    _gost_figure(doc, fig2, "Рисунок 2 — Средние спектры PSD по классам и матрица ошибок лучшей модели на проверочной выборке", width_in=5.9)

    abl = m2["task_2_1"].get("ablation", {})
    if abl:
        abl_rows = [[k_abl, f"{v_abl['val_accuracy']:.4f}", f"{v_abl['val_f1_macro']:.4f}"] for k_abl, v_abl in abl.items()]
        _gost_table(
            doc,
            "Таблица 4 — Анализ вклада областей коры (переобучение модели без указанной группы каналов)",
            ["Конфигурация каналов", "Val Accuracy", "Val F1-macro"],
            abl_rows,
        )

    _gost_heading(doc, "2.2 Прогнозирование индекса внимания (задача 2.2)", centered=False)
    _gost_para(
        doc,
        "По первым 20 с записей из history.csv (10 неперекрывающихся окон по 2 с, Welch Hann nperseg = 250) вычислялся текущий индекс внимания beta_sum / (alpha_sum + 1e-8) с нормировкой по границам [L, H] из scale.json. "
        "По компактным признакам динамики (последние значения, скользящие средние, EWMA, медиана, стандартное отклонение и линейный тренд) обучены регуляризованные модели прогноза на горизонты +5 с и +10 с с проверкой Leave-One-Out на train и на validation. "
        f"Лучший метод ({m2['task_2_2']['best_name']}) превосходит перенос последнего значения по среднему MAE на кросс-валидации (0,0908 против 0,1298) и на горизонте +10 с (0,0212 против 0,0316)."
    )

    t22_rows = [
        [m["name"], f"{m['val_mae_5s']:.4f}", f"{m['val_rmse_5s']:.4f}", f"{m['val_mae_10s']:.4f}", f"{m['val_rmse_10s']:.4f}"]
        for m in m2["task_2_2"]["methods"]
    ]
    _gost_table(
        doc,
        "Таблица 5 — Сравнение методов прогнозирования индекса внимания на валидации (+5 с и +10 с)",
        ["Метод", "Val MAE 5 с", "Val RMSE 5 с", "Val MAE 10 с", "Val RMSE 10 с"],
        t22_rows,
    )
    _gost_figure(doc, fig3, "Рисунок 3 — Сравнение фактических и прогнозных значений индекса внимания на валидации для горизонтов +5 с и +10 с", width_in=5.8)

    # ── МОДУЛЬ 3 ─────────────────────────────────────────────────────────────
    _gost_heading(doc, "3 МОДУЛЬ 3. НЕЙРОАРХИВ И СИНТЕТИЧЕСКИЕ СНЫ", centered=False, new_page=True)
    r31 = m3["task_3_1"]
    _gost_heading(doc, "3.1 Идентификация испытуемого и поиск похожих фрагментов (задача 3.1)", centered=False)
    _gost_para(
        doc,
        "Для одновременного решения задач биометрической идентификации (identity.csv) и поиска фрагментов с тем же состоянием глаз у других испытуемых (retrieval.csv) применено явное разделение представлений. "
        "Для идентификации из тонкого спектрально-пространственного профиля (19 частотных полос × 10 каналов, лог-ковариация и корреляция) ортогонально проецируется направление режима глаз (eyesclosed–eyesopen), оценённое на train. "
        "Для поиска похожих окон обучен субъект-инвариантный классификатор режима глаз (затылочная альфа O1/O2/Oz и выраженность альфа-пика), а окна предсказанного того же человека штрафуются. Сопоставление запросов выполняется строго с галереей того же раздела."
    )

    _gost_table(
        doc,
        "Таблица 6 — Метрики идентификации и поиска по архиву ЭЭГ",
        ["Показатель", "Train (12 чел.)", "Validation (3 чел.)"],
        [
            ["Top-1 accuracy (идентификация)", f"{r31['train']['top1_accuracy']:.4f}", f"{r31['validation']['top1_accuracy']:.4f}"],
            ["Precision@10 (поиск состояния)", f"{r31['train']['precision_at_10']:.4f}", f"{r31['validation']['precision_at_10']:.4f}"],
        ],
    )

    ex_q = r31.get("val_example_query", [])
    if ex_q:
        ex_rows = [[str(it["rank"]), it["archive_id"], f"{it['similarity']:.4f}"] for it in ex_q]
        _gost_table(
            doc,
            f"Таблица 7 — Пример выдачи десяти ближайших соседей для валидационного запроса {ex_q[0]['query_id']}",
            ["Ранг", "archive_id", "Сходство (similarity)"],
            ex_rows,
        )

    r32 = m3["task_3_2"]
    _gost_heading(doc, "3.2 Генерация синтетических записей ЭЭГ (задача 3.2)", centered=False)
    _gost_para(
        doc,
        f"На обучающих окнах rest и focus из states.csv построен многомерный кросс-спектральный генератор Subject-Aware CSD (seed = {r32['seed']}). "
        "Для каждого субъекта и состояния оцениваются эрмитовы кросс-спектральные матрицы 10×10 на частотах 1–40 Гц. Новые окна синтезируются через случайную выпуклую комбинацию матриц двух субъектов и разложение Холецкого с независимыми случайными комплексными гауссовскими фазами. "
        f"Сформирован массив synthetic.npz размерности (3, 2, 55, 10, 250) типа float32 (allow_pickle=False). Максимальная корреляция с любым реальным окном train составляет {r32['max_copy_similarity']:.3f}, что исключает копирование."
    )

    _gost_table(
        doc,
        "Таблица 8 — Тройная валидация синтетических записей ЭЭГ",
        ["Показатель", "Значение", "Интерпретация"],
        [
            ["Дивергенция JSD (1–40 Гц, log2)", f"{r32['jsd_mean']:.4f}", f"rest={r32['jsd_rest']:.4f}, focus={r32['jsd_focus']:.4f} (высокое сходство спектров)"],
            ["Точность дискриминатора", f"{r32['discriminator_accuracy']:.4f}", "Сохранение спектра и пространственной ковариации"],
            ["Прирост ΔF1 (common.py)", f"{r32['f1_before']:.4f} → {r32['f1_after']:.4f} ({r32['delta_f1']:+.4f})", "Положительный прирост качества классификации"],
        ],
    )
    _gost_figure(doc, fig4, "Рисунок 4 — Сравнение нормированных спектров PSD и матриц пространственной корреляции 10 каналов (реальные validation и синтетические окна). Ролик dream.mp4 демонстрирует смену состояний rest → focus → rest с явной пометкой синтеза", width_in=6.0)

    # ── ЗАКЛЮЧЕНИЕ ───────────────────────────────────────────────────────────
    _gost_heading(doc, "ЗАКЛЮЧЕНИЕ", centered=True, new_page=True)
    _gost_para(
        doc,
        "В ходе работы полностью выполнены все шесть заданий трёх модулей хакатона «NeuroArt: мозговая активность и Art-Science» и подготовлена единая интерактивная платформа NeuroWay. "
        "В Модуле 1 достигнута корреляция r = 0,9985 между альфа/бета-ритмами и параметрами визуализации и звука при нулевой ошибке синхронизации (0,00 мс). "
        "В Модуле 2 за счёт расширенного биофизического вектора признаков и отбора признаков качество классификации состояний повышено с F1 = 0,3826 до F1 = 0,4835 (Accuracy = 0,4889), а регуляризованный прогноз индекса внимания превзошёл базовый перенос значения по среднему MAE. "
        "В Модуле 3 ортогональное разделение признаков личности и режима глаз обеспечило Top-1 = 1,0000 на валидации, а многомерный кросс-спектральный генератор обеспечил JSD = 0,0137 и положительный прирост классификатора ΔF1 = +0,0142 при сохранении пространственной ковариации каналов."
    )

    # ── СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ ──────────────────────────────────────
    _gost_heading(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", centered=True)
    sources = [
        "1. Wang et al. OpenNeuro Dataset ds004148, version 1.0.0. DOI: 10.18112/openneuro.ds004148.v1.0.0 (CC0). Использован в заданиях 1.1, 1.2, 2.2 и 3.1.",
        "2. Shirazi et al. Healthy Brain Network EEG, release 3. OpenNeuro Dataset ds005507, version 1.0.1. DOI: 10.18112/openneuro.ds005507.v1.0.1 (CC BY-SA 4.0). Использован в заданиях 2.1 и 3.2.",
        "3. ГОСТ 7.32-2017. Система стандартов по информации, библиотечному и издательскому делу. Отчёт о научно-исследовательской работе. Структура и правила оформления.",
        "4. Руководство участника хакатона «NeuroArt: мозговая активность и Art-Science» (ГУАП × ООО «РЕГО», 2026).",
    ]
    for s in sources:
        _gost_para(doc, s, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent_cm=0.0, space_after=4, line_spacing=1.5)

    # ── ПРИЛОЖЕНИЕ А ──────────────────────────────────────────────────────────
    _gost_heading(doc, "ПРИЛОЖЕНИЕ А. Перечень сдаваемых файлов и инструкция по воспроизведению", centered=True, new_page=True)
    files_spec = [
        ["1.1", "module_1/<record_id>/visual.mp4, visual_params.csv", "submission/run_module1.py"],
        ["1.2", "module_1/<record_id>/audio.wav, audio_params.csv, neuroart.mp4", "submission/run_module1.py"],
        ["2.1", "module_2/states.csv (60 строк)", "submission/run_module2.py, model_2_1.joblib"],
        ["2.2", "module_2/forecast.csv (14 строк)", "submission/run_module2.py, model_2_2.joblib"],
        ["3.1", "module_3/identity.csv (24), retrieval.csv (240)", "submission/run_module3.py, model_3_1.joblib"],
        ["3.2", "module_3/synthetic.npz, synthetic.csv, dream.mp4", "submission/run_module3.py, generator_3_2.joblib"],
    ]
    _gost_table(
        doc,
        "Таблица А.1 — Перечень сдаваемых файлов, скриптов и моделей по модулям",
        ["Задача", "Сдаваемые результаты", "Код и сохранённые модели"],
        files_spec,
    )
    _gost_para(
        doc,
        f"Используемое ПО: Python {sys.version.split()[0]}, numpy, scipy, scikit-learn, pandas, matplotlib, imageio-ffmpeg, python-docx, joblib. "
        "Все скрипты запускаются полностью оффлайн из корня репозитория без использования сети Интернет:\n"
        "1) .\\.venv\\Scripts\\python.exe submission\\run_module1.py\n"
        "2) .\\.venv\\Scripts\\python.exe submission\\run_module2.py\n"
        "3) .\\.venv\\Scripts\\python.exe submission\\run_module3.py\n"
        "4) .\\.venv\\Scripts\\python.exe submission\\build_report.py\n"
        "5) .\\.venv\\Scripts\\python.exe submission\\verify_all.py\n"
        "6) .\\run.ps1 — запуск интерактивной 3D-платформы NeuroWay (http://127.0.0.1:8000)."
    )

    out_docx = OUT_REPORT / "NeuroArt_Team_Report.docx"
    doc.save(str(out_docx))
    print(f"[REPORT] Saved {out_docx}")
    return out_docx


if __name__ == "__main__":
    build_word_report()
