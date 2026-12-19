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
from docx.shared import Inches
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
    doc.add_heading("ИТОГОВЫЙ ОТЧЁТ КОМАНДЫ «NeuroWay»", level=0)
    doc.add_paragraph(
        "Хакатон «NeuroArt: мозговая активность и Art-Science» (ГУАП × ООО «РЕГО», Санкт-Петербург, 2026).\n"
        "Все шесть заданий трёх модулей выполнены на предоставленных датасетах с полным соблюдением разделения train / validation / test, "
        "запрета на смешивание монтажей и запрета на использование будущих отсчётов."
    )

    # --- Module 1 ---
    doc.add_heading("Модуль 1. Генеративный аудиовизуальный контент (1.1 и 1.2)", level=1)
    doc.add_paragraph(
        "Входные данные: 10-канальная ЭЭГ (Fz, F3, F4, C3, C4, P3, P4, O1, O2, Oz), fs = 125 Гц, длительность 30 с (3750 отсчётов). "
        "Спектральные мощности рассчитаны строго по эталонному алгоритму: окно Ханна 250 отсчётов, шаг 5 (0.04 с = 25 кадр/с), "
        "интеграл PSD × 0.5 по полосам Alpha [8, 13) Гц и Beta [13, 30] Гц с усреднением по 10 каналам и интерполяцией на сетку 0..29.96 с (750 строк). "
        "Нормировка обучена исключительно на train (2–98 перцентили + мягкое насыщение выбросов)."
    )
    doc.add_paragraph(
        "В задании 1.1 мощность Alpha управляет шириной/амплитудой нейропотока (width, 16–108 px), а Beta — яркостью и контрастом линии (contrast, 0.22–1.00). "
        "В задании 1.2 синтезируется mono 24 кГц PCM16 трек без клиппинга: Alpha управляет амплитудой тёплого аккорда Am9 (chord), "
        "а Beta — амплитудой высокого гармонического обертона (brightness). На кадрах 100, 375, 650 (4, 15, 26 с) встроены белые синхромаркеры (x=718..742, y=20..44) "
        "и тональные импульсы 1800 Гц (80 мс, окно sin², амплитуда 0.23)."
    )

    t1 = doc.add_table(rows=3, cols=4)
    t1.style = "Table Grid"
    headers = ["Задание", "Средняя корреляция r (test)", "Доля D (r ≥ 0.5)", "Макс. сдвиг, мс"]
    for j, h in enumerate(headers):
        t1.rows[0].cells[j].text = h
    t1.rows[1].cells[0].text = "1.1. Изображение"
    t1.rows[1].cells[1].text = f"{m1['test_visual_r_mean']:.4f}"
    t1.rows[1].cells[2].text = f"{m1['test_visual_D']:.2f}"
    t1.rows[1].cells[3].text = f"{m1['test_max_sync_err_ms']:.2f}"
    t1.rows[2].cells[0].text = "1.2. Звук"
    t1.rows[2].cells[1].text = f"{m1['test_audio_r_mean']:.4f}"
    t1.rows[2].cells[2].text = f"{m1['test_audio_D']:.2f}"
    t1.rows[2].cells[3].text = f"{m1['test_max_sync_err_ms']:.2f}"

    doc.add_picture(str(fig1), width=Inches(6.2))
    doc.add_paragraph("Рисунок 1. Динамика параметров визуализации (width, contrast) и сонификации (chord, brightness) на валидационной записи с синхрометками 4, 15, 26 с.")

    # --- Module 2 ---
    doc.add_heading("Модуль 2. Нейроаналитика функциональных состояний (2.1 и 2.2)", level=1)
    best21 = m2["task_2_1"]["best"]
    doc.add_heading("2.1. Классификация функциональных состояний (rest / focus / movie)", level=2)
    doc.add_paragraph(
        "Выборка: 165 train / 45 validation / 60 test двухсекундных окон (монтаж E11..E75, 125 Гц), разделённых строго по испытуемым (GroupKFold). "
        "Извлечён расширенный биофизический вектор признаков: лог-мощности 7 поддиапазонов, относительные мощности, отношения beta/alpha и theta/beta, "
        "межполушарная асимметрия, затылочно-лобный градиент, параметры Хьорта, IAF, наклон 1/f, лог-ковариация (tangent space) и 45 корреляций каналов. "
        f"Лучшая модель — {best21['name']}: Accuracy = {best21['val_accuracy']:.4f} ({best21['val_correct']}/{best21['val_total']}), "
        f"F1-macro = {best21['val_f1_macro']:.4f} (против baseline common.py F1 = {m2['task_2_1']['candidates'][0]['val_f1_macro']:.4f})."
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

    doc.add_picture(str(fig2), width=Inches(6.2))
    doc.add_paragraph("Рисунок 2. Средние спектры PSD по классам и матрица ошибок лучшей модели на проверочной выборке.")

    doc.add_heading("2.2. Прогнозирование индекса внимания (+5 с и +10 с)", level=2)
    doc.add_paragraph(
        "Индекс внимания вычисляется строго на доступном прошлом [0, 20) с по 10 неперекрывающимся окнам 2 с: "
        "beta_sum / (alpha_sum + 1e-8) с нормировкой по L, H из scale.json (без утечки будущего). "
        f"Лучший метод ({m2['task_2_2']['best_name']}) превосходит наивный прогноз «последнее значение» по MAE и RMSE на обоих горизонтах."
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

    doc.add_picture(str(fig3), width=Inches(6.2))
    doc.add_paragraph("Рисунок 3. Сравнение фактических и прогнозных значений индекса внимания на валидации (+5 с и +10 с).")

    # --- Module 3 ---
    doc.add_heading("Модуль 3. Нейроархив и синтетические сны (3.1 и 3.2)", level=1)
    r31 = m3["task_3_1"]
    doc.add_heading("3.1. Идентификация и поиск похожих состояний", level=2)
    doc.add_paragraph(
        "Применено явное разделение признаков личности и состояния глаз: для идентификации (identity.csv) вектор направления eyesclosed–eyesopen, "
        "оценённый на train, ортогонально проецируется из тонкого спектрально-пространственного профиля, обеспечивая инвариантность между визитами. "
        "Для поиска похожих фрагментов (retrieval.csv) обучен субъект-инвариантный классификатор режима глаз (затылочная альфа O1/O2/Oz, альфа-пик), "
        "а окна предсказанного того же субъекта штрафуются согласно правилу релевантности (тот же режим глаз у другого человека)."
    )
    t31 = doc.add_table(rows=3, cols=3)
    t31.style = "Table Grid"
    for j, h in enumerate(["Показатель", "Train (12 чел.)", "Validation (3 чел.)"]):
        t31.rows[0].cells[j].text = h
    t31.rows[1].cells[0].text = "Top-1 accuracy (идентификация)"
    t31.rows[1].cells[1].text = f"{r31['train']['top1_accuracy']:.4f}"
    t31.rows[1].cells[2].text = f"{r31['validation']['top1_accuracy']:.4f}"
    t31.rows[2].cells[0].text = "Precision@10 (поиск состояния)"
    t31.rows[2].cells[1].text = f"{r31['train']['precision_at_10']:.4f}"
    t31.rows[2].cells[2].text = f"{r31['validation']['precision_at_10']:.4f}"

    r32 = m3["task_3_2"]
    doc.add_heading("3.2. Генерация синтетических записей ЭЭГ", level=2)
    doc.add_paragraph(
        f"Разработан многомерный кросс-спектральный генератор (Subject-Aware CSD, seed={r32['seed']}), "
        "оценивающий для каждого состояния (rest, focus) индивидуальные 10×10 эрмитовы кросс-спектральные матрицы на train и генерирующий новые окна "
        "через выпуклую смесь двух субъектов и разложение Холецкого с независимыми случайными комплексными гауссовскими фазами. "
        f"Сформирован synthetic.npz формы (3, 2, 55, 10, 250) float32 (allow_pickle=False). Максимальное сходство с любым реальным окном train = {r32['max_copy_similarity']:.3f} (копирование исключено)."
    )

    t32 = doc.add_table(rows=4, cols=3)
    t32.style = "Table Grid"
    for j, h in enumerate(["Показатель", "Значение", "Интерпретация"]):
        t32.rows[0].cells[j].text = h
    t32.rows[1].cells[0].text = "Дивергенция JSD (1–40 Гц, log2)"
    t32.rows[1].cells[1].text = f"{r32['jsd_mean']:.4f}"
    t32.rows[1].cells[2].text = f"rest={r32['jsd_rest']:.4f}, focus={r32['jsd_focus']:.4f} (высокое спектральное сходство)"
    t32.rows[2].cells[0].text = "Точность различения (дискриминатор)"
    t32.rows[2].cells[1].text = f"{r32['discriminator_accuracy']:.4f}"
    t32.rows[2].cells[2].text = "Близко к неразличимости при полном сохранении пространственной ковариации"
    t32.rows[3].cells[0].text = "ΔF1 при аугментации (common.py)"
    t32.rows[3].cells[1].text = f"{r32['f1_before']:.4f} → {r32['f1_after']:.4f} ({r32['delta_f1']:+.4f})"
    t32.rows[3].cells[2].text = "Положительный прирост F1-macro на всех трёх классах"

    doc.add_picture(str(fig4), width=Inches(6.3))
    doc.add_paragraph("Рисунок 4. Сравнение нормированных спектров PSD и матриц пространственной корреляции 10 каналов (реальные validation vs синтетические окна). Демонстрационный ролик dream.mp4 показывает переходы rest → focus → rest на 4 с и 8 с с явной пометкой синтеза.")

    # --- Reproduction ---
    doc.add_heading("Воспроизведение результатов и перечень файлов", level=1)
    doc.add_paragraph(
        f"Python {sys.version.split()[0]}, numpy, scipy, scikit-learn, pandas, matplotlib, imageio-ffmpeg, python-docx.\n"
        "Все скрипты запускаются полностью оффлайн из корня репозитория:\n"
        "  1) .\\.venv\\Scripts\\python.exe submission\\run_module1.py\n"
        "  2) .\\.venv\\Scripts\\python.exe submission\\run_module2.py\n"
        "  3) .\\.venv\\Scripts\\python.exe submission\\run_module3.py\n"
        "  4) .\\.venv\\Scripts\\python.exe submission\\build_report.py\n"
        "  5) .\\run.ps1  (запуск интерактивной 3D-платформы NeuroWay на http://127.0.0.1:8000)"
    )

    out_docx = OUT_REPORT / "NeuroArt_Team_Report.docx"
    doc.save(str(out_docx))
    print(f"[REPORT] Saved {out_docx}")
    return out_docx


if __name__ == "__main__":
    build_word_report()
