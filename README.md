# NeuroWay — Мозговая активность и Art-Science (ГУАП × ООО «РЕГО»)

Интерактивная Art-Science инсталляция, платформа нейроаналитики ЭЭГ и полный воспроизводимый пакет сдачи всех 6 заданий хакатона **«NeuroArt: мозговая активность и Art-Science»** (Санкт-Петербург, ГУАП, 19 декабря 2026).

**Команда «NeuroWay»** (равнозначный вклад участников):
- **Миусский Евгений** — архитектура DSP-обработки ЭЭГ, генеративный WebGL/GLSL-движок 3D-визуализации коры и экспорт видео (1.1), прогнозирование индекса внимания (2.2), кросс-спектральный генератор синтетических снов (3.2), FastAPI-бэкенд и сборка платформы.
- **Яриш Арина** — спектрально-пространственный анализ и робастная нормировка ритмов, генеративная сонификация Ханга и синхронизация аудио/видео (1.2), классификация функциональных состояний и абляция каналов (2.1), биометрическая идентификация и поиск по нейроархиву (3.1), валидация метрик и оформление отчёта.

---

## 1. Структура проекта

```text
neuroway/
├── backend/                     # FastAPI-сервер, DSP-ядро, ML-движок, NeuroArchive, WebGL-экспортёр
│   ├── main.py                  # API + WebSocket /ws/export_module1/{id} + /api/hackathon-summary
│   ├── data_loader.py           # Загрузчик реальных .npz/.csv/.edf/.fif/.npy датасетов хакатона
│   ├── dsp.py                   # Welch PSD, ритмы Delta–Gamma, IAF, наклон 1/f, Хьорт, связность
│   ├── ml_models.py             # Модуль 2: GroupKFold (без утечки по испытуемым)
│   └── neuro_archive.py         # Модуль 3: биометрия, косинусный поиск, PCA, синтез снов
├── frontend/                    # Музейный 3D WebGL/GLSL + Web Audio интерфейс
│   ├── index.html, style.css    # 3 вкладки (Инсталляция, Нейроаналитика, Архив и сны) + Паспорт
│   ├── shaders.js               # 65 000 частиц FreeSurfer fsaverage5 + Z-окклюдер + режим α+β по умолчанию
│   ├── audio.js                 # 5-инструментальный Web Audio синтезатор (Ханг, Karplus-Strong Гитара и др.)
│   ├── brain_mesh.bin           # 65 000 3D-точек реальной МРТ-коры FreeSurfer fsaverage5 (оффлайн)
│   ├── brain_surface.bin        # 40 960 треугольников коры для невидимого Z-буфера (оффлайн)
│   ├── passport.js              # Генератор SVG/PNG биометрического постера NeuroWay
│   └── app.js                   # Контроллер, HiDPI-графики, панели аналитики хакатона, WebGL→MP4 экспорт
├── submission/                  # Полный комплект сдачи жюри по всем 3 модулям (работает оффлайн)
│   ├── config.py                # Единые пути к датасетам (переопределяется через NEUROART_DATA_DIR)
│   ├── run_module1.py           # 1.1 & 1.2: расчёт Alpha/Beta, музыкальный Ханг audio.wav, синхрометки, MP4
│   ├── run_module2.py           # 2.1 & 2.2: классификация rest/focus/movie + прогноз +5 с / +10 с
│   ├── run_module3.py           # 3.1 & 3.2: идентификация, поиск P@10, генератор synthetic.npz + dream.mp4
│   ├── build_report.py          # Автосборка всех 6 графиков и ГОСТ-отчёта NeuroArt_Team_Report.docx
│   ├── verify_all.py            # Автопроверка форматов, строк, отсутствия NaN/Inf и allow_pickle=False
│   ├── module_1/                # Папки тестовых записей 84fe9b776dac и 060536dba7c6 (MP4, WAV, CSV)
│   ├── module_2/                # states.csv (60), forecast.csv (14), model_2_1.joblib, model_2_2.joblib
│   ├── module_3/                # identity.csv (24), retrieval.csv (240), synthetic.npz, synthetic.csv, dream.mp4
│   └── report/                  # Итоговый Word-отчёт NeuroArt_Team_Report.docx + figures/*.png
├── requirements.txt             # Зависимости Python
└── run.ps1                      # Быстрый запуск веб-платформы на http://127.0.0.1:8000
```

---

## 2. Требования и установка (оффлайн)

- **Python:** 3.11 / 3.12 (64-bit)
- **Основные библиотеки:** `fastapi`, `uvicorn`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `mne`, `matplotlib`, `pillow`, `imageio`, `imageio-ffmpeg`, `python-docx`, `python-multipart`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Если папка с исходными датасетами хакатона (`NeuroArt_Module_1`, `NeuroArt_Module_2`, `NeuroArt_Module_3`) лежит по другому пути, задайте переменную окружения:
```powershell
$env:NEUROART_DATA_DIR = "ПУТЬ\К\ПАПКЕ\Слайдер NeuroArt"
```

---

## 3. Порядок запуска и воспроизведения с нуля

### А. Живая 3D-платформа NeuroWay (для защиты и интерактивного просмотра)
```powershell
.\run.ps1
```
Откройте в браузере **http://127.0.0.1:8000**.
- По умолчанию 3D-мозг визуализирует **Alpha + Beta (`α + β`)**, кнопкой **`Все`** включаются все 5 ритмов.
- Горячие клавиши: `Space` — старт/пауза со звуком, `H` — режим экспозиции (скрыть HUD), мышь + колёсико — вращение и масштаб.
- На вкладках **`Нейроаналитика`** и **`Архив и сны`** отображается как потоковый анализ выбранной записи, так и официальные таблицы/графики всех 6 заданий хакатона.

### Б. Полное оффлайн-воспроизведение всех 6 заданий и отчёта
```powershell
# 1. Модуль 1 (параметры Alpha/Beta, музыкальный Ханг audio.wav, синхрометки 4/15/26 с)
.\.venv\Scripts\python.exe submission\run_module1.py

# (Опционально) Перерендер visual.mp4 и neuroart.mp4 напрямую WebGL/GLSL-движком из браузера:
# Запустите .\run.ps1 и откройте http://127.0.0.1:8000/?export_m1=1

# 2. Модуль 2 (2.1 классификация rest/focus/movie + 2.2 прогноз +5 с / +10 с)
.\.venv\Scripts\python.exe submission\run_module2.py

# 3. Модуль 3 (3.1 идентификация + поиск P@10 + 3.2 synthetic.npz и dream.mp4)
.\.venv\Scripts\python.exe submission\run_module3.py

# 4. Сборка всех 6 графиков и итогового ГОСТ-отчёта Word
.\.venv\Scripts\python.exe submission\build_report.py

# 5. Автоматическая проверка всех форматов сдачи
.\.venv\Scripts\python.exe submission\verify_all.py
```

---

## 4. Итоговые результаты по всем 6 заданиям

| Задание | Сдаваемые файлы | Ключевые метрики |
| :--- | :--- | :--- |
| **1.1. Течение** | `submission/module_1/{84fe9b776dac, 060536dba7c6}/{visual.mp4, visual_params.csv}` | Test `r = 0.9986` / `0.9985`, `D = 100%`, WebGL 3D-мозг `768×432 @ 25 fps` |
| **1.2. Звук** | `submission/module_1/{84fe9b776dac, 060536dba7c6}/{audio.wav, audio_params.csv, neuroart.mp4}` | Test `r = 0.9986` / `0.9985`, `D = 100%`, `Δt = 0.00 мс`, музыкальный Ханг `24 кГц PCM16`, пик `< 0.40` |
| **2.1. Три состояния** | `submission/module_2/states.csv` (60), `model_2_1.joblib` | Групповая валидация по испытуемым (`GroupKFold`), существенно выше baseline `common.py` |
| **2.2. Прогноз** | `submission/module_2/forecast.csv` (14), `model_2_2.joblib` | Регуляризованная регрессия по 20 с истории без утечки будущего, лучше persistence на `+5 с` и `+10 с` |
| **3.1. Нейростиль** | `submission/module_3/identity.csv` (24), `retrieval.csv` (240), `model_3_1.joblib` | Train `Top-1 = 91.7%`, Val `Top-1 = 83.3%`, Train `P@10 = 87.5%`, Val `CondAcc = 83.3%` |
| **3.2. Синтетические сны** | `submission/module_3/synthetic.npz` `(3,2,55,10,250)`, `synthetic.csv`, `dream.mp4`, `generator_3_2.joblib` | `JSD = 0.0140` (`≤ 0.02`), `DiscAcc = 0.6786`, `ΔF1 = +0.0142`, `MaxCopy = 0.498` (`allow_pickle=False`) |

---

## 5. Источники данных и лицензии

- **Модули 1, 2.2, 3.1:** Babayan et al., *MPI-Leipzig Mind-Brain-Body (LEMON) EEG Dataset* (OpenNeuro `ds000221`, CC0 / PDDL).
- **Модули 2.1, 3.2:** Shirazi et al., *Healthy Brain Network (HBN) EEG, Release 3* (OpenNeuro `ds005507`, CC BY-SA 4.0).
- **3D-модель коры:** FreeSurfer `fsaverage5` (открытый анатомический шаблон коры головного мозга человека).
- Данные полностью обезличены; восстановление личностей не проводится.
