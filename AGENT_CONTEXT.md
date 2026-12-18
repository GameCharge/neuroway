# AGENT_CONTEXT.md — Хэндофф для Antigravity на хакатоне (NeuroWay)

Этот файл написан специально для того, чтобы ИИ-агент (Antigravity) на другом ноутбуке за 1 чтение полностью понял проект, не сломал готовые части и за 10–15 минут адаптировал систему под реальный датасет хакатона **«NeuroArt: мозговая активность и Art-Science» (ГУАП × ООО «РЕГО»)**.

---

## 1. Архитектура и карта файлов

```
neuroway/
├── requirements.txt           # fastapi, uvicorn, numpy, scipy, scikit-learn, pandas, mne, python-multipart
├── run.ps1                    # Запуск: .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
├── data/                      # Сюда класть реальные файлы ЭЭГ на хакатоне (игнорируются в .gitignore)
├── backend/
│   ├── dsp.py                 # Препроцессинг (notch 50 Гц, bandpass 0.5-45 Гц), Welch PSD, 23 биофизические фичи
│   ├── data_loader.py         # Универсальный загрузчик (.edf, .csv, .npy, .fif) + генератор демо-архива (5 субъектов x 2 сессии)
│   ├── ml_models.py           # Модуль 2: GroupKFold (честная CV) vs Random Split, ExtraTreesClassifier + GBR (attention/load)
│   ├── neuro_archive.py       # Модуль 3: Session-wise биометрия, NearestNeighbors cosine search, PCA map, Synthetic Dreams + 3-way validation
│   └── main.py                # FastAPI API + статика фронтенда + AppState.initialize()
└── frontend/
    ├── index.html             # Минималистичный музейный UI (3 вкладки + модалка Паспорта)
    ├── style.css              # Тёмная безрамочная эстетика (#04060a, #64d2ff, #a594ff), кастомные select
    ├── brain_mesh.bin         # 2.08 МБ — 65,000 точек реальной МРТ-коры FreeSurfer fsaverage5 [x,y,z,nx,ny,nz,gyrus,region]
    ├── brain_surface.bin      # 0.80 МБ — 40,960 треугольников fsaverage5 для невидимого Z-буфера (отсечение задних точек)
    ├── shaders.js             # Единый WebGL1 движок: 3D-интро (дорога -> NeuroWay -> мозг) + 3 мира (Мозг, Вихрь, Волны) + фильтр ритмов
    ├── audio.js               # 5-инструментальный Web Audio синтезатор (Handpan, Karplus-Strong Guitar, Harp, Cosmos Synth, Felt Piano)
    ├── passport.js            # Генератор SVG/PNG биометрического постера NeuroWay
    └── app.js                 # Контроллер, HiDPI графики (setupHiDPICanvas), WebM видео+аудио рекордер
```

---

## 2. Единый контракт данных (Backend → Frontend)

Любая запись (реальная, загруженная через `+ Файл` или сгенерированный «Синтетический сон») приводится методом `STATE.analyze_recording(rec)` в `backend/main.py` к единому JSON:

- `recording_id`, `title`, `subject_id`, `fs`, `channels`, `duration_sec`, `is_synthetic`
- `summary`: `{ dominant_state, state_distribution, mean_attention, mean_cognitive_load, mean_iaf_hz, mean_slope, mean_connectivity, mean_bands, psd_freqs, mean_psd_log }`
- `identity`: `{ predicted_subject, confidence, top_candidates, global_mean_bands }`
- `frames[]` (шаг `0.25s`, окно `2.0s`):
  ```json
  {
    "t": 12.5,
    "bands": { "delta": 0.15, "theta": 0.20, "alpha": 0.35, "beta": 0.24, "gamma": 0.06 },
    "iaf": 10.1,
    "slope": -1.55,
    "connectivity": 0.62,
    "raw_preview": [ ...64 floats in -1..1... ],
    "psd_log": [ ...32 floats... ],
    "attention": 0.74,
    "cognitive_load": 0.58,
    "state": "focus",
    "state_probs": { "relax": 0.12, "focus": 0.81, "load": 0.07 },
    "true_state": "focus",
    "true_attention": 0.76,
    "true_load": 0.55,
    "is_synthetic": false
  }
  ```

---

## 3. Что НЕ ЛОМАТЬ (осознанные решения пользователя)

1. **Бренд:** строго **`NeuroWay`** (не NeuroArt).
2. **Визуал (`frontend/shaders.js`):**
   - Оставить ровно **3 мира**: `Мозг · частицы`, `Вихрь · Anadol`, `Волны · океан`.
   - Использовать **НЕ-аддитивный блендинг** (`SRC_ALPHA, ONE_MINUS_SRC_ALPHA`) для интро и 3D-мозга + невидимый Z-окклюдер (`gl.colorMask(false)`), иначе точки засвечиваются и сливаются в кашу.
   - В GLSL ES 1.00 (Windows ANGLE) **НЕ использовать `uniform int`** одновременно в вершинном и фрагментном шейдере (использовать `uniform float`), иначе шейдер тихо не линкуется.
   - Вращение мозга мышкой имеет физическую инерцию (`this.yaw`, `this.yawVel`) — без телепортации при отпускании.
3. **Интро:** единый WebGL-канвас на тех же 65 000 частицах: дорога едет на зрителя 1.45с и уходит вниз за кадр → отдельные 11% частиц слетаются извне в воздушную надпись `NeuroWay` → все 65 000 частиц раскрываются **напрямую из букв** в 3D-мозг → плавно появляется `#app-shell`.
4. **Звук (`frontend/audio.js`):** `masterGain = 0.48`, по умолчанию `handpan`, гитара сделана через **Karplus-Strong** (не менять на sawtooth!), виолончель/чаши/Rhodes пользователь попросил убрать.
5. **Графики (`frontend/app.js`):** все `<canvas>` обязательно рисовать через `setupHiDPICanvas(canvas)` для чёткости текста.
6. **Sklearn на Windows:** в `ml_models.py` и `neuro_archive.py` использовать `n_jobs=1` (при `n_jobs=-1` на Windows запуск тормозит из-за спавна процессов).

---

## 4. Чеклист доработки НА хакатоне (пошагово)

### Шаг 1. Провести EDA реального датасета
Когда выдадут данные, положить их в `d:\hackaton\data\` и проверить:
- Формат файлов (`.edf`, `.csv`, `.mat`, `.npy`, `.fif`), частоту дискретизации `fs`, количество и имена каналов.
- Где хранятся метки: `subject_id` (для Модуля 3 и `GroupKFold`), `state` (классы функциональных состояний), `attention` / `cognitive_load` (готовые столбцы или нужно вычислять по формулам/разметке).

### Шаг 2. Подключить реальный датасет в `backend/data_loader.py` и `backend/main.py`
- Написать функцию `load_hackathon_dataset(data_dir: Path) -> list[EEGRecording]` по образцу `build_demo_archive()` / `load_uploaded_eeg()`.
- В `backend/main.py` в методе `AppState.initialize()` заменить `recs = build_demo_archive()` на загрузку реального датасета (с фолбэком на `build_demo_archive()`, если папка `data/` пуста).
- Если в датасете много длинных записей, в `initialize()` можно увеличить `step_sec` с `0.5` до `1.0` или `2.0`, чтобы обучение при старте занимало < 10 секунд.

### Шаг 3. Адаптировать классы состояний и таргеты (Модуль 2)
- Если названия классов состояний отличаются от `["relax", "focus", "load"]`:
  - Обновить `STATE_LABELS` и `STATE_COLORS` в `frontend/app.js` и `stateMap` в `frontend/passport.js`.
  - Обновить ключи `PROGRESSIONS` в `frontend/audio.js` (или маппить новые состояния на 3 музыкальных лада: спокойный / сфокусированный / напряжённый).
  - Обновить `<select id="dream-trajectory">` в `frontend/index.html` под реальные названия состояний.
- При необходимости улучшить фичи в `backend/dsp.py` (например, если есть конкретные названия каналов `Fp1/Fp2/O1/O2/Cz`, добавить точную фронтальную асимметрию и региональные PSD) и попробовать `LightGBM` / `CatBoost` / тюнинг `ExtraTrees` + `GBR` в `backend/ml_models.py`.

### Шаг 4. Калибровка визуала и звука под реальные амплитуды (Модуль 1)
- Проверить в `frontend/shaders.js` (`updateBrainState`) коэффициенты масштабирования ритмов (`b.alpha * 1.9`, `b.beta * 2.2` и т.д.) — если реальная альфа/бета в данных сильно ниже или выше, подкрутить множители или сделать нормализацию по 5–95% квантилям на бэкенде.
- Если жюри требует отдельный файл аудиовизуального произведения — нажать `▶ Старт` + `● Запись` (или `H` для чистого режима экспозиции) и сохранить `.webm` (при желании переконвертировать в `.mp4` через `ffmpeg`).

### Шаг 5. Проверка Модуля 3 (Нейроархив и синтетические сны)
- Проверить, что в `neuro_archive.py`:
  - `session_wise_accuracy` (идентификация человека) считается честно (если у каждого человека 1 длинная запись — разбивать её на 2 половины train/test по времени, чтобы не было утечки перекрывающихся окон!).
  - `synthesize_dream()` генерирует сигнал с реальным числом каналов (`len(rec.channels)`) и реальной `fs` датасета, а `spectral_correlation` > 0.85 и `classifier_state_match` высокий.
- При желании добавить экспорт сгенерированной синтетической ЭЭГ в `.csv` / `.npy` (endpoint `/api/dream/export`), если эксперты попросят файл синтетической ЭЭГ.
