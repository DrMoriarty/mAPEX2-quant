# mAPEX2-quant — квантизация MoE-моделей алгоритмом mAPEX2

Набор скриптов для квантизации MoE-моделей llama-архитектуры (GGUF)
алгоритмом **mAPEX2** (modified Adaptive Precision for EXert Models v2):
per-tensor mix квантов по 15-ступенчатой шкале Tier. Основная целевая
аудитория — модели **26B и выше**; модель-пример Mellum2-12B важна как
проверка переносимости, но не критична.

Квантование выполняется модифицированным llama.cpp через
`llama-quantize --tensor-type-file` — per-tensor типы одним итоговым GGUF
из исходного BF16/F16/F32 файла. Рецепт ступени генерируется пакетом
`mapex2/` по одним только метаданным GGUF — без деквантизации.

Пути к llama-бинарникам и KLD-датасету не захардкожены:

- каталог бинарников: флаг `--bin DIR` → переменная окружения
  `MAPEX2_BIN_DIR` → поиск bare-имён `llama-quantize`/`llama-perplexity`
  в PATH;
- KLD-датасет (только в `batch_quantize.py`, только явно): флаг
  `--dataset FILE` → переменная окружения `MAPEX2_DATASET` — дефолтного
  пути нет, при `--kld` без того или другого скрипт отказывает до
  запуска прогонов.

## Результаты замеров (Ornith-1.5-35B-A3B)

Замеры квантов референс-модели Ornith-1.5-35B-A3B (198 прогонов лестницы,
методика и таблицы Δ — `quant-ladder/reports/formula.md` исходного проекта).

Зависимость качества (KLD) от размера файла по ступеням лестницы:

![Ornith-1.5-35B-A3B: размер ↔ KLD](img/ornith-1.5-35b-a3b-size-kld.png)

Бенчмарк-оценки квантованных ступеней:

![Ornith-1.5-35B-A3B: benchmark scores](img/ornith-1.5-35b-a3b-benchmark-scores.png)

## Шкала tier (15 ступеней)

Целевой размер ступени — степенное размещение (p=2) между полным Q8_0 и
полным IQ1_S **самой модели**:

```
target_i = S_min + (S_max − S_min) · ((15 − i) / 14)²,   i = 1..15
```

- `S_max` — размер «весь квантуемый вес в Q8_0» (Tier1), `S_min` — «в IQ1_S»
  (Tier15); считаются по метаданным GGUF (`mapex2/tiers.py`), единица —
  ГиБ = 2^30 байт;
- допуск попадания в ступень — **±10%**;
- референсы: Ornith `S_max=36.0`, `S_min=8.5` ГиБ
  (`quant-ladder/ladder.json`), Mellum `S_max=12.034`, `S_min=3.490` ГиБ —
  формула с p=2 воспроизводит обе лестницы точно.

Набор типов — 14: `q8_0, q6_k, q5_k, q4_k, q3_k, q2_k, iq4_nl, iq4_xs,
iq3_s, iq3_xxs, iq2_xs, iq2_xxs, iq1_m, iq1_s`.

**Порядок деградации (severity)** — типы упорядочены по возрастанию
«грубости» (bytes-weighted mean NMSE): `q8_0 → q6_k → q5_k → q4_k →
iq4_nl/iq4_xs → iq3_s → q3_k → iq3_xxs → q2_k → iq2_xs → iq2_xxs → iq1_m →
iq1_s`. Юнит деградирует по этой цепочке строгими шагами по размеру.

**Группы тензоров** (первый совпавший паттерн определяет группу):

| группа | тензоры |
|---|---|
| `attn` | `blk.N.attn_{q,k,v,qkv,output,gate}.weight` + `ssm_{out,alpha,beta}.weight` |
| `exps_gu` | `blk.N.ffn_{gate,up}_exps.weight` |
| `exps_d` | `blk.N.ffn_down_exps.weight` |
| `shexp` | `blk.N.ffn_{gate,up,down}_shexp.weight` |
| `router` | `blk.N.ffn_gate_inp.weight` (F32; по умолчанию вне квантизации, тип задаётся явно: `--override router=bf16`/`q8_0`) |
| `embed` | `token_embd.weight` + `output.weight` |

Всё прочее (нормы, `ssm_conv1d`, `ssm_a/dt`) — F32, не квантуется.
MTP/NextN-слой (`<arch>.nextn_predict_layers`) — вне вёдер, его квантуемый
вес квантуется по политике ступени: bf16 (исходный тип, pinned) до T6,
q6_k на T7–11, q4_k на T12–14, T15 — тернарный рецепт (эксперты MTP
PTQ1_0 + остальное Q4_K).

**Вёдра (юниты гранулярности):** `exps_gu`/`exps_d` — head (первые 20%
блоков) + tail; `attn` — edge (первый + последний блок) + mid; `shexp`,
`embed` — целиком.

**Инварианты рецептов:** attention не хуже экспертов (severity-ранг типа
attn-юнита ≤ рангу лучшего экспертного юнита); краевые/головные блоки не
хуже остальных (`edge ≥ mid`, `head ≥ tail`). Деградация начинается с
«хвостов» (`exps_gu:tail` и т.д.) — так устроены все победители ступеней.

Таблицы Δ (стоимости KLD по группам) — в референс-проектах:
`quant-ladder/reports/formula.md` (Ornith-1.5-35B-A3B) и
`quant-ladder/reports/formula-mellum.md` (Mellum2-12B-A2.5B).
Они **модельно-специфичны** и в v1 не используются для новых моделей.
Полная методика — в `AGENTS.md` репозитория.

## Установка и зависимости

- Python 3; базовые зависимости ставятся из `requirements.txt` в корне
  репозитория: `gguf` (gguf-py — чтение метаданных и `GGML_QUANT_SIZES`).
  Без тяжёлых зависимостей.

  ```sh
  pip install -r requirements.txt
  ```

- `matplotlib` — необязательная зависимость, только для графика Size↔KLD в
  `batch_quantize.py` (в `requirements.txt` не входит, чтобы базовая
  установка её не тянула):

  ```sh
  pip install matplotlib
  ```

  Без неё `quantize_tier.py` и `estimate_tier.py` работают, а
  `batch_quantize.py` пропускает график с предупреждением в stderr.

- Бинарники модифицированного llama.cpp (`llama-quantize`,
  `llama-perplexity`). Каталог задаётся флагом `--bin DIR`, переменной
  окружения `MAPEX2_BIN_DIR` или поиском по PATH (приоритет:
  флаг → env → PATH); без него скрипты отказывают с подсказкой.

## Использование

### quantize_tier.py — квантизация в один tier

```sh
# ступень 3 Ornith: exps q6_k, attn/embed q8_0 — imatrix не нужен
python3 quantize_tier.py /path/to/Ornith-1.5-35B-BF16.gguf --tier 3

# ступень 9 содержит iq-типы — обязателен --imatrix
python3 quantize_tier.py /path/to/Ornith-1.5-35B-BF16.gguf \
    --tier 9 \
    --imatrix /path/to/Ornith-imatrix.gguf

# только расчёт размера, без создания файла
python3 quantize_tier.py ... --tier 5 --dry-run
```

Флаги: `--tier N` (1..15, обязателен), `--imatrix FILE`, `--output PATH`
(по умолчанию `<модель>.t<N>.gguf` рядом с исходником), `--dry-run`,
`--override GROUP=TYPE` (повторяемый: сменить тип всех вёдер группы
  `attn`/`exps_gu`/`exps_d`/`shexp`/`router`/`embed`, например `--override
  shexp=iq4_xs` — вариант тира с лёгкими shared-экспертами или
  `--override router=bf16` — роутер ffn_gate_inp из F32 в bf16 (fallback
  q8_0) ради tg-скорости; оценка размера пересчитывается, инварианты шаблона
  осознанно не проверяются).
  Дефолтный override роутера: на ступенях 9–14 роутер ffn_gate_inp.weight
  квантуется в q8_0 (tg +2.5…+3.8% при KLD в пределах шума методики,
  файл меньше на 0.046–0.079 ГиБ — замеры router-override-report.md,
  flint-v1.1); ступени 1–8 — пин роутера в F32, ступень 15 (тернарная) —
  F32 (рецепт зафиксирован). Явный `--override router=...` побеждает
  дефолт. Ванильная llama.cpp игнорирует строки tensor-type-file для
  ffn_gate_inp — перед сборкой делается dry-run-проба поддержки (два
  dry-run'а, у одного роутер закреплён в f32, у другого назначен q8_0);
  при отсутствии поддержки — предупреждение и фолбэк: роутер остаётся в
  исходном типе, оценка mapex2 пересчитывается под фактический рецепт),
`--bin DIR` (каталог с `llama-quantize`; приоритет: флаг → env
  `MAPEX2_BIN_DIR` → PATH). Скрипт печатает рецепт ступени (вёдра и типы),
запускает
`llama-quantize --tensor-type-file <tmp> [--imatrix <file>] <src> <out> q8_0`
и в конце сверяет фактический размер с предсказанием mapex2.

**Правило imatrix:** типы `iq1_s, iq1_m, iq2_xxs, iq2_xs, iq3_xxs` (и `q2_k`
по регламенту проекта) требуют importance matrix — если рецепт ступени их
содержит, а `--imatrix` не задан, скрипт отказывает **до** запуска
квантизации с перечнем offending-типов. Типы `q8_0 … q4_k, iq4_nl, iq4_xs`
можно квантизовать без imatrix.

### estimate_tier.py — оценка размера tier'а

Вход — GGUF с **любым** исходным квантом (включая уже квантизованный mix):
размер считается по метаданным (n_elements) и блочной структуре типов,
исходный квант значения не имеет. `--breakdown` добавляет детализацию по
вёдрам; `--min-bytes`/`--max-bytes` переопределяют якоря S_min/S_max.

```sh
python3 estimate_tier.py /path/to/Mellum2-12B-A2.5B-Thinking-bf16.gguf \
    --tier 7
```

Пример вывода (Mellum2-12B, ступень 7):

```
модель: /path/to/Mellum2-12B-A2.5B-Thinking-bf16.gguf
arch: mellum, блоков: 28 (+0 MTP/NextN), тензоров: 339 (квантуется 198, вне квантизации 141)
S_min (всё iq1_s): 3.490 ГиБ   S_max (всё q8_0): 12.034 ГиБ
внимание: ffn_down_exps этой архитектуры квантизуется llama-quantize с fallback (q6_k→q8_0, q5_k→q5_1, q4_k→q5_0, q3_k/q2_k→q4_0, iq*→iq4_nl) — оценка учитывает физические типы

ступень 7
  целевой размер:         6.280 ГиБ
  допуск ±10%:             5.652 .. 6.908 ГиБ
  предсказанный размер:   5.817 ГиБ
  отклонение от target:   -7.37% (в допуске)

распределение по типам квантов:
  тип                 байт        ГиБ    доля
  iq3_s         3179151360      2.961   50.9%
  iq4_nl        2080899072      1.938   33.3%
  q6_k           487710720      0.454    7.8%
  q8_0           481296384      0.448    7.7%
  f32             17069056      0.016    0.3%

распределение по группам тензоров:
  группа              байт        ГиБ    доля
  attn           487710720      0.454    7.8%
  exps_gu       3179151360      2.961   50.9%
  exps_d        2080899072      1.938   33.3%
  embed          481296384      0.448    7.7%
  прочее          17069056      0.016    0.3%
```

### batch_quantize.py — пакетная квантизация в набор tier'ов

```sh
# вся лестница Mellum (1..15 по умолчанию) с imatrix и замером KLD
python3 batch_quantize.py /path/to/Mellum2-12B-A2.5B-Thinking-bf16.gguf \
    --from 1 --to 15 \
    --imatrix /path/to/Mellum2-12B-A2.5B-Thinking-imatrix.gguf \
    --kld /path/to/Mellum2-12B-A2.5B-base_logits.kld \
    --dataset /path/to/combined_all_micro-light.txt

# пересобрать README.md и график готовой папки без квантизации
python3 batch_quantize.py --out /path/to/Mellum2-12B-A2.5B-Thinking-tiers --readme-only
```

Флаги: `--from N` / `--to N` (по умолчанию все 15), `--imatrix FILE`,
`--kld BASE_LOGITS`, `--dataset FILE` (датасет KLD-прогонов, задаётся
только явно: флаг или env `MAPEX2_DATASET`, обязателен при `--kld`),
`--out DIR` (по умолчанию `<модель>-tiers` рядом с исходником), `--bin DIR`
(приоритет: флаг → env `MAPEX2_BIN_DIR` → PATH), `--readme-only`. Проверка imatrix выполняется для **всех** ступеней
диапазона до запуска: если хоть одной нужен imatrix, а он не задан,
отказывает весь запуск.

Результат — папка:

```
<имя модели>-TierN.gguf   по одному файлу на ступень
README.md                 таблица tier / файл / размер / KLD
size-kld.png              график размер ↔ KLD (если KLD измерялся)
kld.json                  измеренные KLD-значения по ступеням
logs/TierN.kld.log        логи llama-perplexity
```

README.md целится в загрузку папки на HuggingFace: график вставляется
относительной ссылкой `![Size-KLD](size-kld.png)` в корне папки — HF-карточка
рендерит его сразу. Прогоны длинные (десятки минут на ступень для 12B),
поэтому скрипт идемпотентен: готовый tier-файл не переквантизуется, ступень
с готовым KLD в `kld.json` не прогоняется повторно; после ручного прогона
значение можно подложить в `kld.json`
(`{"14": 1.2345}` или `{"14": {"kld": 1.2345, "kld_unc": 0.0123}}`) и
пересобрать README режимом `--readme-only`.

## Замер KLD (единая методика)

```sh
BIN=$MAPEX2_BIN_DIR   # или явный путь к каталогу с llama.cpp-бинарниками
$BIN/llama-perplexity \
    -m <tier-N.gguf> \
    -f <датасет> \
    --kl-divergence --kl-divergence-base <base_logits.kld> \
    -ngl 99 2>&1 | tee <log>
```

- **`-c` НЕ задавать** — базовые логиты снимаются с дефолтным контекстом;
  параметры всех прогонов должны совпадать.
- Базовые логиты: тот же бинарник, `-m <bf16.gguf> -f <датасет>
  --kl-divergence-base <out.kld> -ngl 99` (без `--kl-divergence`).
- Метрика — `Mean KLD` из summary (`Mean KLD : x ± y`); `batch_quantize.py`
  парсит её сам и пишет в `kld.json`/README.
- `batch_quantize.py` подаёт микс с самого итогового файла ступени — это
  эквивалентно замеру микса из variant-файлов
  (`-m <bf16> --tensor-variants <rules>`) и дополнительно учитывает
  фактические fallback-типы llama-quantize.
- Длинные прогоны — только в background-режиме.

## Известные ограничения

- **Fallback down-экспертов у части архитектур.** У Mellum (arch `mellum`)
  супер-блочные k-кванты физически не ложатся на `ffn_down_exps` —
  llama-quantize молча кладёт другой тип: `q6_k→q8_0, q5_k→q5_1, q4_k→q5_0,
  q3_k/q2_k→q4_0`, все `iq*→iq4_nl`. Оценка размера обязана считать
  физический тип (это делает `mapex2/fallback.py`), иначе размер ступеней
  с k-квантами на down занижается до ~10% группы.
- **Таблицы Δ модельно-специфичны** (Ornith `reports/formula.md`, Mellum
  `reports/formula-mellum.md`) и в v1 не используются для новых моделей;
  там, где нужна оценка KLD без прогона, использовать их как референсный
  диапазон.
- **MTP/NextN-слой** — по политике ступени: bf16 (pinned) до T6, q6_k на
  T7–11, q4_k на T12–14, T15 — тернарный рецепт. **F32-тензоры** (роутер,
  нормы, `ssm_conv1d`, `ssm_a/dt`) не квантизуются — остаются в типе
  исходного файла.
- imatrix, в которой нет `token_embd.weight`/`output.weight`, работает:
  эти тензоры квантизуются с равномерными весами с предупреждением.

## Roadmap

- **Взаимодействие с HuggingFace (download/upload)** в `batch_quantize.py` —
  планируемое отдельное задание. При проектировании место оставлено:
  HF-логика не смешивается с логикой квантизации.
