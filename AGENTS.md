# mAPEX2-quant — набор скриптов квантизации MoE-моделей алгоритмом mAPEX2

## Цель проекта

Скрипты для квантизации MoE-моделей (llama-архитектура, GGUF) алгоритмом
mAPEX2 (modified Adaptive Precision for EXert Models v2): per-tensor mix
квантов по 15-ступенчатой шкале Tier. Основная целевая аудитория — модели
**26B и выше**; модель-пример Mellum2-12B важна как проверка переносимости,
но не критична.

Проект — обычный python-пакет без сборки: скрипты запускаются `python3` из
корня репозитория. Целевая машина — Apple Silicon, 48 ГБ RAM, 18 ядер, Metal.

## Источники формул (только чтение!)

Два практических замера, из которых взята вся методика:

| Проект | Что это |
|---|---|
| `/Users/vasi.makarov/pr/models/Ornith-1.5-35B-A3B` | источник: лестница 15 tier'ов, формула, валидация (`quant-ladder/`, `quant-ladder/reports/formula.md`) |
| `/Users/vasi.makarov/pr/models/Mellum2-12B-A2.5B` | проверка переносимости на другую архитектуру (`quant-ladder/reports/formula-mellum.md`) |

В обоих проектах читать можно всё, **изменять и удалять ничего нельзя**.
Дополнительно: документация инструмента —
`/Users/vasi.makarov/pr/atomic-llama-cpp-turboquant/docs/quant-mix-search.md`.

## Инструмент квантизации

Модифицированный llama.cpp: `/Users/vasi.makarov/pr/atomic-llama-cpp-turboquant`,
бинарники `build/bin/`. Ключевые возможности:

- `llama-quantize --tensor-type-file FILE` — per-tensor типы: строки
  `tensor_name=ggml_type` (имя точное) или regex-паттерн, разделитель
  пробел/перевод строки. Это основной способ получить **один итоговый GGUF**
  заданного tier'а из исходного BF16/F16/F32 файла.
- `llama-quantize --dry-run` — посчитать итоговый размер без квантизации.
- `llama-quantize --tensor-stats FILE` — JSON-строка на тензор: `name, type,
  ne, n_elements, bytes, quantizable, quantized, nmse, cos, max_err`.
- `llama-perplexity --tensor-variants FILE` — загрузка микса из store-файлов
  для замера KLD без сборки итогового файла.
- `--imatrix file` — importance matrix, передаётся при квантизации.

## 15-ступенчатая шкала Tier

Целевой размер ступени — степенное размещение (p=2) между полным Q8_0 и
полным IQ1_S **самой модели**:

```
target_i = S_min + (S_max − S_min) · ((15 − i) / 14)^2,   i = 1..15
```

- `S_max` — размер «весь квантуемый вес в Q8_0» (Tier1), `S_min` — «в IQ1_S»
  (Tier15); единица — ГиБ = 2^30 байт;
- допуск попадания в ступень — **±10%**;
- контроль: у Ornith `S_max=36.0`, `S_min=8.5` ГиБ (`quant-ladder/ladder.json`),
  у Mellum `S_max=12.034`, `S_min=3.490` ГиБ — формула с p=2 воспроизводит
  обе лестницы точно;
- размер типа для тензора считается точно по метаданным GGUF: размер = по
  блочной структуре типа (в `gguf-py` — таблица `GGML_QUANT_SIZES`:
  `ceil(n_elements / block_size) * type_size`); тензоры вне квантизации
  (F32-роутеры, нормы, MTP/NextN) входят по своему фактическому размеру.

Набор типов — 14: `q8_0, q6_k, q5_k, q4_k, q3_k, q2_k, iq4_nl, iq4_xs,
iq3_s, iq3_xxs, iq2_xs, iq2_xxs, iq1_m, iq1_s`.

## Формула назначения типов (из Ornith, проверена переносом на Mellum)

### Группы тензоров

Первый совпавший паттерн определяет группу (паттерны из
`quant-ladder/formula.py` источника, универсальны для MoE llama-архитектуры):

| группа | тензоры |
|---|---|
| `attn` | `blk.N.attn_{q,k,v,qkv,output,gate}.weight` + `ssm_{out,alpha,beta}.weight` |
| `exps_gu` | `blk.N.ffn_{gate,up}_exps.weight` |
| `exps_d` | `blk.N.ffn_down_exps.weight` |
| `shexp` | `blk.N.ffn_{gate,up,down}_shexp.weight` |
| `router` | `blk.N.ffn_gate_inp.weight` (F32; ступени 1–8 — вне квантизации (пин), ступени 9–14 — по умолчанию `q8_0` (решение по замерам router-override-report.md), ступень 15 — F32; явный `--override router=...` всегда побеждает дефолт) |
| `embed` | `token_embd.weight` + `output.weight` |

Всё прочее (нормы, `ssm_conv1d`, `ssm_a/dt`) — F32, не квантуется.
MTP/NextN-слой (`<arch>.nextn_predict_layers`) — вне вёдер, его квантуемый
вес квантуется по политике ступени: bf16 (исходный тип, pinned) до T6,
q6_k на T7–11, q4_k на T12–14, T15 — тернарный рецепт (эксперты MTP
PTQ1_0 + остальное Q4_K).

### Вёдра (юниты гранулярности)

- `exps_gu`/`exps_d`: **head** (первые 20% блоков) + **tail**;
- `attn`: **edge** (первый + последний блок) + **mid**;
- `shexp`, `embed` — целиком.

### Порядок деградации (severity)

Типы упорядочены по возрастанию «грубости» (bytes-weighted mean NMSE):
`q8_0 → q6_k → q5_k → q4_k → iq4_nl/iq4_xs → iq3_s → q3_k → iq3_xxs →
q2_k → iq2_xs → iq2_xxs → iq1_m → iq1_s`. Юнит деградирует по этой цепочке
строгими шагами по размеру (типы с равным размером — например q4_k/iq4_nl —
взаимно пропускаются).

### Ограничения-инварианты рецептов

1. **attention не хуже экспертов**: severity-ранг типа attn-юнитов ≤ ранга
   лучшего экспертного юнита;
2. краевые/головные блоки не хуже остальных: `edge ≥ mid`, `head ≥ tail`;
3. у Mellum down-эксперты физически квантируются с fallback (q5_k→q5_1,
   q4_k→q5_0, q3_k→q4_0, всё глубже →iq4_nl) — это свойство llama.cpp для
   части архитектур, при оценке размеров учитывать фактический тип.

### Шаблоны рецептов по тирам (Ornith, отправная точка)

| tier | назначение типов (юниты) |
|---|---|
| 1 | всё q8_0 |
| 2 | exps_gu tail q6_k, остальное q8_0 |
| 3 | exps q6_k, attn/embed q8_0 |
| 4 | exps q5_k, attn q8_0 |
| 5 | exps_gu head q5_k / tail iq4_xs, exps_d q5_k |
| 6 | exps iq4_xs, embed q6_k |
| 7 | exps_gu iq3_s, exps_d iq4_xs, attn q6_k |
| 8 | exps_gu iq3_xxs, exps_d iq3_s, attn q5_k |
| 9 | exps_gu head iq3_s / tail iq2_xs, exps_d iq3_xxs |
| 10 | exps iq2_xs, attn q5_k, embed q4_k |
| 11 | exps_gu iq2_xxs, exps_d head iq2_xs / tail iq2_xxs |
| 12 | exps iq1_m/iq2_xxs, attn iq4_xs |
| 13 | exps_gu iq1_s, exps_d iq2_xxs, attn/embed iq3_s |
| 14 | exps_gu iq1_s, exps_d head iq2_xxs / tail iq1_s |
| 15 | тернарный квант («ternary v2»): exps_gu PTQ1_0, exps_d IQ2_XXS, attn/embed/shexp Q4_K, MTP-слой — эксперты PTQ1_0 + остальное Q4_K (рецепт фиксированный, без подгонки; WHT-фолдинг экспертов базовых блоков выполняется на лету самим llama-quantize — флаги `--fold=<паттерн> --fold-block-size 512`; требует imatrix и специализированную llama.cpp с Prism-типом PTQ1_0, замер 2026-12-25: KLD 0.6707 @ 8.50 ГиБ против 0.8358 @ 8.498 ГиБ у шаблонного) |

Шаблон адаптируется под конкретную модель подгонкой под целевой размер
ступени (±10%): базовый юнит берётся из шаблона, при переливе/недоборе
соседние юниты двигаются по severity-цепочке с соблюдением инвариантов.
Таблицы Δ (стоимости KLD по группам) в `reports/formula.md` (Ornith) и
`reports/formula-mellum.md` (Mellum) — **модельно-специфичны** и в v1 не
используются для новых моделей; там, где нужна оценка KLD без прогона,
использовать их как референсный диапазон.

## imatrix

- Типы `iq2_xxs, iq2_xs, iq3_xxs, iq1_m, iq1_s` (и q2_k по регламенту
  проекта) **требуют imatrix**: без неё квантизация этих tier'ов запрещена —
  скрипт обязан отказаться с внятной ошибкой, а не «пытаться создавать».
- Типы `q8_0 … q4_k, iq4_nl, iq4_xs` можно квантизовать без imatrix.
- imatrix, в которой нет `token_embd.weight`/`output.weight`, работает
  (эти тензоры квантизуются с равномерными весами с предупреждением).

## Замер KLD (единая методика)

```sh
BIN=/Users/vasi.makarov/pr/atomic-llama-cpp-turboquant/build/bin
$BIN/llama-perplexity \
    -m <base-bf16.gguf> --tensor-variants <rules-file> \
    -f /Users/vasi.makarov/pr/dataset/combined_all_micro-light.txt \
    --kl-divergence --kl-divergence-base <base_logits.kld> \
    -ngl 99 2>&1 | tee <log>
```

- **`-c` НЕ задавать** — базовые логиты снимаются с дефолтным контекстом;
  параметры всех прогонов должны совпадать.
- Датасет всегда `/Users/vasi.makarov/pr/dataset/combined_all_micro-light.txt`.
- Базовые логиты: тот же бинарник, `-m <bf16.gguf> -f <датасет>
  --kl-divergence-base <out.kld> -ngl 99` (без `--kl-divergence`).
- Метрика — `kld` (Mean KLD) из summary; парсинг строк — по образцу
  `log_result.py` источника (`Mean KLD : x ± y`, `Mean PPL(Q)`).
- Длинные прогоны — только в background-режиме.

## Скрипты проекта

| Файл | Назначение |
|---|---|
| `mapex2/` | общий модуль: чтение GGUF-метаданных, группы/вёдра, шкала tier, генерация рецепта, эмиссия tensor-type-file / rules |
| `quantize_tier.py` | (1) квантизация модели в квант заданного tier, опциональный `--imatrix`; низкие tier'ы без imatrix запрещены |
| `estimate_tier.py` | (2) оценка размера модели заданного tier по файлу с любым исходным квантом; таблица: финальный размер + распределение по типам и группам |
| `batch_quantize.py` | (3) пакетная квантизация в набор tier'ов (диапазон, опционально KLD), README.md с таблицей и опциональным графиком Size↔KLD |
| `tests/` | тесты формул шкалы и группировки по ladder.json/manifest.json обоих референс-проектов |

### quantize_tier.py

- Вход: исходный GGUF (BF16/F16/F32), tier, опционально `--imatrix`, `--output`.
- Генерирует рецепт tier'а, пишет временный tensor-type-file, запускает
  `llama-quantize --tensor-type-file ... [--imatrix ...]`.
- Если рецепт содержит imatrix-обязательные типы и `--imatrix` не задан —
  ошибка до запуска квантизации.
- Tier 15 — тернарный квант: исходник квантизуется напрямую со встроенным
  fold-on-quantize бинарника — в команду добавляются
  `--fold=<паттерн экспертов базовых блоков> --fold-block-size 512`
  (identity-знаки; если источник уже сфолднут — флаги не добавляются);
  бинарник без поддержки PTQ1_0 (dry-run с типом падает) — предупреждение
  и отказ ступени с ненулевым кодом.

### estimate_tier.py

- Вход: GGUF с **любым** исходным квантом (включая уже квантизованный) +
  целевой tier.
- Размер считается по метаданным (n_elements) и блочным размерам типов —
  исходный квант значения не имеет, деквантизация не нужна.
- Вывод в stdout — таблица: финальный размер, распределение байт по типам
  квантов и по группам тензоров, отклонение от target ступени.

### batch_quantize.py

- Вход: исходный GGUF, диапазон tier'ов (`--from/--to`, по умолчанию все 15),
  опционально `--imatrix`, `--kld` (путь к base_logits.kld + датасет).
- Результат — папка: по файлу на tier `<имя>-TierN.gguf`, `README.md` с
  таблицей (tier, размер, KLD если измерялся), опционально график
  Size↔KLD (точки подписаны tier'ом, соединены линией). Ось X графика —
  размер файла без тензоров MTP/NextN-слоёв (оценка VRAM): вычитается
  фактический размер MTP-тензоров каждого файла по его GGUF-метаданным
  (`mtp_bytes`) — у mAPEX2-ступеней тип MTP задаёт политика ступени
  (bf16 до T6, q6_k с T7, q4_k с T12), у std-квантов
  llama.cpp квантуется вместе с моделью; графа «размер, ГиБ» в README
  показывает фактический размер файла (для скачивания).
- Флаг `--std-quants` (`--std-quants Q8_0,Q4_K_M`; без значений — дефолтный
  спектр Q8_0 … IQ1_M) — дополнительно к ступеням стандартные кванты
  llama.cpp прямым `llama-quantize` без рецепта mapex2: файлы
  `<имя>-<КВАНТ>.gguf`, те же KLD-прогоны (ключи kld.json — имена квантов),
  вторая (красная) серия на графике и отдельная таблица в README.
- README.md целится в загрузку папки на HuggingFace: картинка вставляется
  относительной ссылкой `![...](файл.png)` в корне папки — тогда HF-карточка
  рендерит её сразу.
- Взаимодействие с HF (download/upload) будет добавлено позже — отдельным
  заданием, при проектировании оставить место (функции-заглушки не нужны,
  просто не смешивать с логикой квантизации).

## Соглашения

- Python 3, без тяжёлых зависимостей: stdlib + `gguf` (gguf-py, ради
  `GGML_QUANT_SIZES` и чтения метаданных) + `matplotlib` только для графика
  в batch-скрипте.
- Сообщения CLI и докстринги — на русском, в стиле референс-проектов.
- Существующие файлы референс-проектов и atomic-llama-cpp-turboquant —
  только чтение.
- Единица «ГиБ» везде = 2^30 байт.
