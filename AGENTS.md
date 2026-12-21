# mAPEX2-quant — рецепт ступени лестницы mix-квантов по метаданным GGUF

## Цель

Общий python-пакет `mapex2/` с CLI `python3 -m mapex2 <model.gguf> --tier N
[--breakdown]`: по метаданным GGUF-файла (без деквантизации) пакет выдаёт
рецепт ступени N 15-ступенчатой лестницы per-tensor mix-квантов и оценку её
размера. Источник методики — проекты Ornith-1.5-35B-A3B и Mellum2-12B-A2.5B
(`quant-ladder/formula.py`, `quant-ladder/reports/formula.md`), только чтение.

## Файлы

| Путь | Что это |
|---|---|
| `mapex2/gguf_meta.py` | чтение метаданных GGUF через пакет `gguf` (тензор: имя, n_elements, исходный тип, фактический размер); размеры типов по блочной структуре `GGML_QUANT_SIZES`: `ceil(n_elements/block_size)*type_size` |
| `mapex2/groups.py` | паттерны групп (копия `GROUP_PATTERNS` из Ornith `quant-ladder/formula.py`, первый fullmatch выигрывает), вёдра, severity-цепочка |
| `mapex2/tiers.py` | шкала 15 ступеней, расчёт S_min/S_max по метаданным |
| `mapex2/recipes.py` | шаблоны tier'ов, подгонка под target, эмиссия recipe JSON / tensor-type-file / rules-файла |
| `mapex2/__main__.py` | CLI |
| `tests/test_mapex2.py` | тесты (baseline: 0 passed — в репозитории тестов не было) |

## Классификация тензоров

Группы (первый совпавший паттерн определяет группу):

| группа | тензоры |
|---|---|
| `attn` | `attn_q/k/v/qkv/output/gate` + `ssm_out/alpha/beta` |
| `exps_gu` | `ffn_(gate\|up)_exps` |
| `exps_d` | `ffn_down_exps` |
| `shexp` | `ffn_(gate\|up\|down)_shexp` |
| `embed` | `token_embd` + `output` (в рецептах всегда одним типом) |

Роутер, нормы, `ssm_conv1d`, `ssm_a/dt` — F32, не квантуется (вне модели).
MTP/NextN-слой — из `<arch>.nextn_predict_layers`; его блоки вне квантизации.

Вёдра (юниты рецепта): exps head = первые 20% блоков + tail; attn edge =
первый + последний блок + mid; shexp/embed целиком. Группы меньше 4 блоков
не делятся.

## Шкала ступеней

    target_i = S_min + (S_max − S_min) · ((15 − i) / 14)²    (ГиБ = 2^30, ±10%)

S_max — весь квантуемый вес в q8_0, S_min — в iq1_s (по блочной структуре
типов из метаданных; можно переопределить `--min-bytes`/`--max-bytes` — так
воспроизводятся ladder.json моделей). Формула совпадает с
`quant-ladder/ladder.json` обеих моделей байт в байт.

## Шаблоны рецептов по тирам

Стартовая раскладка вёдер для каждой ступени (не указанные вёдра — q8_0).
Ключи: `gu_head/gu_tail`, `d_head/d_tail` (голова/хвост экспертов),
`attn_edge/attn_mid`, `shexp`, `embed`.

| tier | gu_head | gu_tail | d_head | d_tail | attn_edge | attn_mid | shexp | embed |
|---|---|---|---|---|---|---|---|---|
| 1  | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 |
| 2  | q8_0 | q6_k | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 |
| 3  | q6_k | q6_k | q6_k | q6_k | q8_0 | q8_0 | q8_0 | q8_0 |
| 4  | q5_k | q5_k | q5_k | q5_k | q8_0 | q8_0 | q8_0 | q8_0 |
| 5  | q5_k | iq4_xs | q5_k | q5_k | q8_0 | q8_0 | q8_0 | q8_0 |
| 6  | iq4_xs | iq4_xs | iq4_xs | iq4_xs | q8_0 | q8_0 | q8_0 | q6_k |
| 7  | iq3_s | iq3_s | iq4_xs | iq4_xs | q6_k | q6_k | q8_0 | q8_0 |
| 8  | iq3_xxs | iq3_xxs | iq3_s | iq3_s | q5_k | q5_k | q8_0 | q8_0 |
| 9  | iq3_s | iq2_xs | iq3_xxs | iq3_xxs | q5_k | q5_k | q8_0 | q8_0 |
| 10 | iq2_xs | iq2_xs | iq2_xs | iq2_xs | q5_k | q5_k | q8_0 | q4_k |
| 11 | iq2_xxs | iq2_xxs | iq2_xs | iq2_xxs | q5_k | q5_k | q8_0 | q4_k |
| 12 | iq2_xxs | iq1_m | iq2_xxs | iq2_xxs | iq4_xs | iq4_xs | q8_0 | q4_k |
| 13 | iq1_s | iq1_s | iq2_xxs | iq2_xxs | iq3_s | iq3_s | q8_0 | iq3_s |
| 14 | iq1_s | iq1_s | iq2_xxs | iq1_s | iq3_s | iq3_s | q8_0 | iq3_s |
| 15 | iq1_s | iq1_s | iq1_s | iq1_s | iq1_s | iq1_s | iq3_s | iq1_s |

Шаблоны соответствуют победителям ступеней Ornith (см.
`quant-ladder/reports/formula.md`, §4) и порядку их деградации.

## Подгонка под target

Стартовый размер шаблона подгоняется под цель деградацией вёдер по
severity-цепочке `q8_0 → q6_k → q5_k → q4_k → iq4_nl/iq4_xs → iq3_s → q3_k →
iq3_xxs → q2_k → iq2_xs → iq2_xxs → iq1_m → iq1_s` строгими шагами по размеру
(шаги с равными байтами пропускаются, например q4_k→iq4_nl). Инварианты:

1. attention не хуже экспертов: severity-ранг типа attn-юнитов ≤ рангу
   лучшего экспертного юнита (AGENTS.md Ornith);
2. edge ≥ mid, head ≥ tail: краевые/головные блоки не хуже остальных
   (позиционная чувствительность, `cal-l-*`/`cal-t-*`).

Из шагов, не перелетающих ниже цели, берётся самый экономный по байтам (при
равенстве — в порядке деградации: сначала хвост, голова/край держатся дольше);
иначе — шаг с минимальным недолётом.

## Эмиссия

- recipe JSON — вся раскладка с размерами (для отладки и скриптов 1–3);
- tensor-type-file — строки `tensor_name=ggml_type` для
  `llama-quantize --tensor-type-file`;
- rules-файл — строки `паттерн gguf-файл` для
  `llama-perplexity --tensor-variants`; первый совпавший паттерн выигрывает,
  поэтому head/edge-паттерны идут перед tail/mid.

## Ограничения (v1)

- Таблицы Δ и предсказание KLD — вне пакета (модельно-специфичны).
- Запуск llama-quantize/llama-perplexity и скрипты quantize_tier.py /
  estimate_tier.py / batch_quantize.py — отдельные задачи.
- Оценка размера — идеальная блочная упаковка; фактический размер после
  llama-quantize совпадает с ней в допуске 1% (проверено на Ornith store по
  всем 14 типам).
