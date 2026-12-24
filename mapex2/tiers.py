"""Шкала 15 ступеней лестницы.

Целевой размер ступени i (1..15):

    target_i = S_min + (S_max − S_min) · ((15 − i) / 14) ** p

где S_max — размер «весь квантуемый вес в q8_0», S_min — «в iq1_s» (считаются
по метаданным GGUF без деквантизации; можно задать явно — например, снять с
ladder.json модели), p = 2.0, ГиБ = 2**30. Допуск ступени ±10%.

Так считаются target_bytes в quant-ladder/ladder.json обеих моделей:
endpoints (min_bytes/max_bytes) — измеренные размеры «всё в iq1_s» и «всё в
q8_0», target_bytes = round(...).
"""
from typing import List, Optional, Tuple

from .fallback import tensor_bytes
from .gguf_meta import GgufModel
from .groups import Classification

GB = 2 ** 30
N_TIERS = 15
DEFAULT_POWER = 2.0
DEFAULT_TOLERANCE = 0.1

MAX_TYPE = "q8_0"
MIN_TYPE = "iq1_s"

# Ступень-исключение: тернарный квант («ternary v2», Prism PTQ1_0 — см.
# recipes.ternary_recipe). Проверен измерениями 2026-12-25 (KLD 0.6707 против
# 0.8358 у шаблонного Tier 15 при том же размере ~8.50 ГиБ).
TERNARY_TIER = N_TIERS


def target_bytes(tier: int, min_bytes: int, max_bytes: int,
                 power: float = DEFAULT_POWER) -> int:
    """Целевой размер ступени tier (1..15) в байтах."""
    if not 1 <= tier <= N_TIERS:
        raise ValueError("tier должен быть 1..%d, получен %d" % (N_TIERS, tier))
    span = max_bytes - min_bytes
    return round(min_bytes + span * ((N_TIERS - tier) / (N_TIERS - 1)) ** power)


def ladder_targets(min_bytes: int, max_bytes: int,
                   power: float = DEFAULT_POWER) -> List[int]:
    """Целевые размеры всех 15 ступеней, байты (индекс = tier−1)."""
    return [target_bytes(i, min_bytes, max_bytes, power)
            for i in range(1, N_TIERS + 1)]


def model_type_bytes(model: GgufModel, ggml_type: str,
                     cls: Optional[Classification] = None) -> int:
    """Размер «вся модель в типе ggml_type»: квантуемый вес — по блочной
    структуре типа, F32/MTP/прочее — исходный размер в файле."""
    if cls is None:
        from .groups import classify
        cls = classify(model)
    mtp = model.mtp_blocks
    total = 0
    for t in model.tensors:
        if t.block in mtp or not t.quantizable:
            total += t.n_bytes
        else:
            # размер в целевом типе с учётом fallback'а llama-quantize
            total += tensor_bytes(model.arch, t.name, t.n_elements, ggml_type)
    return total


def compute_anchors(model: GgufModel,
                    cls: Optional[Classification] = None) -> Tuple[int, int]:
    """(S_min, S_max) по метаданным: вся модель в iq1_s / в q8_0."""
    return (model_type_bytes(model, MIN_TYPE, cls),
            model_type_bytes(model, MAX_TYPE, cls))


def tier_table(min_bytes: int, max_bytes: int,
               power: float = DEFAULT_POWER) -> List[dict]:
    """Строки таблицы 15 ступеней: tier, target_bytes, target_gb, шаг."""
    rows = []
    targets = ladder_targets(min_bytes, max_bytes, power)
    prev = None
    for i, tb in enumerate(targets, start=1):
        rows.append({
            "tier": i,
            "target_bytes": tb,
            "target_gb": tb / GB,
            "step_gb": ((prev - tb) / GB) if prev is not None else 0.0,
        })
        prev = tb
    return rows


def anchors_from_ladder(path: str) -> Tuple[int, int]:
    """(min_bytes, max_bytes) из ladder.json модели (поля target_bytes краёв)."""
    import json
    with open(path) as f:
        doc = json.load(f)
    tiers = doc["tiers"]
    return int(tiers[-1]["target_bytes"]), int(tiers[0]["target_bytes"])
