"""Физические типы квантизации: fallback llama-quantize для части архитектур.

У части архитектур (Mellum) супер-блочные k-кванты физически не ложатся на
тензоры ``ffn_down_exps`` — llama-quantize молча кладёт запрошенный тип как
другой (fallback). Таблица снята с variants-store Mellum
(``formula-mellum.md`` §2, по ``mix/stats/<type>.jsonl``, поле ``type``):

    ============  =========
    запрошено     фактически
    ============  =========
    q8_0          q8_0
    q6_k          q8_0
    q5_k          q5_1
    q4_k          q5_0
    q3_k          q4_0
    q2_k          q4_0
    все iq*       iq4_nl
    ============  =========

Оценка размера обязана считать физический тип: запрошенный q5_k на down
в итоговом файле весит как q5_1 и т.д. Без fallback оценка занижает размер
ступеней с k-квантами на down-экспертах (у Mellum — до ~10% группы).
"""
import re
from typing import Optional

DOWN_EXPS_RE = re.compile(r"blk\.\d+\.ffn_down_exps\.weight$")

# Mellum (arch "mellum"): fallback только на ffn_down_exps.
MELLUM_DOWN_FALLBACK = {
    "q6_k": "q8_0",
    "q5_k": "q5_1",
    "q4_k": "q5_0",
    "q3_k": "q4_0",
    "q2_k": "q4_0",
}

# Все i-кванты на down у Mellum физически дают iq4_nl (в т.ч. iq4_xs).
IQ_FALLBACK_TYPE = "iq4_nl"

# arch -> таблица fallback'а (None — архитектура квантуется без fallback).
ARCH_DOWN_FALLBACK = {
    "mellum": MELLUM_DOWN_FALLBACK,
}


def physical_type(arch: str, tensor_name: str, ggml_type: str) -> str:
    """Физический тип тензора: запрошенный ggml_type с учётом fallback'а
    llama-quantize для данной архитектуры (без fallback — как запрошен)."""
    table = ARCH_DOWN_FALLBACK.get(arch)
    if table is None or not DOWN_EXPS_RE.fullmatch(tensor_name):
        return ggml_type
    if ggml_type in table:
        return table[ggml_type]
    if ggml_type.startswith("iq"):
        return IQ_FALLBACK_TYPE
    return ggml_type


def tensor_bytes(arch: str, name: str, n_elements: int,
                 ggml_type: str) -> int:
    """Размер тензора n_elements в запрошенном типе с учётом fallback'а."""
    from .gguf_meta import quant_bytes
    return quant_bytes(n_elements, physical_type(arch, name, ggml_type))


def has_fallback(arch: str) -> bool:
    """Квантуется ли архитектура с fallback'ом (для предупреждений CLI)."""
    return arch in ARCH_DOWN_FALLBACK
