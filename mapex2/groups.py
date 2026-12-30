"""Классификация тензоров по группам и юнитам-вёдрам.

Группы (первый совпавший паттерн определяет группу; схема имён универсальна
для MoE-моделей llama-архитектуры, qwen3-moe-подобных):

  attn    — attention+SSM-проекции (q/k/v/qkv/output/gate, ssm_out/alpha/beta)
  exps_gu — gate/up экспертов (самая тяжёлая часть MoE)
  exps_d  — down экспертов
  shexp   — shared expert
  router  — роутер ffn_gate_inp (F32; по умолчанию вне квантизации, тип
            задаётся явно: --override router=bf16/q8_0)
  embed   — token embedding + lm_head (в рецептах всегда одним типом)

Роутер выделяет вёдра из F32-тензоров ffn_gate_inp: по умолчанию он
остаётся в исходном типе (шаблон не назначает ему тип), квантизация — только
явным переопределением (--override router=bf16/q8_0). Всё прочее (нормы,
ssm_conv1d, ssm_a/dt) — F32, не квантуется, вне модели.

MTP/NextN-слой (число слоёв — ``<arch>.nextn_predict_layers``)
тоже вне вёдер: его квантуемый вес квантуется по политике ступени
(mapex2/recipes.py, MTP_POLICY_TYPES): bf16 (исходный тип, pinned) до T6,
q6_k с T7, q4_k с T12, тир 15 — тернарный рецепт.

Внутри групп выделены юниты-вёдра (гранулярность рецепта):
  exps_gu / exps_d — head (первые 20% блоков) + tail;
  attn             — edge (первый+последний блок) + mid;
  shexp, embed     — целиком.

Порядок деградации (severity-цепочка типов): q8_0 → q6_k → q5_k → q4_k →
iq4_nl/iq4_xs → iq3_s → q3_k → iq3_xxs → q2_k → iq2_xs → iq2_xxs → iq1_m →
iq1_s (iq4_nl/iq4_xs — один уровень; шаг принимается только при строгом
уменьшении размера).
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .gguf_meta import GgufModel, TensorInfo

# Первый совпавший паттерн определяет группу (копия quant-ladder/formula.py).
GROUP_PATTERNS = [
    ("attn",    re.compile(r"blk\.(\d+)\.(?:attn_(?:q|k|v|qkv|output|gate)|ssm_(?:out|alpha|beta))\.weight$")),
    ("exps_gu", re.compile(r"blk\.(\d+)\.ffn_(?:gate|up)_exps\.weight$")),
    ("exps_d",  re.compile(r"blk\.(\d+)\.ffn_down_exps\.weight$")),
    ("shexp",   re.compile(r"blk\.(\d+)\.ffn_(?:gate|up|down)_shexp\.weight$")),
    ("router",  re.compile(r"blk\.(\d+)\.ffn_gate_inp\.weight$")),
    ("embed",   re.compile(r"(?:token_embd|output)\.weight$")),
]
GROUP_ORDER = ("attn", "exps_gu", "exps_d", "shexp", "router", "embed")

BUCKET_HEAD_FRAC = 0.2   # голова экспертов: первые 20% блоков (40 -> 8)
MIN_SPLIT_BLOCKS = 4     # группы меньше 4 блоков не делятся на вёдра

# Severity-цепочка: порядок worsening качества/размера. Ранги совпадают с
# индексами; iq4_nl и iq4_xs — один ранг (равная severity).
SEVERITY_CHAIN = [
    "q8_0", "q6_k", "q5_k", "q4_k", "iq4_nl", "iq4_xs", "iq3_s", "q3_k",
    "iq3_xxs", "q2_k", "iq2_xs", "iq2_xxs", "iq1_m", "iq1_s",
]
SEVERITY_RANK = {
    # bf16 — только как явный тип роутера (--override router=bf16), выше q8_0
    "bf16": -1,
    "q8_0": 0, "q6_k": 1, "q5_k": 2, "q4_k": 3, "iq4_nl": 3, "iq4_xs": 3,
    "iq3_s": 4, "q3_k": 5, "iq3_xxs": 6, "q2_k": 7, "iq2_xs": 8,
    "iq2_xxs": 9, "iq1_m": 10, "iq1_s": 11,
}

# Ключи вёдер (в порядке деградации: сначала «хвост», голова/край держатся
# дольше — так устроены все победители ступеней).
DEGRADE_PRIORITY = [
    "exps_gu:tail", "exps_d:tail", "embed", "shexp", "attn:mid",
    "exps_gu:head", "exps_d:head", "attn:edge",
    "exps_gu", "exps_d", "attn",  # варианты без сплита на вёдра
]

# Пары «дорогой юнит — дешёвый юнит» с инвариантом «дорогой не хуже дешёвого»
# (ранг типа дорогого <= рангу дешёвого):
#   attention не хуже экспертов (AGENTS.md); edge >= mid; head >= tail.
INVARIANT_PAIRS = [
    ("attn:edge", "attn:mid"),
    ("exps_gu:head", "exps_gu:tail"),
    ("exps_d:head", "exps_d:tail"),
]

EXPERT_BUCKETS = ("exps_gu:head", "exps_gu:tail", "exps_gu",
                  "exps_d:head", "exps_d:tail", "exps_d")
ATTN_BUCKETS = ("attn:edge", "attn:mid", "attn")


def group_of(name: str) -> Optional[str]:
    for g, rx in GROUP_PATTERNS:
        if rx.fullmatch(name):
            return g
    return None


@dataclass
class Bucket:
    key: str
    group: str
    tensors: List[TensorInfo] = field(default_factory=list)

    @property
    def blocks(self) -> List[int]:
        return sorted({t.block for t in self.tensors if t.block is not None})


@dataclass
class Classification:
    model: GgufModel
    buckets: Dict[str, Bucket]          # ключ вёдра -> Bucket
    fixed: List[TensorInfo]             # вне вёдер (F32, MTP, вне групп)

    @property
    def quantized_tensors(self) -> List[TensorInfo]:
        return [t for b in self.buckets.values() for t in b.tensors]


def classify(model: GgufModel) -> Classification:
    """Группирует квантуемые тензоры модели по вёдрам."""
    mtp = model.mtp_blocks
    members: Dict[str, List[TensorInfo]] = {g: [] for g in GROUP_ORDER}
    fixed: List[TensorInfo] = []
    for t in model.tensors:
        if t.block in mtp or not t.quantizable and group_of(t.name) != "router":
            fixed.append(t)
            continue
        g = group_of(t.name)
        if g is None:
            fixed.append(t)
        else:
            members[g].append(t)

    n_base = model.base_block_count
    head_n = max(1, round(n_base * BUCKET_HEAD_FRAC)) if n_base else 0

    buckets: Dict[str, Bucket] = {}

    def add(key: str, group: str, tensors: List[TensorInfo]) -> None:
        if tensors:
            buckets[key] = Bucket(key=key, group=group, tensors=list(tensors))

    for g in ("exps_gu", "exps_d"):
        mem = members[g]
        blocks = sorted({t.block for t in mem if t.block is not None})
        if len(blocks) >= MIN_SPLIT_BLOCKS:
            hset = set(blocks[:head_n])
            add("%s:head" % g, g, [t for t in mem if t.block in hset])
            add("%s:tail" % g, g, [t for t in mem if t.block not in hset])
        else:
            add(g, g, mem)

    attn = members["attn"]
    attn_blocks = sorted({t.block for t in attn if t.block is not None})
    if len(attn_blocks) >= MIN_SPLIT_BLOCKS:
        eset = {attn_blocks[0], attn_blocks[-1]}
        add("attn:edge", "attn", [t for t in attn if t.block in eset])
        add("attn:mid", "attn", [t for t in attn if t.block not in eset])
    else:
        add("attn", "attn", attn)

    add("shexp", "shexp", members["shexp"])
    add("router", "router", members["router"])
    add("embed", "embed", members["embed"])

    bucket_names = {t.name for b in buckets.values() for t in b.tensors}
    fixed = [t for t in fixed if t.name not in bucket_names]

    return Classification(model=model, buckets=buckets, fixed=fixed)
