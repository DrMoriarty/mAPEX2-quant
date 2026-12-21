"""Генерация рецепта ступени: шаблоны по тирам, подгонка под цель, эмиссия.

Рецепт — тип каждого юнита-вёдра (см. groups.py). Стартовая раскладка берётся
из шаблона ступени (AGENTS.md, «Шаблоны рецептов по тирам»), затем подгоняется
под целевой размер ступени деградацией вёдер по severity-цепочке строгими
шагами по размеру с инвариантами:

  attention ≥ эксперты   (ранг типа attn-юнитов <= рангу лучшего экспертного);
  edge ≥ mid, head ≥ tail (краевые/головные блоки не хуже остальных).

Оценка размера рецепта — по блочной структуре типов GGML_QUANT_SIZES, без
деквантизации и без запуска llama-quantize.

Эмиссия: recipe JSON, tensor-type-file для `llama-quantize --tensor-type-file`
(строки ``tensor_name=ggml_type``) и rules-файл для
`llama-perplexity --tensor-variants` (строки ``паттерн gguf-файл``; первый
совпавший паттерн выигрывает — более специфичные head/edge идут первыми).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .fallback import tensor_bytes
from .gguf_meta import GgufModel, quant_bytes
from .groups import (ATTN_BUCKETS, Classification, DEGRADE_PRIORITY,
                     EXPERT_BUCKETS, INVARIANT_PAIRS, SEVERITY_CHAIN,
                     SEVERITY_RANK, classify)
from .tiers import DEFAULT_TOLERANCE, GB, N_TIERS, target_bytes

MAX_TYPE = "q8_0"
MIN_TYPE = "iq1_s"

# Тело паттерна группы для rules-файла (копия GROUP_RULE_BODY formula.py).
GROUP_RULE_BODY = {
    "attn":    r"(?:attn_(?:q|k|v|qkv|output|gate)|ssm_(?:out|alpha|beta))\.weight",
    "exps_gu": r"ffn_(?:gate|up)_exps\.weight",
    "exps_d":  r"ffn_down_exps\.weight",
    "shexp":   r"ffn_(?:gate|up|down)_shexp\.weight",
    "embed":   r"(?:token_embd|output)\.weight",
}

# Шаблоны рецептов по тирам (AGENTS.md, «Шаблоны рецептов по тирам»):
# стартовая раскладка вёдер для каждой ступени. Не указанные вёдра — q8_0.
# Ключи: attn_edge/attn_mid, gu_head/gu_tail, d_head/d_tail, shexp, embed.
TIER_TEMPLATES = {
    1:  {},
    2:  {"gu_tail": "q6_k"},
    3:  {"gu_head": "q6_k", "gu_tail": "q6_k",
         "d_head": "q6_k", "d_tail": "q6_k"},
    4:  {"gu_head": "q5_k", "gu_tail": "q5_k",
         "d_head": "q5_k", "d_tail": "q5_k"},
    5:  {"gu_head": "q5_k", "gu_tail": "iq4_xs",
         "d_head": "q5_k", "d_tail": "q5_k"},
    6:  {"gu_head": "iq4_xs", "gu_tail": "iq4_xs",
         "d_head": "iq4_xs", "d_tail": "iq4_xs", "embed": "q6_k"},
    7:  {"gu_head": "iq3_s", "gu_tail": "iq3_s",
         "d_head": "iq4_xs", "d_tail": "iq4_xs",
         "attn_edge": "q6_k", "attn_mid": "q6_k"},
    8:  {"gu_head": "iq3_xxs", "gu_tail": "iq3_xxs",
         "d_head": "iq3_s", "d_tail": "iq3_s",
         "attn_edge": "q5_k", "attn_mid": "q5_k"},
    9:  {"gu_head": "iq3_s", "gu_tail": "iq2_xs",
         "d_head": "iq3_xxs", "d_tail": "iq3_xxs",
         "attn_edge": "q5_k", "attn_mid": "q5_k"},
    10: {"gu_head": "iq2_xs", "gu_tail": "iq2_xs",
         "d_head": "iq2_xs", "d_tail": "iq2_xs",
         "attn_edge": "q5_k", "attn_mid": "q5_k", "embed": "q4_k"},
    11: {"gu_head": "iq2_xxs", "gu_tail": "iq2_xxs",
         "d_head": "iq2_xs", "d_tail": "iq2_xxs",
         "attn_edge": "q5_k", "attn_mid": "q5_k", "embed": "q4_k"},
    12: {"gu_head": "iq2_xxs", "gu_tail": "iq1_m",
         "d_head": "iq2_xxs", "d_tail": "iq2_xxs",
         "attn_edge": "iq4_xs", "attn_mid": "iq4_xs", "embed": "q4_k"},
    13: {"gu_head": "iq1_s", "gu_tail": "iq1_s",
         "d_head": "iq2_xxs", "d_tail": "iq2_xxs",
         "attn_edge": "iq3_s", "attn_mid": "iq3_s", "embed": "iq3_s"},
    14: {"gu_head": "iq1_s", "gu_tail": "iq1_s",
         "d_head": "iq2_xxs", "d_tail": "iq1_s",
         "attn_edge": "iq3_s", "attn_mid": "iq3_s", "embed": "iq3_s"},
    15: {"gu_head": "iq1_s", "gu_tail": "iq1_s",
         "d_head": "iq1_s", "d_tail": "iq1_s",
         "attn_edge": "iq1_s", "attn_mid": "iq1_s",
         "shexp": "iq3_s", "embed": "iq1_s"},
}

# Ключ шаблона -> ключ вёдра (для нераспанованных групп шаблон тот же).
_TEMPLATE_KEY_OF_BUCKET = {
    "attn:edge": "attn_edge", "attn:mid": "attn_mid", "attn": "attn_mid",
    "exps_gu:head": "gu_head", "exps_gu:tail": "gu_tail", "exps_gu": "gu_tail",
    "exps_d:head": "d_head", "exps_d:tail": "d_tail", "exps_d": "d_tail",
    "shexp": "shexp", "embed": "embed",
}


@dataclass
class Recipe:
    tier: Optional[int]
    min_bytes: int                      # S_min: вся модель в iq1_s
    max_bytes: int                      # S_max: вся модель в q8_0
    target: int                         # целевой размер ступени, байты
    assignment: Dict[str, str]          # ключ вёдра -> ggml-тип
    unit_bytes: Dict[str, int]          # ключ вёдра -> байты в назначенном типе
    fixed_bytes: int                    # F32/MTP/вне групп — постоянная часть
    estimated_bytes: int
    buckets: Dict[str, List[str]] = field(default_factory=list)  # key->имена

    @property
    def estimated_gb(self) -> float:
        return self.estimated_bytes / GB

    @property
    def target_gb(self) -> float:
        return self.target / GB

    @property
    def delta_pct(self) -> float:
        return (self.estimated_bytes - self.target) / self.target * 100.0


def unit_type_bytes(cls: Classification, key: str, ggml_type: str) -> int:
    """Байты вёдра key в типе ggml_type (по блочной структуре типа, с учётом
    fallback'а llama-quantize — см. mapex2/fallback.py)."""
    arch = cls.model.arch
    return sum(tensor_bytes(arch, t.name, t.n_elements, ggml_type)
               for t in cls.buckets[key].tensors)


def unit_menus(cls: Classification) -> Dict[str, Dict[str, int]]:
    """Вёдро -> {тип: байты} для всех типов severity-цепочки."""
    menus = {}
    for key, bucket in cls.buckets.items():
        menus[key] = {ty: unit_type_bytes(cls, key, ty)
                      for ty in SEVERITY_CHAIN}
    return menus


def degradation_chain(menu: Dict[str, int]) -> List[str]:
    """Меню деградации вёдра: типы по severity, только шаги со СТРОГИМ
    уменьшением размера (равные байты — например q4_k/iq4_nl — взаимно
    пропускаются, остаётся идущий раньше по цепочке)."""
    chain = []
    for ty in SEVERITY_CHAIN:
        if not chain:
            chain.append(ty)
            continue
        if menu[ty] < menu[chain[-1]]:
            chain.append(ty)
    return chain


def _rank(ty: str) -> int:
    return SEVERITY_RANK[ty]


def _invariants_ok(assignment: Dict[str, str]) -> bool:
    """Инварианты: attention не хуже лучшего экспертного юнита; edge>=mid,
    head>=tail. Проверяется по полной раскладке (ранги типов)."""
    expert_rank = min((_rank(assignment[k]) for k in assignment
                       if k in EXPERT_BUCKETS), default=None)
    for key, ty in assignment.items():
        if key in ATTN_BUCKETS and expert_rank is not None:
            if _rank(ty) > expert_rank:
                return False
    for hi, lo in INVARIANT_PAIRS:
        if hi in assignment and lo in assignment:
            if _rank(assignment[hi]) > _rank(assignment[lo]):
                return False
    return True


def template_assignment(tier: int, keys: List[str]) -> Dict[str, str]:
    """Стартовая раскладка вёдер по шаблону ступени."""
    tmpl = TIER_TEMPLATES[tier]
    out = {}
    for key in keys:
        tkey = _TEMPLATE_KEY_OF_BUCKET[key]
        out[key] = tmpl.get(tkey, MAX_TYPE)
    return out


def fit_recipe(model: GgufModel, min_bytes: int, max_bytes: int,
               tier: Optional[int] = None,
               size_bytes: Optional[int] = None,
               cls: Optional[Classification] = None) -> Recipe:
    """Рецепт ступени: шаблон -> подгонка под target по severity-цепочке.

    target = target_bytes(tier) при заданном tier, иначе size_bytes (байты).
    Деградация: пока размер выше цели, выбирается легальный (сохранный
    инварианты) шаг по severity-цепочке одного вёдра со строгим изменением
    размера; из шагов, не перелетающих ниже цели, берётся самый экономный по
    байтам (при равенстве — по порядку деградации хвост→голова), иначе шаг с
    минимальным недолётом. Если шаблон уже ниже цели более чем на допуск —
    обратные шаги (утяжеление) тем же правилом. Допуск ±10% (DEFAULT_TOLERANCE).
    """
    if cls is None:
        cls = classify(model)
    if tier is not None:
        tgt = target_bytes(tier, min_bytes, max_bytes)
    elif size_bytes is not None:
        tgt = int(size_bytes)
    else:
        raise ValueError("нужен tier или size_bytes")

    menus = unit_menus(cls)
    chains = {key: degradation_chain(menus[key]) for key in cls.buckets}
    keys = [k for k in DEGRADE_PRIORITY if k in cls.buckets]
    keys += [k for k in cls.buckets if k not in keys]

    if tier is not None:
        assignment = template_assignment(tier, cls.buckets)
    else:
        assignment = {k: MAX_TYPE for k in cls.buckets}
    # Шаблонный тип может отсутствовать в цепочке деградации: равнобайтные
    # дубли (q4_k/iq4_nl) и типы глубже физического пола fallback'а (например
    # iq1_s на down у Mellum физически лежит как iq4_nl). Запрошенный тип
    # сохраняется (его физические байты уже в меню), позиция в цепочке
    # определяется по байтам — ближайшая позиция пола.
    def chain_pos(key: str, ty: str) -> int:
        chain = chains[key]
        if ty in chain:
            return chain.index(ty)
        b = menus[key][ty]
        return min(range(len(chain)),
                   key=lambda i: (abs(menus[key][chain[i]] - b), -i))
    if not _invariants_ok(assignment):
        raise ValueError("шаблон ступени нарушает инварианты")

    fixed_bytes = sum(t.n_bytes for t in cls.fixed)

    def unit_bytes(key: str) -> int:
        return menus[key][assignment[key]]

    def total_size() -> int:
        return fixed_bytes + sum(unit_bytes(k) for k in assignment)

    pos = {k: chain_pos(k, assignment[k]) for k in assignment}
    size = total_size()
    priority = {k: i for i, k in enumerate(keys)}
    low_bar = round(tgt * (1.0 - DEFAULT_TOLERANCE))

    seen = {frozenset(assignment.items())}
    while size > tgt or size < low_bar:
        downgrade = size > tgt
        feasible = None      # min по ключу: max эффект, tie — порядок деградации
        overshoot = None     # шаг с минимальным вылетом за границу
        for key in keys:
            step_pos = pos[key] + 1 if downgrade else pos[key] - 1
            if not 0 <= step_pos < len(chains[key]):
                continue
            cand = chains[key][step_pos]
            trial = dict(assignment)
            trial[key] = cand
            if not _invariants_ok(trial):
                continue
            new_size = size - unit_bytes(key) + menus[key][cand]
            if downgrade:
                ok_step, cand_key = new_size >= tgt, (-(size - new_size), -priority[key])
            else:
                ok_step, cand_key = new_size <= low_bar, (-new_size, -priority[key])
            cand_key = cand_key + (key, cand, new_size)
            if ok_step:
                if feasible is None or cand_key[:2] < feasible[:2]:
                    feasible = cand_key
            elif overshoot is None or cand_key[:2] < overshoot[:2]:
                overshoot = cand_key
        step = feasible if feasible is not None else overshoot
        if step is None:
            break  # дальше по цепочкам идти некуда
        _, _, key, cand, new_size = step
        assignment[key] = cand
        pos[key] = pos[key] + 1 if downgrade else pos[key] - 1
        size = new_size
        state = frozenset(assignment.items())
        if state in seen:
            break  # защита от осцилляции downgrade/upgrade
        seen.add(state)

    unit_bytes_map = {k: menus[k][assignment[k]] for k in assignment}
    buckets = {k: [t.name for t in cls.buckets[k].tensors]
               for k in cls.buckets}
    return Recipe(tier=tier, min_bytes=min_bytes, max_bytes=max_bytes,
                  target=tgt, assignment=assignment,
                  unit_bytes=unit_bytes_map, fixed_bytes=fixed_bytes,
                  estimated_bytes=size, buckets=buckets)


def build_all_tiers(model: GgufModel, min_bytes: int, max_bytes: int,
                    cls: Optional[Classification] = None) -> List[Recipe]:
    """Рецепты всех 15 ступеней (для таблицы CLI)."""
    return [fit_recipe(model, min_bytes, max_bytes, tier=i, cls=cls)
            for i in range(1, N_TIERS + 1)]


# --------------------------------------------------------------- эмиссия ----

def recipe_to_dict(recipe: Recipe) -> dict:
    """Recipe JSON (для отладки и запуска скриптов 1–3)."""
    return {
        "tier": recipe.tier,
        "target_bytes": recipe.target,
        "target_gb": round(recipe.target_gb, 4),
        "estimated_bytes": recipe.estimated_bytes,
        "estimated_gb": round(recipe.estimated_gb, 4),
        "delta_pct": round(recipe.delta_pct, 3),
        "min_bytes": recipe.min_bytes,
        "max_bytes": recipe.max_bytes,
        "fixed_bytes": recipe.fixed_bytes,
        "assignment": dict(recipe.assignment),
        "units": [
            {"bucket": key, "type": recipe.assignment[key],
             "bytes": recipe.unit_bytes[key], "tensors": recipe.buckets[key]}
            for key in sorted(recipe.assignment)
        ],
    }


def tensor_type_file(recipe: Recipe) -> str:
    """Содержимое tensor-type-file для `llama-quantize --tensor-type-file`:
    строки ``tensor_name=ggml_type``."""
    lines = []
    for key in sorted(recipe.buckets):
        ty = recipe.assignment[key]
        for name in sorted(recipe.buckets[key]):
            lines.append("%s=%s" % (name, ty))
    return "\n".join(lines) + "\n"


def _block_pattern(blocks, body: str) -> str:
    return r"blk\.(?:%s)\.%s" % ("|".join(str(b) for b in sorted(blocks)), body)


def rules_file(recipe: Recipe, variants_dir: str = ".") -> str:
    """Содержимое rules-файла для `llama-perplexity --tensor-variants`:
    строки ``паттерн gguf-файл``; первый совпавший паттерн выигрывает, поэтому
    сначала идут специфичные head/edge-вёдра, затем общие tail/mid."""
    import re
    blk_re = re.compile(r"blk\.(\d+)\.")

    def blocks_of(key: str) -> List[int]:
        return sorted({int(blk_re.match(n).group(1))
                       for n in recipe.buckets[key] if blk_re.match(n)})

    specific, generic = [], []
    for key in sorted(recipe.buckets):
        ty = recipe.assignment[key]
        body = GROUP_RULE_BODY[_bucket_group(key)]
        blocks = blocks_of(key)
        if key.endswith(":head") or key == "attn:edge":
            specific.append((_block_pattern(blocks, body), ty))
        elif blocks:
            generic.append((r"blk\.\d+\." + body, ty))
        else:
            generic.append((body, ty))
    lines = []
    for pat, ty in specific + generic:
        lines.append("%s %s/%s.gguf" % (pat, variants_dir.rstrip("/"), ty))
    return "\n".join(lines) + "\n"


def _bucket_group(key: str) -> str:
    if key.startswith("exps_gu"):
        return "exps_gu"
    if key.startswith("exps_d"):
        return "exps_d"
    if key.startswith("attn"):
        return "attn"
    if key.startswith("shexp"):
        return "shexp"
    return "embed"
