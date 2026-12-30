"""Генерация рецепта ступени: шаблоны по тирам, эмиссия.

Рецепт — тип каждого юнита-вёдра (см. groups.py). Раскладка вёдер — чистый
шаблон ступени (AGENTS.md, «Шаблоны рецептов по тирам»), без подгонки под
целевой размер: 15 ступеней сами держат рабочий диапазон размеров. Шаблоны
соблюдают инварианты:

  attention ≥ эксперты   (ранг типа attn-юнитов <= рангу лучшего экспертного);
  edge ≥ mid, head ≥ tail (краевые/головные блоки не хуже остальных).

Оценка размера рецепта — по блочной структуре типов GGML_QUANT_SIZES, без
деквантизации и без запуска llama-quantize.

Квантуемый вес MTP/NextN-слоя — по политике ступени («простая схема»):
bf16 (исходный тип, pinned) до T6, q6_k с T7, q4_k с T12, тир 15 —
тернарный рецепт (см. MTP_POLICY_TYPES, ternary_recipe).

Эмиссия: recipe JSON, tensor-type-file для `llama-quantize --tensor-type-file`
(строки ``^tensor_name$=ggml_type`` — имена экранированы и анкорены, т.к.
инструмент сопоставляет их regex_search'ом подстрочно) и rules-файл для
`llama-perplexity --tensor-variants` (строки ``паттерн gguf-файл``; первый
совпавший паттерн выигрывает — более специфичные head/edge идут первыми,
паттерны тоже анкорены).
"""
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .fallback import tensor_bytes
from .gguf_meta import GgufModel, quant_bytes
from .groups import (ATTN_BUCKETS, Classification, EXPERT_BUCKETS,
                     INVARIANT_PAIRS, SEVERITY_RANK, classify)
from .tiers import GB, N_TIERS, TERNARY_TIER

MAX_TYPE = "q8_0"
MIN_TYPE = "iq1_s"

# Тело паттерна группы для rules-файла (копия GROUP_RULE_BODY formula.py).
GROUP_RULE_BODY = {
    "attn":    r"(?:attn_(?:q|k|v|qkv|output|gate)|ssm_(?:out|alpha|beta))\.weight",
    "exps_gu": r"ffn_(?:gate|up)_exps\.weight",
    "exps_d":  r"ffn_down_exps\.weight",
    "shexp":   r"ffn_(?:gate|up|down)_shexp\.weight",
    "router":  r"ffn_gate_inp\.weight",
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
         "attn_edge": "iq3_s", "attn_mid": "iq3_s",
         "shexp": "iq3_s", "embed": "iq3_s"},
}

# ------------------------------------------------- политика MTP/NextN ----
# («простая схема», решение пользователя): тип всего квантуемого веса
# MTP-блока целиком (эксперты, attn, shexp, eh_proj — без исключений для
# мелких тензоров) по ступеням:
#   1–6   — MTP остаётся в исходном типе файла (pinned);
#   7–11  — весь квантуемый вес MTP — q6_k;
#   12–14 — q4_k;
#   15    — тернарный рецепт: эксперты PTQ1_0 + остальное Q4_K
#           (ternary_rules, без изменений).
# Тип задаёт только ступень — подгонки под размер нет. Якоря S_min/S_max
# (tiers.compute_anchors) по-прежнему считают MTP по фактическому размеру
# исходного файла и не меняются.
MTP_POLICY_TYPES = {
    7: "q6_k", 8: "q6_k", 9: "q6_k", 10: "q6_k", 11: "q6_k",
    12: "q4_k", 13: "q4_k", 14: "q4_k",
}


def mtp_policy_type(tier: int) -> Optional[str]:
    """Тип квантуемого веса MTP/NextN-слоя для ступени tier.

    None — политика «pinned в исходном типе» (ступени 1–6); ступень 15 —
    тернарный рецепт (ternary_recipe), здесь не участвует.
    """
    return MTP_POLICY_TYPES.get(tier)


# Ключ шаблона -> ключ вёдра (для нераспанованных групп шаблон тот же).
_TEMPLATE_KEY_OF_BUCKET = {
    "attn:edge": "attn_edge", "attn:mid": "attn_mid", "attn": "attn_mid",
    "exps_gu:head": "gu_head", "exps_gu:tail": "gu_tail", "exps_gu": "gu_tail",
    "exps_d:head": "d_head", "exps_d:tail": "d_tail", "exps_d": "d_tail",
    "shexp": "shexp", "router": "router", "embed": "embed",
}

# Сентинел типа вёдра: «остаётся в исходном типе» (роутер по умолчанию —
# F32 вне квантизации; тип задаётся только явно, --override router=...).
PINNED = None


@dataclass
class Recipe:
    tier: Optional[int]
    min_bytes: int                      # S_min: вся модель в iq1_s
    max_bytes: int                      # S_max: вся модель в q8_0
    assignment: Dict[str, str]          # ключ вёдра -> ggml-тип
    unit_bytes: Dict[str, int]          # ключ вёдра -> байты в назначенном типе
    fixed_bytes: int                    # F32/MTP (ступени 1–6)/вне групп
    estimated_bytes: int
    mtp: Dict[str, str] = field(default_factory=dict)
    """Квантуемый вес MTP-блока в типе политики (ступени 7–14): имя->тип.
    Пусто на ступенях 1–6 (MTP в pinned) и в тернарном рецепте."""
    mtp_bytes: int = 0                  # байты recipe.mtp в назначенных типах
    buckets: Dict[str, List[str]] = field(default_factory=list)  # key->имена
    pinned: Dict[str, str] = field(default_factory=dict)  # имя->исходный тип
    ternary: bool = False               # тернарный рецепт (Prism PTQ1_0)
    ternary_rules: List[tuple] = field(default_factory=list)  # (паттерн, тип)

    @property
    def estimated_gb(self) -> float:
        return self.estimated_bytes / GB


def unit_type_bytes(cls: Classification, key: str, ggml_type: str) -> int:
    """Байты вёдра key в типе ggml_type (по блочной структуре типа, с учётом
    fallback'а llama-quantize — см. mapex2/fallback.py)."""
    arch = cls.model.arch
    return sum(tensor_bytes(arch, t.name, t.n_elements, ggml_type)
               for t in cls.buckets[key].tensors)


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
        out[key] = tmpl.get(tkey, PINNED if key.startswith("router")
                            else MAX_TYPE)
    return out


def fit_recipe(model: GgufModel, min_bytes: int, max_bytes: int, tier: int,
               cls: Optional[Classification] = None) -> Recipe:
    """Рецепт ступени: чистая шаблонная раскладка вёдер без подгонки.

    15 ступеней сами держат рабочий диапазон размеров; предсказанный размер
    рецепта — только оценка, типы вёдер она не двигает.

    Квантуемый вес MTP/NextN-слоя — по политике ступени (MTP_POLICY_TYPES):
    ступени 1–6 закреплены в исходном типе (pinned), 7–11 — q6_k,
    12–14 — q4_k; байты считаются по блочной структуре типа с учётом
    fallback'а llama-quantize (mapex2/fallback.py). Ступень 15 — тернарный
    рецепт (ternary_recipe).
    """
    if cls is None:
        cls = classify(model)
    assignment = template_assignment(tier, list(cls.buckets))
    if not _invariants_ok(assignment):
        raise ValueError("шаблон ступени нарушает инварианты")

    mtp = model.mtp_blocks
    mtp_ty = MTP_POLICY_TYPES.get(tier)
    pinned: Dict[str, str] = {}
    mtp_assignment: Dict[str, str] = {}
    mtp_bytes = 0
    fixed_bytes = 0
    for t in cls.fixed:
        if not t.quantizable:
            fixed_bytes += t.n_bytes
        elif t.block in mtp and mtp_ty is not None:
            # Политика ступени: весь квантуемый вес MTP-блока в типе политики
            # (размер — по блочной структуре, с учётом fallback'а).
            mtp_assignment[t.name] = mtp_ty
            mtp_bytes += tensor_bytes(model.arch, t.name, t.n_elements, mtp_ty)
        else:
            # Закрепление исходного типа: квантуемые тензоры вне вёдер (MTP на
            # ступенях 1–6, вне групп) остаются в типе исходного файла
            # («MTP: bf16 до T6, q6_k с T7, q4_k с T12, тир 15 — тернарный»);
            # попадают в tensor-type-file явно — иначе позиционный q8_0
            # деградировал бы их (fixed_bytes уже учтён по фактическим байтам).
            pinned[t.name] = t.ggml_type
            fixed_bytes += t.n_bytes
    unit_bytes_map = {}
    for k, ty in assignment.items():
        if ty is PINNED:
            # Ведро в исходном типе (роутер по умолчанию): байты — исходные;
            # квантуемые члены закрепляются в tensor-type-file (иначе
            # позиционный q8_0 деградировал бы их), f32 — строк не нужно.
            for t in cls.buckets[k].tensors:
                if t.quantizable:
                    pinned[t.name] = t.ggml_type
            unit_bytes_map[k] = sum(t.n_bytes for t in cls.buckets[k].tensors)
        else:
            unit_bytes_map[k] = unit_type_bytes(cls, k, ty)
    buckets = {k: [t.name for t in cls.buckets[k].tensors]
               for k in cls.buckets}
    return Recipe(tier=tier, min_bytes=min_bytes, max_bytes=max_bytes,
                  assignment=assignment,
                  unit_bytes=unit_bytes_map, fixed_bytes=fixed_bytes,
                  mtp=mtp_assignment, mtp_bytes=mtp_bytes,
                  estimated_bytes=fixed_bytes + mtp_bytes
                  + sum(unit_bytes_map.values()),
                  buckets=buckets, pinned=pinned)


def apply_group_override(recipe: Recipe, group: str, ggml_type: str,
                         cls: Classification) -> Recipe:
    """Переопределить тип всех вёдер группы group (attn/exps_gu/exps_d/shexp/router/embed).

    Осознанный выход за шаблон ступени (например, shexp=iq4_xs или
    router=bf16 ради tg-трафика).
    unit_bytes и estimated_bytes пересчитываются по блочной структуре нового
    типа (с учётом fallback'а llama-quantize). Инварианты шаблона не
    проверяются: override может их нарушать намеренно.
    """
    if ggml_type not in SEVERITY_RANK:
        raise ValueError("неизвестный ggml-тип: %s" % ggml_type)
    keys = [k for k in recipe.assignment if _bucket_group(k) == group]
    if not keys:
        raise ValueError("в рецепте нет вёдер группы %s" % group)
    for k in keys:
        if recipe.assignment.get(k) is PINNED:
            for t in cls.buckets[k].tensors:
                recipe.pinned.pop(t.name, None)
        recipe.assignment[k] = ggml_type
        recipe.unit_bytes[k] = unit_type_bytes(cls, k, ggml_type)
    recipe.estimated_bytes = (recipe.fixed_bytes + recipe.mtp_bytes
                              + sum(recipe.unit_bytes.values()))
    return recipe


# ---------------------------------------- дефолтный override роутера ----
# Решение пользователя по замерам router-override-report.md (flint-v1.1):
# на ступенях 9–14 роутер ffn_gate_inp.weight по умолчанию квантизуется в
# q8_0 (tg +2.5…+3.8% на всех тирах 9–14 при KLD в пределах шума методики,
# файл меньше на 0.046–0.079 ГиБ). Ступени 1–8 — пин роутера в исходном
# типе (F32), как исторические лестницы; ступень 15 (тернарная) — рецепт
# зафиксирован и валидирован с F32-роутером, не затрагивается. Явный
# --override router=... пользователя всегда применяется ПОСЛЕ дефолта и
# побеждает его.
ROUTER_DEFAULT_TYPE = "q8_0"
# Ступени с дефолтным override роутера: 9–14 (15 = TERNARY_TIER исключён).
ROUTER_DEFAULT_TIERS = frozenset(range(9, TERNARY_TIER))


def default_router_type(tier: int) -> Optional[str]:
    """Дефолтный тип роутера ступени tier: q8_0 на ступенях 9–14,
    None (пин в исходном типе) — на остальных."""
    return ROUTER_DEFAULT_TYPE if tier in ROUTER_DEFAULT_TIERS else None


def apply_default_router_override(recipe: Recipe, cls: Classification) -> Recipe:
    """Дефолтное переопределение роутера рецепта шаблонной ступени.

    Ступени 9–14: вёдра группы router -> q8_0 (apply_group_override).
    Ступени 1–8 (пин), 15 (тернарный рецепт) и рецепты, у которых роутер
    уже переопределён, возвращаются без изменений.
    """
    ty = default_router_type(recipe.tier or 0)
    if ty is None or recipe.ternary:
        return recipe
    keys = [k for k in recipe.assignment if _bucket_group(k) == "router"]
    if not keys or all(recipe.assignment[k] is not PINNED for k in keys):
        return recipe  # роутера нет / уже переопределён — не трогаем
    return apply_group_override(recipe, "router", ty, cls)


def revert_group_override(recipe: Recipe, group: str,
                          cls: Classification) -> Recipe:
    """Вернуть вёдрам группы group исходный тип (пин, «как было»).

    Обратное к apply_group_override: тип вёдер — PINNED, квантуемые члены
    закрепляются в tensor-type-file по исходному ggml-типу (f32-роутеру
    строки не нужны — он вне квантизации), unit_bytes/estimated_bytes
    пересчитываются по исходным байтам. Используется фолбэком совместимости
    с ванильной llama.cpp (quantize_tier.router_override_supported).
    """
    keys = [k for k in recipe.assignment if _bucket_group(k) == group]
    if not keys:
        raise ValueError("в рецепте нет вёдер группы %s" % group)
    for k in keys:
        recipe.assignment[k] = PINNED
        for t in cls.buckets[k].tensors:
            if t.quantizable:
                recipe.pinned[t.name] = t.ggml_type
        recipe.unit_bytes[k] = sum(t.n_bytes for t in cls.buckets[k].tensors)
    recipe.estimated_bytes = (recipe.fixed_bytes + recipe.mtp_bytes
                              + sum(recipe.unit_bytes.values()))
    return recipe


# ------------------------------------------------- тернарный Tier 15 ----
# («ternary v2», проверен измерениями 2026-12-25: KLD 0.6707 ± 0.0038 при
# размере 8.50 ГиБ против 0.8358 @ 8.498 ГиБ у шаблонного Tier 15).
#
# Рецепт фиксированный — шаблон ступени и подгонка не применяются: gate/up
# эксперты базовых блоков -> PTQ1_0, down-эксперты -> IQ2_XXS, attn/ssm/
# shexp/embed -> Q4_K, весь MTP/NextN-слой -> эксперты PTQ1_0 + остальное
# Q4_K. Тернарный тип требует предварительного WHT-фолдинга исходника
# (метаданные prism.hadamard.*) — его выполняет quantize_tier.py.

# Тернарный тип Prism (atomic-llama-cpp-turboquant): 1.75 bpw ternarization,
# группа 128, требует метаданных prism.hadamard.* (WHT-фолдинг).
TQ_TYPE = "ptq1_0"
# Down-эксперты базовых блоков.
TQ_D_TYPE = "iq2_xxs"
# attn/ssm/shexp/embed и весь прочий квантуемый вес (в т.ч. MTP вне экспертов).
TQ_ATTN_TYPE = "q4_k"

# Параметры WHT-фолдинга (gguf_hadamard_fold), проверены измерениями.
TQ_FOLD_BLOCK_SIZE = 512
TQ_FOLD_SIGN_MODE = "identity"


def _blocks_class(n: int) -> str:
    """Regex-альтернатива чисел 0..n-1 в стиле референс-рецепта:
    40 -> ``[0-9]|[12][0-9]|3[0-9]`` (единицы, полные десятилетия со
    схлопнутыми подряд идущими десятками, последнее десятилетие отдельно)."""
    if n <= 0:
        raise ValueError("n должен быть >= 1, получен %d" % n)
    parts = []
    units = min(n, 10)
    parts.append("[0-9]" if units == 10 else "[0-%d]" % (units - 1))
    full = [d for d in range(1, (n - 1) // 10) if d * 10 + 9 <= n - 1]
    if full:
        runs, start, prev = [], full[0], full[0]
        for d in full[1:]:
            if d == prev + 1:
                prev = d
            else:
                runs.append((start, prev))
                start = prev = d
        runs.append((start, prev))
        for a, b in runs:
            digit = "[%d%d]" % (a, b) if b - a == 1 else \
                ("[%d-%d]" % (a, b) if b - a > 1 else str(a))
            parts.append("%s[0-9]" % digit)
    last = (n - 1) // 10
    if last >= 1:
        hi = (n - 1) % 10
        parts.append("%d[0-%d]" % (last, hi) if hi < 9 else "%d[0-9]" % last)
    return "|".join(parts)


def ternary_fold_pattern(model: GgufModel) -> str:
    """Паттерн выбора тензоров для WHT-фолдинга: эксперты базовых блоков."""
    return r"blk\.(?:%s)\.ffn_(gate|up|down)_exps" % _blocks_class(
        model.base_block_count)


def ternary_rules(model: GgufModel) -> List[tuple]:
    """Правила tensor-type-file тернарного Tier 15: (regex-паттерн, тип).

    Порядок существен — llama-quantize сопоставляет строки regex_search'ом,
    первый совпавший паттерн выигрывает. Для модели с 40 базовыми блоками и
    одним MTP-слоем (blk.40) правила совпадают с проверенным измерениями
    референс-файлом дословно.
    """
    rules = []
    mtp = sorted(model.mtp_blocks)
    if mtp:
        mb = str(mtp[0]) if len(mtp) == 1 else "|".join(str(b) for b in mtp)
        rules.append((r"^blk\.%s\.ffn_(gate|up|down)_exps\.weight" % mb,
                      TQ_TYPE))
        rules.append((r"^blk\.%s\..*" % mb, TQ_ATTN_TYPE))
    if model.base_block_count:
        rules.append((r"^blk\.(%s)\.ffn_down_exps\.weight"
                      % _blocks_class(model.base_block_count), TQ_D_TYPE))
    rules.append((r"ffn_(gate|up)_exps\.weight", TQ_TYPE))
    rules.append((r"ffn_down_exps\.weight", TQ_TYPE))
    # роутер не квантизуется тернарным рецептом: правило до catch-all
    # (иначе catch-all «.*» навязал бы ему Q4_K)
    rules.append((r"ffn_gate_inp\.weight", "f32"))
    rules.append((r".*", TQ_ATTN_TYPE))
    return rules


def ternary_type_file(model: GgufModel) -> str:
    """Содержимое tensor-type-file тернарного Tier 15 (см. ternary_rules)."""
    return "".join("%s=%s\n" % (pat, ty) for pat, ty in ternary_rules(model))


def ternary_recipe(model: GgufModel, cls: Optional[Classification] = None,
                   min_bytes: int = 0, max_bytes: int = 0) -> Recipe:
    """Рецепт тернарного Tier 15 — фиксированная раскладка без подгонки.

    Вёдра: exps_gu -> PTQ1_0, exps_d -> IQ2_XXS, attn/shexp/embed -> Q4_K.
    Оценка размера считается по всем тензорам модели в типах правил
    (в т.ч. MTP-слой: эксперты PTQ1_0, остальной вес Q4_K — в тернарном
    рецепте MTP квантуется, в отличие от шаблонных ступеней).
    """
    if cls is None:
        cls = classify(model)
    assignment = {}
    for key, bucket in cls.buckets.items():
        if bucket.group == "router":
            # роутер в тернарном рецепте не квантизуется (исходный F32)
            continue
        assignment[key] = (TQ_TYPE if bucket.group == "exps_gu" else
                           TQ_D_TYPE if bucket.group == "exps_d" else
                           TQ_ATTN_TYPE)
    unit_bytes = {k: unit_type_bytes(cls, k, ty)
                  for k, ty in assignment.items()}
    bucket_names = {t.name for b in cls.buckets.values() for t in b.tensors}
    expert_re = re.compile(r"ffn_(?:gate|up|down)_exps\.weight$")
    other_bytes = 0
    for t in model.tensors:
        if t.name in bucket_names and t.quantizable:
            continue
        if not t.quantizable:
            other_bytes += t.n_bytes
        elif t.block in model.mtp_blocks and expert_re.search(t.name):
            other_bytes += quant_bytes(t.n_elements, TQ_TYPE)
        else:
            other_bytes += quant_bytes(t.n_elements, TQ_ATTN_TYPE)
    buckets = {k: [t.name for t in cls.buckets[k].tensors]
               for k in cls.buckets}
    return Recipe(tier=TERNARY_TIER, min_bytes=min_bytes, max_bytes=max_bytes,
                  assignment=assignment, unit_bytes=unit_bytes,
                  fixed_bytes=other_bytes, estimated_bytes=other_bytes
                  + sum(unit_bytes.values()),
                  buckets=buckets, pinned={}, ternary=True,
                  ternary_rules=ternary_rules(model))


def _diff_buckets(a: Recipe, b: Recipe) -> List[str]:
    """Вёдра, в которых раскладки a и b различаются: ``ключ: тип→тип``."""
    return ["%s: %s→%s" % (k, a.assignment[k], b.assignment[k])
            for k in sorted(a.assignment)
            if a.assignment[k] != b.assignment[k]]


def check_monotonicity(recipes: List[Recipe]) -> None:
    """Страховка на вырожденные случаи новой архитектуры: у соседних ступеней

    1. оценка размера не растёт с номером ступени (равные размеры допустимы);
    2. раскладки вёдер не совпадают.

    При инверсии/совпадении — предупреждение в stderr с именами ступеней, их
    размерами и различающимися вёдрами. Типы НЕ двигаются: рецепты
    возвращаются как есть, решение за пользователем (не подгонка).
    """
    for a, b in zip(recipes, recipes[1:]):
        if b.estimated_bytes > a.estimated_bytes:
            print("предупреждение: инверсия рабочего диапазона: рецепт "
                  "ступени %d (%.3f ГиБ) больше ступени %d (%.3f ГиБ); "
                  "различающиеся вёдра: %s. Рецепты возвращены без изменений."
                  % (b.tier, b.estimated_gb, a.tier, a.estimated_gb,
                     ", ".join(_diff_buckets(a, b)) or "—"),
                  file=sys.stderr)
        elif a.assignment == b.assignment:
            print("предупреждение: раскладки вёдер ступеней %d и %d совпадают "
                  "(размер обеих %.3f ГиБ). Рецепты возвращены без изменений."
                  % (a.tier, b.tier, a.estimated_gb), file=sys.stderr)


def build_all_tiers(model: GgufModel, min_bytes: int, max_bytes: int,
                    cls: Optional[Classification] = None) -> List[Recipe]:
    """Рецепты всех 15 ступеней (для таблицы CLI).

    После генерации шаблонных рецептов — проверка монотонности рабочего
    диапазона (см. check_monotonicity): при инверсии/совпадении соседних
    ступеней печатается предупреждение, рецепты возвращаются как есть.
    """
    recipes = [fit_recipe(model, min_bytes, max_bytes, tier=i, cls=cls)
               for i in range(1, N_TIERS + 1)]
    check_monotonicity(recipes)
    return recipes


# --------------------------------------------------------------- эмиссия ----

def recipe_to_dict(recipe: Recipe) -> dict:
    """Recipe JSON (для отладки и запуска скриптов 1–3)."""
    return {
        "tier": recipe.tier,
        "ternary": recipe.ternary,
        "estimated_bytes": recipe.estimated_bytes,
        "estimated_gb": round(recipe.estimated_gb, 4),
        "min_bytes": recipe.min_bytes,
        "max_bytes": recipe.max_bytes,
        "fixed_bytes": recipe.fixed_bytes,
        "pinned": dict(recipe.pinned),
        "mtp": dict(recipe.mtp),
        "mtp_bytes": recipe.mtp_bytes,
        "assignment": dict(recipe.assignment),
        "ternary_rules": [["%s" % p, t] for p, t in recipe.ternary_rules]
        if recipe.ternary else [],
        "units": [
            {"bucket": key, "type": recipe.assignment[key],
             "bytes": recipe.unit_bytes[key], "tensors": recipe.buckets[key]}
            for key in sorted(recipe.assignment)
        ],
    }


def _anchored(name: str) -> str:
    """Экранированное и анкоренное имя тензора: ``^<имя>$``.

    llama-quantize сопоставляет строки tensor-type-file через
    ``std::regex_search`` — подстрочный неанкоренный поиск, первый паттерн
    выигрывает. Без экранирования/якорей строка «output.weight=iq1_s»
    подстрочно совпадает, например, с «blk.40.attn_output.weight»
    (MTP-слой) и навязывает ему тип рецепта.
    """
    return "^%s$" % re.escape(name)


def tensor_type_file(recipe: Recipe) -> str:
    """Содержимое tensor-type-file для `llama-quantize --tensor-type-file`.

    Тернарный рецепт (recipe.ternary): фиксированные regex-правила
    recipe.ternary_rules (см. ternary_rules) — не пер-тензорные строки.

    Шаблонный рецепт: строки ``^tensor_name$=ggml_type`` (имя экранировано и
    анкорено — совпадает только с самим собой, см. _anchored).

    Помимо вёдер рецепта выписываются закреплённые тензоры recipe.pinned
    (квантуемые тензоры вне вёдер — MTP-слой на ступенях 1–6 и прочие вне
    групп) со своими исходными ggml-типами, а на ступенях 7–14 — квантуемый
    вес MTP-блока recipe.mtp в типе политики (те же анкоренные строки:
    «MTP: bf16 до T6, q6_k с T7, q4_k с T12, тир 15 — тернарный»). Не
    покрытый файлом тензор llama-quantize деградировал бы в позиционный
    q8_0. Тензоры f32/прочих NON_WEIGHT_TYPES не квантизуются — строк для
    них не нужно.
    """
    if recipe.ternary:
        return "".join("%s=%s\n" % (pat, ty)
                       for pat, ty in recipe.ternary_rules)
    lines = []
    for name, ty in sorted(recipe.pinned.items()):
        lines.append("%s=%s" % (_anchored(name), ty))
    for name, ty in sorted(recipe.mtp.items()):
        lines.append("%s=%s" % (_anchored(name), ty))
    for key in sorted(recipe.buckets):
        ty = recipe.assignment[key]
        if ty is PINNED:
            # ведро в исходном типе: квантуемые члены уже в recipe.pinned,
            # f32-членам (роутер) строки не нужны
            continue
        for name in sorted(recipe.buckets[key]):
            lines.append("%s=%s" % (_anchored(name), ty))
    return "\n".join(lines) + "\n"


def _block_pattern(blocks, body: str) -> str:
    return r"^blk\.(?:%s)\.%s$" % ("|".join(str(b) for b in sorted(blocks)), body)


def rules_file(recipe: Recipe, variants_dir: str = ".") -> str:
    r"""Содержимое rules-файла для `llama-perplexity --tensor-variants`:
    строки ``паттерн gguf-файл``; первый совпавший паттерн выигрывает, поэтому
    сначала идут специфичные head/edge-вёдра, затем общие tail/mid. Паттерны
    анкорены (^...$) и перечисляют блоки вёдра явно: сопоставление у
    инструмента подстрочное (regex_search) — без якорей generic-тело
    «(?:token_embd|output)\.weight» embed-вёдра подстрочно совпало бы с
    attn_output-тензором вне рецепта, а «blk\.\d+» захватило бы MTP-блок.

    Квантуемый вес MTP-блока на ступенях 7–14 (recipe.mtp) покрывается
    специфичным анкоренным правилом «^blk\.<mtp>\..*$» с типом политики,
    размещённым ПЕРЕД generic-правилами (первый совпавший выигрывает);
    на ступенях 1–6 MTP в rules не попадает — остаётся в базовом типе.
    """
    blk_re = re.compile(r"blk\.(\d+)\.")

    def blocks_of(key: str) -> List[int]:
        return sorted({int(blk_re.match(n).group(1))
                       for n in recipe.buckets[key] if blk_re.match(n)})

    specific, generic = [], []
    for key in sorted(recipe.buckets):
        ty = recipe.assignment[key]
        if ty is PINNED:
            continue  # пин в исходном типе: в variants-замере не участвует
        body = GROUP_RULE_BODY[_bucket_group(key)]
        blocks = blocks_of(key)
        if key.endswith(":head") or key == "attn:edge":
            specific.append((_block_pattern(blocks, body), ty))
        elif blocks:
            generic.append((_block_pattern(blocks, body), ty))
        else:
            generic.append(("^%s$" % body, ty))
    lines = []
    if recipe.mtp:
        # Политика MTP (ступени 7–14): один анкоренный catch-all на все
        # MTP-блоки, до всех правил вёдер (первый совпавший выигрывает).
        mtp_blocks = sorted({int(m.group(1)) for n in recipe.mtp
                             if (m := blk_re.match(n))})
        ty = next(iter(recipe.mtp.values()))
        lines.append("%s %s/%s.gguf" % (_block_pattern(mtp_blocks, ".*"),
                                        variants_dir.rstrip("/"), ty))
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
    if key.startswith("router"):
        return "router"
    return "embed"
