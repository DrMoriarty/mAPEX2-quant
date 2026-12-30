"""mapex2 — рецепт tier'а mix-квантования MoE-модели по метаданным GGUF.

CLI:
    python3 -m mapex2 <model.gguf> --tier N [--breakdown]

По метаданным GGUF-файла (без деквантизации) пакет выдаёт рецепт ступени N
15-ступенчатой лестницы (тип каждого юнита-вёдра: голова/хвост экспертов,
край/середина attention, shexp, embed) и оценку размера. См. AGENTS.md.
"""
from .fallback import has_fallback, physical_type, tensor_bytes
from .gguf_meta import GgufModel, TensorInfo, read_gguf_meta, quant_bytes
from .groups import Classification, classify, group_of, SEVERITY_CHAIN
from .naming import clean_stem
from .tiers import (GB, N_TIERS, TERNARY_TIER, compute_anchors,
                    ladder_targets, model_type_bytes, target_bytes, tier_table)
from .recipes import (Recipe, build_all_tiers, fit_recipe, recipe_to_dict,
                      rules_file, tensor_type_file, ternary_recipe,
                      ternary_rules, ternary_type_file)

__version__ = "1.1.0"

__all__ = [
    "GgufModel", "TensorInfo", "read_gguf_meta", "quant_bytes",
    "has_fallback", "physical_type", "tensor_bytes",
    "Classification", "classify", "group_of", "SEVERITY_CHAIN",
    "clean_stem",
    "GB", "N_TIERS", "TERNARY_TIER", "compute_anchors", "ladder_targets",
    "model_type_bytes", "target_bytes", "tier_table",
    "Recipe", "build_all_tiers", "fit_recipe", "recipe_to_dict",
    "rules_file", "tensor_type_file", "ternary_recipe", "ternary_rules",
    "ternary_type_file",
]
