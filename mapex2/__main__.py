"""CLI: python3 -m mapex2 <model.gguf> --tier N [--breakdown]

По метаданным GGUF-файла выдаёт рецепт ступени N (тип каждого юнита-вёдра) и
оценку размера. Без деквантизации и без
запуска llama-quantize/llama-perplexity.
"""
import argparse
import os
import sys

from .gguf_meta import read_gguf_meta
from .groups import classify
from .recipes import (apply_default_router_override, fit_recipe,
                      recipe_to_dict, rules_file, tensor_type_file)
from .tiers import GB, N_TIERS, compute_anchors


def _gb(b):
    return "%.3f" % (b / GB)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="python3 -m mapex2",
        description="Рецепт ступени лестницы mix-квантов по метаданным GGUF",
    )
    ap.add_argument("model", help="GGUF-файл модели (BF16/F16)")
    ap.add_argument("--tier", type=int, required=True, choices=range(1, N_TIERS + 1),
                    help="ступень лестницы 1..15 (1 ~ всё q8_0, 15 ~ всё iq1_s)")
    ap.add_argument("--breakdown", action="store_true",
                    help="подробная таблица: вёдра, группы")
    ap.add_argument("--min-bytes", type=int, default=None,
                    help="переопределить S_min (всё iq1_s), байты")
    ap.add_argument("--max-bytes", type=int, default=None,
                    help="переопределить S_max (всё q8_0), байты")
    ap.add_argument("--out-json", default=None, help="записать recipe JSON")
    ap.add_argument("--out-tensor-types", default=None,
                    help="записать tensor-type-file для llama-quantize")
    ap.add_argument("--out-rules", default=None,
                    help="записать rules-файл для llama-perplexity --tensor-variants")
    ap.add_argument("--variants-dir", default=".",
                    help="каталог store-вариантов для rules-файла")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not os.path.exists(args.model):
        sys.exit("файл не найден: %s" % args.model)

    model = read_gguf_meta(args.model)
    cls = classify(model)
    s_min, s_max = compute_anchors(model, cls)
    if args.min_bytes is not None:
        s_min = args.min_bytes
    if args.max_bytes is not None:
        s_max = args.max_bytes

    quantized = sum(len(b.tensors) for b in cls.buckets.values())
    print("модель: %s" % args.model)
    print("arch: %s, блоков: %d (+%d MTP/NextN), тензоров: %d "
          "(квантуется %d, вне квантизации %d)" %
          (model.arch, model.base_block_count, model.nextn_layers,
           len(model.tensors), quantized, len(cls.fixed)))
    print("S_min (всё iq1_s): %s ГиБ   S_max (всё q8_0): %s ГиБ" %
          (_gb(s_min), _gb(s_max)))

    recipe = fit_recipe(model, s_min, s_max, tier=args.tier, cls=cls)
    # Дефолтный override роутера (ступени 9–14 — q8_0): предсказание
    # соответствует фактически собираемому рецепту (quantize_tier.py).
    apply_default_router_override(recipe, cls)

    print()
    print("рецепт ступени %d: оценка %s ГиБ" %
          (args.tier, _gb(recipe.estimated_bytes)))
    print()
    print("%-14s %-8s %-9s %10s %8s" %
          ("вёдра", "группа", "тип", "байты", "тензоров"))
    group_bytes = {}
    for key in sorted(recipe.assignment):
        ty = recipe.assignment[key]
        n = recipe.unit_bytes[key]
        g = cls.buckets[key].group
        group_bytes[g] = group_bytes.get(g, 0) + n
        print("%-14s %-8s %-9s %10d %8d" %
              (key, g, ty if ty is not None else "pinned", n,
               len(recipe.buckets[key])))
    n_fixed = len(cls.fixed) - len(recipe.mtp)
    print("%-14s %-8s %-9s %10d %8d" %
          ("(fixed)", "-", "F32/иное", recipe.fixed_bytes, n_fixed))
    if recipe.mtp:
        # Политика MTP (ступени 7–14): квантуемый вес MTP-блока в типе
        # политики; на ступенях 1–6 он внутри (fixed) в исходном типе.
        print("%-14s %-8s %-9s %10d %8d" %
              ("(mtp)", "-", "/".join(sorted(set(recipe.mtp.values()))),
               recipe.mtp_bytes, len(recipe.mtp)))
    if args.breakdown:
        print()
        print("по группам (в назначенных типах):")
        for g in sorted(group_bytes):
            print("  %-8s %10d байт (%s ГиБ)" % (g, group_bytes[g], _gb(group_bytes[g])))

    if args.out_json:
        import json
        with open(args.out_json, "w") as f:
            json.dump(recipe_to_dict(recipe), f, ensure_ascii=False, indent=1)
        print("recipe JSON -> %s" % args.out_json)
    if args.out_tensor_types:
        with open(args.out_tensor_types, "w") as f:
            f.write(tensor_type_file(recipe))
        print("tensor-type-file -> %s" % args.out_tensor_types)
    if args.out_rules:
        with open(args.out_rules, "w") as f:
            f.write(rules_file(recipe, args.variants_dir))
        print("rules -> %s" % args.out_rules)
    return 0


if __name__ == "__main__":
    sys.exit(main())
