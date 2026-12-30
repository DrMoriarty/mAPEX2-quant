#!/usr/bin/env python3
"""Оценка размера GGUF-модели заданного tier'а лестницы mix-квантов.

Использование:
    python3 estimate_tier.py <model.gguf> --tier N [--breakdown]
                             [--min-bytes B] [--max-bytes B]

Вход — GGUF с любым исходным квантом (BF16/F16/F32 или уже квантизованный,
в том числе mix): размер считается только по метаданным — число элементов
(n_elements) и блочная структура целевых типов (GGML_QUANT_SIZES), исходный
квант значения не имеет, деквантизация не нужна.

Вывод в stdout — таблица:
  * предсказанный финальный размер рецепта ступени (пакет mapex2);
  * распределение байт по типам квантов (тип: байт, доля %);
  * распределение байт по группам тензоров attn/exps_gu/exps_d/shexp/embed/
    прочее (байт, доля %).

--breakdown добавляет детализацию по юнитам-вёдрам (голова/хвост экспертов,
край/середина attention, shexp, embed) — тип и байты каждого вёдра.
"""
import argparse
import os
import sys

from mapex2.fallback import has_fallback, physical_type
from mapex2.gguf_meta import read_gguf_meta, quant_bytes
from mapex2.groups import GROUP_ORDER, classify
from mapex2.recipes import apply_default_router_override, fit_recipe
from mapex2.tiers import GB, N_TIERS, compute_anchors

# Метки «прочего» — тензоры вне квантизации остаются в исходном типе файла.
FIXED_GROUP_LABEL = "прочее"


def _gb(b: float) -> str:
    return "%.3f" % (b / GB)


def _pct(part: int, total: int) -> str:
    return "%.1f%%" % (part / total * 100.0 if total else 0.0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 estimate_tier.py",
        description="Оценка размера GGUF-модели заданного tier'а лестницы "
                    "mix-квантов (по метаданным, без деквантизации)",
    )
    ap.add_argument("model",
                    help="GGUF-файл (BF16/F16/F32 или любой квант, включая mix)")
    ap.add_argument("--tier", type=int, required=True,
                    choices=range(1, N_TIERS + 1),
                    help="ступень лестницы 1..15 (1 ~ всё q8_0, 15 ~ всё iq1_s)")
    ap.add_argument("--breakdown", action="store_true",
                    help="детализация по юнитам-вёдрам рецепта")
    ap.add_argument("--min-bytes", type=int, default=None,
                    help="переопределить S_min (всё iq1_s), байты")
    ap.add_argument("--max-bytes", type=int, default=None,
                    help="переопределить S_max (всё q8_0), байты")
    return ap


def type_distribution(model, recipe, cls) -> list:
    """[(тип, байты)] — квантуемый вес в назначенных рецептом типах (с учётом
    fallback'а llama-quantize — физические типы итогового файла), тензоры вне
    вёдер — в исходном типе файла, кроме квантуемого веса MTP-блока на
    ступенях 7–14 (политика ступени, recipe.mtp)."""
    dist = {}
    for key, ty in recipe.assignment.items():
        for t in cls.buckets[key].tensors:
            if ty is None:
                # ведро в исходном типе (роутер по умолчанию)
                dist[t.ggml_type] = dist.get(t.ggml_type, 0) + t.n_bytes
                continue
            pty = physical_type(model.arch, t.name, ty)
            dist[pty] = dist.get(pty, 0) + quant_bytes(t.n_elements, pty)
    for t in cls.fixed:
        ty = recipe.mtp.get(t.name)
        if ty is not None:
            pty = physical_type(model.arch, t.name, ty)
            dist[pty] = dist.get(pty, 0) + quant_bytes(t.n_elements, pty)
        else:
            dist[t.ggml_type] = dist.get(t.ggml_type, 0) + t.n_bytes
    return sorted(dist.items(), key=lambda kv: -kv[1])


def group_distribution(recipe, cls) -> list:
    """[(группа, байты)] — attn/exps_gu/exps_d/shexp/embed/прочее."""
    dist = {}
    for key, ty in recipe.assignment.items():
        g = cls.buckets[key].group
        dist[g] = dist.get(g, 0) + recipe.unit_bytes[key]
    if recipe.fixed_bytes:
        dist[FIXED_GROUP_LABEL] = dist.get(FIXED_GROUP_LABEL, 0) + recipe.fixed_bytes
    if recipe.mtp_bytes:
        # квантуемый вес MTP-блока (ступени 7–14) — вне групп
        dist[FIXED_GROUP_LABEL] = dist.get(FIXED_GROUP_LABEL, 0) + recipe.mtp_bytes
    order = [g for g in GROUP_ORDER if g in dist]
    order += [g for g in sorted(dist) if g not in order]
    return [(g, dist[g]) for g in order]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not os.path.isfile(args.model):
        sys.exit("ошибка: файл модели не найден: %s" % args.model)

    # Рецепт ступени по одним только метаданным GGUF: исходный квант роли
    # не играет — размер считается по n_elements и блочной структуре типов.
    model = read_gguf_meta(args.model)
    cls = classify(model)
    s_min, s_max = compute_anchors(model, cls)
    if args.min_bytes is not None:
        s_min = args.min_bytes
    if args.max_bytes is not None:
        s_max = args.max_bytes
    # Дефолтный override роутера (ступени 9–14 — q8_0): таблица должна
    # соответствовать фактически собираемому рецепту (quantize_tier.py).
    recipe = fit_recipe(model, s_min, s_max, tier=args.tier, cls=cls)
    apply_default_router_override(recipe, cls)

    est = recipe.estimated_bytes

    quantized = sum(len(b.tensors) for b in cls.buckets.values())
    print("модель: %s" % args.model)
    print("arch: %s, блоков: %d (+%d MTP/NextN), тензоров: %d "
          "(квантуется %d, вне квантизации %d)"
          % (model.arch, model.base_block_count, model.nextn_layers,
             len(model.tensors), quantized, len(cls.fixed)))
    print("S_min (всё iq1_s): %s ГиБ   S_max (всё q8_0): %s ГиБ"
          % (_gb(s_min), _gb(s_max)))
    if has_fallback(model.arch):
        print("внимание: ffn_down_exps этой архитектуры квантизуется "
              "llama-quantize с fallback (q6_k→q8_0, q5_k→q5_1, q4_k→q5_0, "
              "q3_k/q2_k→q4_0, iq*→iq4_nl) — оценка учитывает физические типы")
    print()
    print("ступень %d" % args.tier)
    print("  предсказанный размер:   %s ГиБ" % _gb(est))

    # ------------------------------------------------ распределение по типам --
    print()
    print("распределение по типам квантов:")
    print("  %-9s %14s %10s %7s" % ("тип", "байт", "ГиБ", "доля"))
    for ty, b in type_distribution(model, recipe, cls):
        print("  %-9s %14d %10s %7s"
              % (ty, b, _gb(b), _pct(b, est)))

    # -------------------------------------------- распределение по группам ----
    print()
    print("распределение по группам тензоров:")
    print("  %-9s %14s %10s %7s" % ("группа", "байт", "ГиБ", "доля"))
    for g, b in group_distribution(recipe, cls):
        print("  %-9s %14d %10s %7s" % (g, b, _gb(b), _pct(b, est)))

    # ------------------------------------------- breakdown по юнитам-вёдрам ---
    if args.breakdown:
        print()
        print("юниты-вёдра:")
        print("  %-14s %-8s %-9s %14s %7s %9s"
              % ("ведро", "группа", "тип", "байт", "доля", "тензоров"))
        for key in sorted(recipe.assignment):
            ty = recipe.assignment[key]
            b = recipe.unit_bytes[key]
            print("  %-14s %-8s %-9s %14d %7s %9d"
                  % (key, cls.buckets[key].group, ty, b, _pct(b, est),
                     len(recipe.buckets[key])))
        n_fixed = len(cls.fixed) - len(recipe.mtp)
        print("  %-14s %-8s %-9s %14d %7s %9d"
              % ("(fixed)", "-", "F32/иное", recipe.fixed_bytes,
                 _pct(recipe.fixed_bytes, est), n_fixed))
        if recipe.mtp:
            print("  %-14s %-8s %-9s %14d %7s %9d"
                  % ("(mtp)", "-", "/".join(sorted(set(recipe.mtp.values()))),
                     recipe.mtp_bytes, _pct(recipe.mtp_bytes, est),
                     len(recipe.mtp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
