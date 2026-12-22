#!/usr/bin/env python3
"""Пакетная квантизация GGUF-модели в набор ступеней лестницы mix-квантов.

Использование:
    python3 batch_quantize.py <model.gguf> [--from N] [--to N]
                              [--imatrix FILE] [--kld base_logits.kld]
                              [--dataset FILE] [--out DIR] [--bin DIR]
    python3 batch_quantize.py [--out DIR] [--from N] [--to N] --readme-only

Для каждой ступени N из диапазона --from..--to (по умолчанию все 15) генерируется
рецепт пакетом mapex2 и запускается llama-quantize (через переиспользуемые
функции quantize_tier.py, с теми же запретами imatrix-типов: если рецепт
ступени содержит iq2_xxs/iq2_xs/iq3_xxs/iq1_m/iq1_s/q2_k, а --imatrix не задан,
весь запуск отказывает ДО квантизации). Итог — папка --out:

    <имя модели>-TierN.gguf   по одному файлу на ступень
    README.md                 таблица tier / файл / размер / KLD
    size-kld.png              график размер ↔ KLD (если KLD измерялся)
    kld.json                  измеренные KLD-значения по ступеням
    logs/TierN.kld.log        логи llama-perplexity

Идемпотентность: прогоны длинные (десятки минут на ступень для 12B), поэтому
повторный запуск досчитывает недостающее — уже существующий tier-файл не
переквантизуется, ступень с готовым KLD в kld.json (или Mean KLD в логе) не
прогоняется повторно. Исключение: если tier-файл был пересоздан в ЭТОМ
запуске (файла не было на диске), его KLD при заданном --kld пересчитывается
всегда — прежнее значение из kld.json (относившееся к удалённому файлу)
игнорируется и перезаписывается новым прогоном. Режим --readme-only вообще
не квантизует: он пересобирает README.md и график из уже существующей папки — например, чтобы дополнить KLD
после ручного прогона (значения подкладываются в kld.json: {"14": 1.2345} или
{"14": {"kld": 1.2345, "kld_unc": 0.0123}}).

Замер KLD — по методике AGENTS.md (llama-perplexity --kl-divergence против
base_logits.kld, -ngl 99, без -c). Датасет задаётся только явно: --dataset
FILE или переменная окружения MAPEX2_DATASET — при --kld без того или другого
скрипт отказывает до запуска прогонов. Микс подаётся с самого итогового файла ступени: он уже содержит все
тензоры в типах рецепта, поэтому такой прогон эквивалентен варианту
``-m <bf16> --tensor-variants <rules>`` (замеру микса из variant-файлов) и
дополнительно учитывает фактические fallback-типы llama-quantize.

Взаимодействие с HuggingFace (download/upload) в скрипт не входит и добавляется
отдельным заданием; логика квантизации от HF-логики не смешивается.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime

from mapex2.gguf_meta import read_gguf_meta
from mapex2.groups import classify
from mapex2.tiers import GB, N_TIERS

from quantize_tier import (check_imatrix, prepare_recipe, quantize_with_recipe,
                           resolve_binary)

# Переменная окружения с датасетом для KLD-прогонов (приоритет ниже --dataset,
# дефолтного пути нет) — в стиле MAPEX2_GGUF_PY.
DATASET_ENV = "MAPEX2_DATASET"

TIER_FILE_RE = re.compile(r"^(.*)-Tier(\d+)\.gguf$")

# Разбор summary llama-perplexity — по образцу log_result.py источника.
KLD_RES = [
    re.compile(r"Mean\s+KLD\s*:\s*([0-9]+\.[0-9]+)"),
    re.compile(r"KL divergence[^0-9\n]*([0-9]+\.[0-9]+)"),
    re.compile(r"Cumulative KL divergence[^0-9\n]*([0-9]+\.[0-9]+)"),
]
KLD_UNC_RE = re.compile(
    r"Mean\s+KLD\s*:\s*[0-9]+\.[0-9]+\s*[±±]\s*([0-9]+\.[0-9]+)")
PPL_RE = re.compile(r"Mean\s+PPL\(Q\)\s*:\s*([0-9]+\.[0-9]+)")


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def parse_kld_log(path: str):
    """(kld, kld_unc, ppl) из лога llama-perplexity --kl-divergence."""
    kld = kld_unc = ppl = None
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if kld is None:
                    for rx in KLD_RES:
                        m = rx.search(line)
                        if m:
                            kld = float(m.group(1))
                            break
                if kld_unc is None:
                    m = KLD_UNC_RE.search(line)
                    if m:
                        kld_unc = float(m.group(1))
                if ppl is None:
                    m = PPL_RE.search(line)
                    if m:
                        ppl = float(m.group(1))
    except OSError:
        pass
    return kld, kld_unc, ppl


def load_kld(path: str) -> dict:
    """kld.json папки: {\"<tier>\": число | {kld, kld_unc, ppl, ...}}."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError) as e:
        print("предупреждение: kld.json не прочитан (%s)" % e, file=sys.stderr)
        return {}


def save_kld(path: str, doc: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def kld_value(entry):
    """KLD из записи kld.json: число или словарь с ключом kld."""
    if isinstance(entry, (int, float)):
        return float(entry), None
    if isinstance(entry, dict) and isinstance(entry.get("kld"), (int, float)):
        unc = entry.get("kld_unc")
        return float(entry["kld"]), float(unc) if unc is not None else None
    return None, None


def run_kld(perplexity: str, tier_file: str, base_kld: str, dataset: str,
            log_path: str):
    """Прогон KLD ступени по методике AGENTS.md; возвращает (kld, kld_unc, ppl)."""
    cmd = [perplexity, "-m", tier_file, "-f", dataset,
           "--kl-divergence", "--kl-divergence-base", base_kld, "-ngl", "99"]
    print("[%s] запуск KLD: %s" % (_now(), " ".join(cmd)))
    sys.stdout.flush()
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    kld, kld_unc, ppl = parse_kld_log(log_path)
    if proc.returncode != 0 or kld is None:
        print("предупреждение: KLD-прогон не удался (rc=%d), лог: %s"
              % (proc.returncode, log_path), file=sys.stderr)
        return None, None, None
    return kld, kld_unc, ppl


# ------------------------------------------------------------------ README ---

def build_plot(out_dir: str, rows: list) -> str:
    """График размер ↔ KLD; возвращает имя png или None."""
    pts = [(r["size"] / GB, r["kld"], r["kld_unc"], r["tier"])
           for r in rows if r["kld"] is not None]
    if len(pts) < 2:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print("предупреждение: график не построен, matplotlib недоступен (%s)" % e,
              file=sys.stderr)
        return None
    pts.sort()  # по размеру
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(xs, ys, "-", color="#4477aa", zorder=2)
    ax.scatter(xs, ys, s=45, color="#4477aa", zorder=3)
    for x, y, unc, tier in pts:
        label = "T%d" % tier
        if unc:
            label += "\n%.4g ± %.2g" % (y, unc)
        ax.annotate(label, (x, y), textcoords="offset points",
                    xytext=(8, 6), fontsize=9)
    ax.set_xlabel("размер файла, ГиБ")
    ax.set_ylabel("KLD (Mean KLD)")
    ax.set_title("Размер ↔ KLD по ступеням лестницы")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    png = "size-kld.png"
    fig.savefig(os.path.join(out_dir, png), dpi=150)
    plt.close(fig)
    return png


def build_readme(out_dir: str, stem: str, rows: list, png: str, args) -> None:
    """README.md папки: таблица ступеней (+ график, если построен)."""
    have_kld = any(r["kld"] is not None for r in rows)
    lines = []
    lines.append("# %s — лестница mAPEX2-квантов" % stem)
    lines.append("")
    if args.model:
        lines.append("Исходная модель: `%s`" % args.model)
    lines.append("Ступени: %d–%d из %d. Сгенерировано batch_quantize.py, %s."
                 % (min(r["tier"] for r in rows), max(r["tier"] for r in rows),
                    N_TIERS, datetime.now().strftime("%Y-%m-%d %H:%M")))
    if args.readme_only:
        lines.append("")
        lines.append("Режим --readme-only: README пересобран из готовой папки "
                     "(файлы ступеней на диске, KLD — из `kld.json`).")
    lines.append("")
    lines.append("| tier | файл | размер, ГиБ |" +
                 (" KLD |" if have_kld else ""))
    lines.append("|---:|---|---:|" + ("---:|" if have_kld else ""))
    for r in sorted(rows, key=lambda r: r["tier"]):
        row = "| %d | `%s` | %.3f |" % (r["tier"], r["file"], r["size"] / GB)
        if have_kld:
            if r["kld"] is None:
                row += " — |"
            elif r["kld_unc"] is not None:
                row += " %.4f ± %.4f |" % (r["kld"], r["kld_unc"])
            else:
                row += " %.4f |" % r["kld"]
        lines.append(row)
    if png:
        lines.append("")
        lines.append("![Size-KLD](%s)" % png)
    lines.append("")
    lines.append("Квантование — mAPEX2 (per-tensor mix по 15-ступенчатой "
                 "шкале), пакет mapex2 + llama-quantize "
                 "(`--tensor-type-file`).%s"
                 % (" KLD измерен `llama-perplexity --kl-divergence` против "
                    "`base_logits.kld`" +
                    (", датасет `%s`" % args.dataset
                     if args.dataset else "") + "."
                    if have_kld else ""))
    lines.append("")

    path = os.path.join(out_dir, "README.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("README.md: %s" % path)


# -------------------------------------------------------------------- modes ---

def find_tier_files(out_dir: str, stem: str = None):
    """Готовые tier-файлы папки: {tier: (stem, путь)}; при заданном stem —
    только его файлы."""
    found = {}
    for name in sorted(os.listdir(out_dir)):
        m = TIER_FILE_RE.match(name)
        if not m:
            continue
        if stem is not None and m.group(1) != stem:
            continue
        found[int(m.group(2))] = (m.group(1), os.path.join(out_dir, name))
    return found


def readme_only_mode(args) -> int:
    """Пересборка README.md/графика из готовой папки, без квантизации."""
    if not os.path.isdir(args.out):
        sys.exit("ошибка: папка вывода не найдена: %s" % args.out)
    stem = None
    if args.model:
        stem = re.sub(r"\.gguf$", "", os.path.basename(args.model))
    files = find_tier_files(args.out, stem)
    if not files:
        sys.exit("ошибка: в %s нет файлов вида <модель>-TierN.gguf" % args.out)
    stems = {s for s, _ in files.values()}
    if len(stems) > 1:
        sys.exit("ошибка: в папке несколько моделей (%s); укажите исходный "
                 "GGUF модели" % ", ".join(sorted(stems)))
    stem = stems.pop()

    kld_doc = load_kld(os.path.join(args.out, "kld.json"))
    rows = []
    for tier, (_, path) in sorted(files.items()):
        if not args.from_tier <= tier <= args.to_tier:
            continue
        kld, unc = kld_value(kld_doc.get(str(tier)))
        rows.append({"tier": tier, "file": os.path.basename(path),
                     "size": os.path.getsize(path),
                     "kld": kld, "kld_unc": unc})
    if not rows:
        sys.exit("ошибка: в диапазоне %d–%d нет готовых tier-файлов"
                 % (args.from_tier, args.to_tier))
    print("режим --readme-only: %d ступеней, KLD из kld.json" % len(rows))
    png = build_plot(args.out, rows)
    if png:
        print("график: %s" % os.path.join(args.out, png))
    build_readme(args.out, stem, rows, png, args)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dataset is None:
        args.dataset = os.environ.get(DATASET_ENV)
    if args.readme_only:
        return readme_only_mode(args)

    if not args.model:
        sys.exit("ошибка: не задан исходный GGUF-файл модели")
    if not os.path.isfile(args.model):
        sys.exit("ошибка: файл модели не найден: %s" % args.model)
    if not 1 <= args.from_tier <= args.to_tier <= N_TIERS:
        sys.exit("ошибка: диапазон ступеней %d–%d вне 1..%d"
                 % (args.from_tier, args.to_tier, N_TIERS))
    if args.kld is not None and not os.path.isfile(args.kld):
        sys.exit("ошибка: файл base_logits.kld не найден: %s" % args.kld)
    if args.kld is None and args.dataset is not None:
        print("предупреждение: --dataset задан, но KLD не измеряется "
              "(нет --kld)", file=sys.stderr)
    if args.kld is not None and args.dataset is None:
        sys.exit("ошибка: задан --kld, но датасет не задан: укажите "
                 "--dataset FILE или переменную окружения %s"
                 % DATASET_ENV)

    quantizer = resolve_binary(args.bin, "llama-quantize")
    perplexity = (resolve_binary(args.bin, "llama-perplexity")
                  if args.kld is not None else None)

    stem = re.sub(r"\.gguf$", "", os.path.basename(args.model))
    if args.out is None:
        args.out = os.path.join(os.path.dirname(os.path.abspath(args.model)),
                                stem + "-tiers")
    os.makedirs(args.out, exist_ok=True)
    logs_dir = os.path.join(args.out, "logs")
    if args.kld is not None:
        os.makedirs(logs_dir, exist_ok=True)
    kld_path = os.path.join(args.out, "kld.json")
    kld_doc = load_kld(kld_path)

    print("модель: %s" % args.model)
    print("архитектура: %s" % read_gguf_meta(args.model).arch)
    print("ступени: %d–%d, папка вывода: %s" % (args.from_tier, args.to_tier,
                                                args.out))

    # Рецепты всех ступеней и проверка imatrix — до запуска квантизации:
    # если хоть одной ступени нужен imatrix, а он не задан, отказываем весь
    # запуск целиком, не квантизуя ни одну ступень.
    recipes = {}
    for tier in range(args.from_tier, args.to_tier + 1):
        _, _, recipes[tier] = prepare_recipe(args.model, tier)
        check_imatrix(recipes[tier], args.imatrix)

    failed = []
    for tier in range(args.from_tier, args.to_tier + 1):
        recipe = recipes[tier]
        label = "T%d" % tier
        out_file = os.path.join(args.out, "%s-Tier%d.gguf" % (stem, tier))
        print()
        print("[%s] === %s: ступень %d, оценка mapex2 %.3f ГиБ ==="
              % (_now(), label, tier, recipe.estimated_gb))
        sys.stdout.flush()

        regenerated = False
        if os.path.isfile(out_file) and os.path.getsize(out_file) > 0:
            print("[%s] файл уже готов, пропуск квантизации: %s"
                  % (label, out_file))
        else:
            regenerated = True
            try:
                quantize_with_recipe(recipe, args.model, out_file, quantizer,
                                     imatrix=args.imatrix, label=label)
            except SystemExit as e:
                print("ошибка: квантизация ступени %d не удалась: %s"
                      % (tier, e), file=sys.stderr)
                failed.append(tier)
                continue
            if not (os.path.isfile(out_file) and os.path.getsize(out_file) > 0):
                print("ошибка: выходной файл не создан: %s" % out_file,
                      file=sys.stderr)
                failed.append(tier)
                continue
            print("[%s] готово: %s (%.3f ГиБ)"
                  % (label, out_file, os.path.getsize(out_file) / GB))
        sys.stdout.flush()

        if args.kld is None:
            continue
        entry = kld_doc.get(str(tier))
        kld, kld_unc = kld_value(entry)
        if regenerated:
            # Файл ступени пересоздан в этом запуске: прежние значения
            # (kld.json, старый лог) относятся к удалённому файлу — не годятся.
            if kld is not None:
                print("предупреждение: %s пересоздан, прежнее KLD из kld.json "
                      "игнорируется, будет новый прогон"
                      % os.path.basename(out_file), file=sys.stderr)
            kld = kld_unc = None
        elif kld is None:
            log_path = os.path.join(logs_dir, "Tier%d.kld.log" % tier)
            kld, kld_unc, _ = parse_kld_log(log_path) if os.path.isfile(
                log_path) else (None, None, None)
        if kld is None:
            kld, kld_unc, _ = run_kld(perplexity, out_file, args.kld,
                                      args.dataset,
                                      os.path.join(logs_dir,
                                                   "Tier%d.kld.log" % tier))
            if kld is not None:
                rec = {"kld": kld}
                if kld_unc is not None:
                    rec["kld_unc"] = kld_unc
                kld_doc[str(tier)] = rec
                save_kld(kld_path, kld_doc)
            elif regenerated:
                # Прогон не удался: устаревшую запись оставлять нельзя,
                # иначе README покажет KLD от старого файла.
                if kld_doc.pop(str(tier), None) is not None:
                    save_kld(kld_path, kld_doc)
        if kld is not None:
            msg = "[%s] KLD: %.4f" % (label, kld)
            if kld_unc is not None:
                msg += " ± %.4f" % kld_unc
            print(msg)
        sys.stdout.flush()

    # ---------------------------------------------------------- README.md ---
    rows = []
    for tier in range(args.from_tier, args.to_tier + 1):
        out_file = os.path.join(args.out, "%s-Tier%d.gguf" % (stem, tier))
        if not os.path.isfile(out_file):
            continue
        kld, unc = kld_value(kld_doc.get(str(tier)))
        rows.append({"tier": tier, "file": os.path.basename(out_file),
                     "size": os.path.getsize(out_file),
                     "kld": kld, "kld_unc": unc})
    if not rows:
        print("ошибка: ни одна ступень не квантизована, README не пишется",
              file=sys.stderr)
        return 1
    png = build_plot(args.out, rows)
    if png:
        print("график: %s" % os.path.join(args.out, png))
    build_readme(args.out, stem, rows, png, args)

    if failed:
        print()
        print("не удалось квантизовать ступени: %s"
              % ", ".join(str(t) for t in failed), file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 batch_quantize.py",
        description="Пакетная квантизация GGUF в набор ступеней лестницы "
                    "mix-квантов (+README.md и график размер↔KLD)")
    ap.add_argument("model", nargs="?", default=None,
                    help="исходный GGUF (BF16/F16/F32); в режиме --readme-only "
                         "не обязателен")
    ap.add_argument("--from", dest="from_tier", type=int, default=1,
                    metavar="N",
                    help="первая ступень диапазона (по умолчанию 1)")
    ap.add_argument("--to", dest="to_tier", type=int, default=N_TIERS,
                    metavar="N",
                    help="последняя ступень диапазона (по умолчанию %d)"
                         % N_TIERS)
    ap.add_argument("--imatrix", default=None, metavar="FILE",
                    help="файл importance matrix для i-квантов и q2_k")
    ap.add_argument("--kld", default=None, metavar="BASE_LOGITS",
                    help="base_logits.kld для замера KLD каждой ступени "
                         "(llama-perplexity --kl-divergence); без него "
                         "колонка KLD в README не пишется")
    ap.add_argument("--dataset", default=None, metavar="FILE",
                    help="датасет для KLD-прогонов; задаётся только явно: "
                         "флагом или переменной окружения %s — обязателен "
                         "при --kld" % DATASET_ENV)
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="папка результата (по умолчанию <модель>-tiers "
                         "рядом с исходником)")
    ap.add_argument("--bin", default=None, metavar="DIR",
                    help="каталог с llama-quantize / llama-perplexity; "
                         "по умолчанию берётся из переменной окружения "
                         "MAPEX2_BIN_DIR, а если и она не задана — bare-имена "
                         "бинарников ищутся в PATH")
    ap.add_argument("--readme-only", action="store_true",
                    help="не квантизовать: пересобрать README.md и график из "
                         "уже существующей папки (KLD берётся из kld.json)")
    return ap


if __name__ == "__main__":
    sys.exit(main())
