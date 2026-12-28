#!/usr/bin/env python3
"""Квантизация GGUF-модели по рецепту ступени лестницы mix-квантов.

Использование:
    python3 quantize_tier.py <model.gguf> --tier N [--imatrix FILE]
                             [--output PATH] [--dry-run] [--bin DIR]

Скрипт генерирует рецепт ступени N пакетом mapex2 (по метаданным GGUF, без
деквантизации), пишет временный tensor-type-file и запускает:

    llama-quantize --tensor-type-file <file> [--imatrix <file>] <src> <out> q8_0

Позиционный тип q8_0 — базовый: все квантуемые тензоры перечислены в
tensor-type-file явно — вёдра рецепта в назначенных типах, а квантуемые
тензоры вне вёдер (MTP/NextN-слой и прочие вне групп) закреплены в своём
исходном ggml-типе (AGENTS.md: MTP/NextN не квантуется). Имена в файле
экранированы и анкорены (^...$): llama-quantize сопоставляет строки
regex_search'ом подстрочно, без якорей «output.weight=iq1_s» подстрочно
совпадал бы с MTP-тензором «blk.40.attn_output.weight».

Ступень 15 — тернарный квант («ternary v2», Prism PTQ1_0): фиксированный
рецепт (gate/up эксперты -> PTQ1_0, down-эксперты -> IQ2_XXS, attn/ssm/
shexp/embed -> Q4_K, MTP-слой -> эксперты PTQ1_0 + остальное Q4_K). Перед
квантизацией исходник фолдуется блоком Walsh–Hadamard
(gguf.scripts.gguf_hadamard_fold из репозитория llama.cpp — путь к gguf-py
берётся из MAPEX2_GGUF_PY или из каталога бинарника --bin): PTQ1_0 требует
метаданных prism.hadamard.*. Бинарник без поддержки PTQ1_0 (dry-run с этим
типом падает) — предупреждение и отказ ступени с ненулевым кодом: обычная
llama.cpp модель с PTQ1_0 считает неправильно. Тернарная ступень требует
--imatrix (PTQ1_0 и IQ2_XXS — imatrix-обязательные).

Если рецепт содержит imatrix-обязательные типы (ptq1_0, iq2_xxs, iq2_xs,
iq3_xxs, iq1_m, iq1_s, а также q2_k по регламенту проекта), а --imatrix не
задан — скрипт отказывает ДО запуска квантизации: квант без imatrix не
создаётся никогда. --dry-run передаёт --dry-run в llama-quantize: печатается
предсказанный mapex2 размер и итоговый размер llama-quantize, файл не
создаётся (фолдинг при --dry-run не выполняется — на размер не влияет).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

from mapex2.gguf_meta import GGUF_PY_PATH_ENV, read_gguf_meta
from mapex2.groups import classify
from mapex2.recipes import (TQ_FOLD_BLOCK_SIZE, TQ_FOLD_SIGN_MODE, TQ_TYPE,
                            fit_recipe, ternary_recipe,
                            ternary_fold_pattern, tensor_type_file)
from mapex2.tiers import GB, N_TIERS, TERNARY_TIER, compute_anchors

# Переменная окружения с каталогом llama-бинарников (приоритет ниже --bin,
# выше PATH) — в стиле MAPEX2_GGUF_PY.
BIN_DIR_ENV = "MAPEX2_BIN_DIR"

# Базовый (позиционный) тип llama-quantize: всё, что не покрыто
# tensor-type-file, деградирует в q8_0.
BASE_TYPE = "q8_0"

# ggml-типы, для которых llama-quantize требует importance matrix
# (тернарный Prism-тип, i-кванты и q2_k по регламенту проекта).
IMATRIX_REQUIRED_TYPES = ("ptq1_0", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs",
                          "iq3_xxs", "q2_k")

QUANT_SIZE_RE = re.compile(r"quant size\s*=\s*([0-9.]+)\s*MiB")


def _gb(b: float) -> str:
    return "%.3f" % (b / GB)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 quantize_tier.py",
        description="Квантизация GGUF по рецепту ступени лестницы mix-квантов",
    )
    ap.add_argument("model", help="исходный GGUF-файл (BF16/F16/F32)")
    ap.add_argument("--tier", type=int, required=True,
                    choices=range(1, N_TIERS + 1),
                    help="ступень лестницы 1..15 (1 ~ всё q8_0, "
                         "15 — тернарный квант PTQ1_0)")
    ap.add_argument("--imatrix", default=None,
                    help="файл importance matrix для i-квантов и q2_k")
    ap.add_argument("--output", default=None,
                    help="путь результата (по умолчанию <модель>.t<N>.gguf "
                         "рядом с исходником; при --dry-run не создаётся)")
    ap.add_argument("--dry-run", action="store_true",
                    help="передать --dry-run в llama-quantize: только расчёт "
                         "размера, без создания файла")
    ap.add_argument("--bin", default=None, metavar="DIR",
                    help="каталог с llama-quantize (и llama-perplexity); "
                         "по умолчанию берётся из переменной окружения %s, "
                         "а если и она не задана — bare-имена бинарников "
                         "ищутся в PATH" % BIN_DIR_ENV)
    return ap


def resolve_binary(bin_dir, name: str) -> str:
    """Путь к llama-бинарнику: --bin DIR → MAPEX2_BIN_DIR → PATH.

    Если бинарник не найден — sys.exit с внятной ошибкой и подсказкой про
    --bin DIR и переменную окружения.
    """
    if bin_dir is not None:
        path = os.path.join(bin_dir, name)
        if not os.path.isfile(path):
            sys.exit("ошибка: %s не найден в каталоге %s (задан --bin); "
                     "укажите каталог с бинарниками llama.cpp" % (name, bin_dir))
        return path
    env_dir = os.environ.get(BIN_DIR_ENV)
    if env_dir:
        path = os.path.join(env_dir, name)
        if not os.path.isfile(path):
            sys.exit("ошибка: %s не найден в каталоге %s (переменная %s); "
                     "задайте --bin DIR или исправьте %s"
                     % (name, env_dir, BIN_DIR_ENV, BIN_DIR_ENV))
        return path
    found = shutil.which(name)
    if found:
        return found
    sys.exit("ошибка: %s не найден в PATH; задайте --bin DIR (каталог с "
             "бинарниками llama.cpp) или переменную окружения %s"
             % (name, BIN_DIR_ENV))


def check_imatrix(recipe, imatrix_path: str) -> None:
    """Отказ ДО квантизации, если рецепту нужен imatrix, а он не задан."""
    if imatrix_path is not None:
        if not os.path.isfile(imatrix_path):
            sys.exit("ошибка: файл imatrix не найден: %s" % imatrix_path)
        return
    offenders = {}  # тип -> [имена тензоров]
    for key, ty in sorted(recipe.assignment.items()):
        if ty in IMATRIX_REQUIRED_TYPES:
            offenders.setdefault(ty, []).extend(recipe.buckets.get(key, [key]))
    if not offenders:
        return
    print("ошибка: рецепт ступени содержит типы, требующие imatrix, "
          "но --imatrix не задан.", file=sys.stderr)
    print("Квант без imatrix не запускался. Снимите imatrix на калибровочном "
          "датасете и передайте его через --imatrix FILE.", file=sys.stderr)
    for ty in IMATRIX_REQUIRED_TYPES:
        if ty in offenders:
            names = offenders[ty]
            print("  %s: %d тензоров, например: %s%s"
                  % (ty, len(names), ", ".join(names[:3]),
                     " ..." if len(names) > 3 else ""), file=sys.stderr)
    sys.exit(2)


def run_quantize(cmd: list, dry_run: bool):
    """Запуск llama-quantize; для --dry-run возвращает его вывод."""
    if dry_run:
        proc = subprocess.run(cmd, text=True,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
        sys.stdout.write(proc.stdout)
        if proc.returncode != 0:
            sys.exit(proc.returncode)
        return proc.stdout
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        sys.exit(proc.returncode)
    return None


def prepare_recipe(model_path: str, tier: int):
    """Рецепт ступени tier по метаданным GGUF: (model, cls, recipe).

    Пакет mapex2 работает по одним только метаданным GGUF, исходный квант
    файла роли не играет. Ступень TERNARY_TIER (15) — фиксированный тернарный
    рецепт (Prism PTQ1_0, см. mapex2.recipes.ternary_recipe). Используется и
    пакетным скриптом batch_quantize.py.
    """
    model = read_gguf_meta(model_path)
    cls = classify(model)
    s_min, s_max = compute_anchors(model, cls)
    if tier == TERNARY_TIER:
        recipe = ternary_recipe(model, cls, s_min, s_max)
    else:
        recipe = fit_recipe(model, s_min, s_max, tier=tier, cls=cls)
    return model, cls, recipe


def resolve_gguf_py(quantizer: str) -> str:
    """Каталог gguf-py репозитория llama.cpp (для gguf.scripts.*): из
    MAPEX2_GGUF_PY, иначе — соседний с бинарником чекаут
    (<bin>/../../gguf-py)."""
    env = os.environ.get(GGUF_PY_PATH_ENV)
    candidates = []
    if env:
        candidates.append(env)
    # <репозиторий>/build/bin/llama-quantize -> <репозиторий>/gguf-py
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(quantizer))))
    candidates.append(os.path.join(root, "gguf-py"))
    for cand in candidates:
        if os.path.isfile(os.path.join(
                cand, "gguf", "scripts", "gguf_hadamard_fold.py")):
            return cand
    sys.exit("ошибка: не найден gguf.scripts.gguf_hadamard_fold (нужен для "
             "WHT-фолдинга тернарной ступени): задайте %s=<путь к каталогу "
             "gguf-py репозитория llama.cpp> или положите бинарники рядом с "
             "чек-outом (репозиторий/gguf-py)" % GGUF_PY_PATH_ENV)


def ternary_supported(quantizer: str, model_path: str) -> bool:
    """Поддерживает ли бинарник llama-quantize тип PTQ1_0: dry-run с позиционным
    типом ptq1_0 — бинарник без Prism-типов падает на разборе имени типа."""
    probe_out = model_path + ".ptq1_0-probe.gguf"
    cmd = [quantizer, "--dry-run", model_path, probe_out, TQ_TYPE]
    try:
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        print("предупреждение: проверка PTQ1_0 не удалась (%s)" % e,
              file=sys.stderr)
        return False
    if proc.returncode == 0:
        return True
    tail = (proc.stdout or "").strip().splitlines()[-3:]
    print("предупреждение: бинарник %s не поддерживает тип %s (dry-run с ним "
          "падает, rc=%d)%s" % (quantizer, TQ_TYPE, proc.returncode,
                                ": %s" % " | ".join(tail) if tail else ""),
          file=sys.stderr)
    return False


def check_ternary_source(model, label: str) -> bool:
    """Источник уже сфолднут WHT (есть prism.hadamard.version)?

    Да: сверить prism.hadamard.block_size/sign_mode с параметрами тернарного
    рецепта (TQ_FOLD_BLOCK_SIZE/TQ_FOLD_SIGN_MODE) — совпадают -> True
    (фолдинг пропускается, квантизуется источник как есть), не совпадают ->
    отказ до запуска квантизации: фолдинг с другими параметрами испортил бы
    уже сфолднутую модель, а квантизовать её этим рецептом нельзя.
    Нет ключа version -> False: обычный путь с фолдингом.
    """
    ph = model.prism_hadamard
    version = ph.get("prism.hadamard.version")
    if version is None:
        return False
    block_size = ph.get("prism.hadamard.block_size")
    sign_mode = ph.get("prism.hadamard.sign_mode")
    if block_size == TQ_FOLD_BLOCK_SIZE and sign_mode == TQ_FOLD_SIGN_MODE:
        print("[%s] источник уже сфолднут (prism.hadamard.version=%s, "
              "block_size=%s, sign_mode=%s) — фолдинг пропущен"
              % (label, version, block_size, sign_mode))
        return True
    sys.exit(
        "ошибка: источник уже сфолднут с другими параметрами WHT-фолдинга "
        "(prism.hadamard.version=%s, block_size=%s, sign_mode=%s): тернарный "
        "рецепт с block_size=%d/sign_mode=%s неприменим"
        % (version, block_size, sign_mode,
           TQ_FOLD_BLOCK_SIZE, TQ_FOLD_SIGN_MODE))


def fold_for_ternary(quantizer: str, model_path: str, folded_path: str,
                     label: str = "тернарная ступень") -> None:
    """WHT-фолдинг исходника под тернарную квантизацию: блок Walsh–Hadamard
    по экспертам базовых блоков (gguf.scripts.gguf_hadamard_fold, режим
    identity — без знаковой компенсации), пишет метаданные prism.hadamard.*.
    Без фолдинга PTQ1_0 запрещён: модель с Prism-типом без prism.hadamard.*
    считается неправильно."""
    gguf_py = resolve_gguf_py(quantizer)
    model = read_gguf_meta(model_path)
    pattern = ternary_fold_pattern(model)
    env = dict(os.environ, PYTHONPATH=gguf_py)
    cmd = [sys.executable, "-m", "gguf.scripts.gguf_hadamard_fold",
           model_path, folded_path, pattern,
           "--block-size", str(TQ_FOLD_BLOCK_SIZE),
           "--sign-mode", TQ_FOLD_SIGN_MODE]
    print()
    print("[%s] WHT-фолдинг (prism.hadamard.*): PYTHONPATH=%s %s"
          % (label, gguf_py, " ".join(cmd)))
    sys.stdout.flush()
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0 or not os.path.isfile(folded_path):
        sys.exit("ошибка: WHT-фолдинг не удался (rc=%d), фолд-файл: %s"
                 % (proc.returncode, folded_path))


def quantize_with_recipe(recipe, model_path: str, out_path: str, quantizer: str,
                         imatrix: str = None, dry_run: bool = False,
                         label: str = None) -> str:
    """Запуск llama-quantize по рецепту: временный tensor-type-file, команда,
    прогон. Для --dry-run возвращает вывод llama-quantize, иначе None.

    Тернарный рецепт (recipe.ternary): если в метаданных источника уже есть
    prism.hadamard.version (источник сфолднут), фолдинг пропускается —
    квантизуется источник как есть (параметры фолдинга сверяются с рецептом,
    несовпадение — отказ, см. check_ternary_source). Иначе перед квантизацией
    исходник фолдуется WHT (временный файл, удаляется после прогона); при
    --dry-run фолдинг пропускается — на расчёт размера не влияет.

    Отдельная функция — её же вызывает пакетный скрипт batch_quantize.py.
    """
    tier = recipe.tier
    folded = None
    src = model_path
    if recipe.ternary:
        name = label if label is not None else \
            ("ступень %d" % tier if tier is not None else "тернарный рецепт")
        already_folded = check_ternary_source(
            read_gguf_meta(model_path), name)
        if not already_folded and not dry_run:
            fd, folded = tempfile.mkstemp(prefix="mapex2-ternary-folded.",
                                          suffix=".gguf")
            os.close(fd)
            os.unlink(folded)  # путь под фолд-файл создаёт gguf_hadamard_fold
            src = folded
            try:
                fold_for_ternary(quantizer, model_path, folded, label=name)
            except BaseException:
                if folded is not None and os.path.isfile(folded):
                    os.unlink(folded)
                raise
    fd, typefile = tempfile.mkstemp(
        prefix=("tier%d." % tier) if tier is not None else "tier.",
        suffix=".tensor-types.txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(tensor_type_file(recipe))
        cmd = [quantizer]
        if dry_run:
            cmd.append("--dry-run")
        cmd += ["--tensor-type-file", typefile]
        if imatrix is not None:
            cmd += ["--imatrix", imatrix]
        cmd += [src, out_path, BASE_TYPE]

        name = label if label is not None else \
            ("ступень %d" % tier if tier is not None else "рецепт")
        print()
        print("[%s] запуск: %s" % (name, " ".join(cmd)))
        print("[%s] tensor-type-file: %s (%d тензоров)"
              % (name, typefile, sum(len(v) for v in recipe.buckets.values())))
        sys.stdout.flush()
        return run_quantize(cmd, dry_run)
    finally:
        os.unlink(typefile)
        if folded is not None and os.path.isfile(folded):
            os.unlink(folded)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not os.path.isfile(args.model):
        sys.exit("ошибка: файл модели не найден: %s" % args.model)
    quantizer = resolve_binary(args.bin, "llama-quantize")

    model, cls, recipe = prepare_recipe(args.model, args.tier)

    print("модель: %s" % args.model)
    print("arch: %s, S_min %s ГиБ, S_max %s ГиБ"
          % (model.arch, _gb(recipe.min_bytes), _gb(recipe.max_bytes)))
    print("рецепт ступени %d%s: оценка mapex2 %s ГиБ"
          % (args.tier, " (тернарный, PTQ1_0 + WHT-фолдинг)"
             if recipe.ternary else "", _gb(recipe.estimated_bytes)))
    for key in sorted(recipe.assignment):
        print("  %-14s %-8s (%d тензоров)"
              % (key, recipe.assignment[key], len(recipe.buckets[key])))

    check_imatrix(recipe, args.imatrix)

    if recipe.ternary and not ternary_supported(quantizer, args.model):
        print("ошибка: ступень %d (тернарная) требует llama-quantize с "
              "поддержкой Prism-типа %s — ступень пропущена; используйте "
              "специализированную сборку (atomic-llama-cpp-turboquant) через "
              "--bin DIR" % (args.tier, TQ_TYPE), file=sys.stderr)
        return 2

    if args.output is not None:
        out_path = args.output
    else:
        stem = re.sub(r"\.gguf$", "", args.model)
        out_path = "%s.t%d.gguf" % (stem, args.tier)

    captured = quantize_with_recipe(recipe, args.model, out_path, quantizer,
                                    imatrix=args.imatrix,
                                    dry_run=args.dry_run)

    if args.dry_run:
        m = QUANT_SIZE_RE.search(captured or "")
        if m:
            qz_bytes = float(m.group(1)) * 1024 * 1024
            print()
            print("итоговый размер llama-quantize: %.3f ГиБ; "
                  "оценка mapex2: %.3f ГиБ (расхождение %+.2f%%)"
                  % (qz_bytes / GB, recipe.estimated_bytes / GB,
                     (qz_bytes - recipe.estimated_bytes)
                     / recipe.estimated_bytes * 100.0))
        else:
            print("предупреждение: не удалось разобрать размер из вывода "
                  "llama-quantize", file=sys.stderr)
    else:
        if os.path.isfile(out_path):
            actual = os.path.getsize(out_path)
            print()
            print("готово: %s (%.3f ГиБ); предсказание mapex2 %.3f ГиБ "
                  "(расхождение %+.2f%%)"
                  % (out_path, actual / GB, recipe.estimated_bytes / GB,
                     (actual - recipe.estimated_bytes)
                     / recipe.estimated_bytes * 100.0))
        else:
            print("предупреждение: выходной файл не создан: %s"
                  % out_path, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
