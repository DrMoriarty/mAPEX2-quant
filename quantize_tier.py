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
тензоры вне вёдер закреплены отдельно: MTP/NextN-слой — по политике
ступени (AGENTS.md: MTP — bf16 до T6, q6_k с T7, q4_k с T12, тир 15 —
тернарный), прочие вне групп — в исходном ggml-типе. Имена в файле
экранированы и анкорены (^...$): llama-quantize сопоставляет строки
regex_search'ом подстрочно, без якорей «output.weight=iq1_s» подстрочно
совпадал бы с MTP-тензором «blk.40.attn_output.weight».

Дефолтный override роутера (решение по замерам router-override-report.md,
flint-v1.1): на ступенях 9–14 роутер ffn_gate_inp.weight квантизуется в
q8_0 (tg +2.5…+3.8% при KLD в пределах шума методики, файл меньше на
0.046–0.079 ГиБ); ступени 1–8 — пин роутера в исходном типе (F32); ступень
15 (тернарная) — фиксированный рецепт с F32-роутером, не затрагивается.
Явный --override router=... пользователя применяется после дефолта и
побеждает его.

Совместимость с ванильной llama.cpp: там строки tensor-type-file для
ffn_gate_inp игнорируются (тензор вне квантизации, фикс db2c80945
отсутствует). Перед сборкой рецепта с переопределённым роутером (дефолтным
или явным) делается dry-run-проба поддержки — как для PTQ1_0 на ступени 15:
два dry-run'а исходника, у одного роутер в tensor-type-file закреплён в
f32, у другого назначен q8_0. Если бинарник учитывает строки (размеры
проб различаются) — рецепт собирается как есть; если нет (размеры равны)
— предупреждение и фолбэк: вёдра роутера возвращаются в исходный тип
(F32-пин), оценка mapex2 пересчитывается — предсказание соответствует
фактически собираемому файлу в обоих случаях.

Ступень 15 — тернарный квант («ternary v2», Prism PTQ1_0): фиксированный
рецепт (gate/up эксперты -> PTQ1_0, down-эксперты -> IQ2_XXS, attn/ssm/
shexp/embed -> Q4_K, MTP-слой -> эксперты PTQ1_0 + остальное Q4_K).
Фолдинг выполняется на лету самим llama-quantize: в его команду добавляются
--fold=<паттерн экспертов базовых блоков> --fold-block-size 512 (встроенный
FWHT, identity-знаки, метаданные prism.hadamard.* пишутся бинарником; если
источник уже сфолднут — флаги не добавляются, квантизуется как есть).
Бинарник без поддержки PTQ1_0 (dry-run с этим типом падает) — предупреждение
и отказ ступени с ненулевым кодом: обычная llama.cpp модель с PTQ1_0 считает
неправильно. Тернарная ступень требует --imatrix (PTQ1_0 и IQ2_XXS —
imatrix-обязательные).

Если рецепт содержит imatrix-обязательные типы (ptq1_0, iq2_xxs, iq2_xs,
iq3_xxs, iq1_m, iq1_s, а также q2_k по регламенту проекта), а --imatrix не
задан — скрипт отказывает ДО запуска квантизации: квант без imatrix не
создаётся никогда. --dry-run передаёт --dry-run в llama-quantize: печатается
предсказанный mapex2 размер и итоговый размер llama-quantize, файл не
создаётся; флаги --fold/--fold-block-size при --dry-run передаются наравне —
фолдинг на размер тензора не влияет, но dry-run проверяет, что бинарник
принимает команду целиком).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

from mapex2.gguf_meta import read_gguf_meta
from mapex2.naming import clean_stem
from mapex2.groups import classify
from mapex2.recipes import (TQ_FOLD_BLOCK_SIZE, TQ_FOLD_SIGN_MODE, TQ_TYPE,
                            ROUTER_DEFAULT_TYPE, _anchored,
                            apply_default_router_override,
                            apply_group_override, fit_recipe,
                            revert_group_override, ternary_recipe,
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
    ap.add_argument("--override", action="append", default=[],
                    metavar="GROUP=TYPE",
                    help="переопределить тип группы вёдер ступени "
                         "(attn/exps_gu/exps_d/shexp/router/embed), например "
                         "--override shexp=iq4_xs или --override router=bf16 "
                         "(квантизация роутера ffn_gate_inp; fallback q8_0); "
                         "флаг можно повторять; на ступенях 9–14 роутер и так "
                         "по умолчанию q8_0 — явный override побеждает дефолт")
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
        proc = subprocess.run(cmd, text=True, errors="replace",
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
    рецепт (Prism PTQ1_0, см. mapex2.recipes.ternary_recipe); на шаблонных
    ступенях 9–14 применяется дефолтный override роутера (q8_0,
    mapex2.recipes.apply_default_router_override). Используется и пакетным
    скриптом batch_quantize.py.
    """
    model = read_gguf_meta(model_path)
    cls = classify(model)
    s_min, s_max = compute_anchors(model, cls)
    if tier == TERNARY_TIER:
        recipe = ternary_recipe(model, cls, s_min, s_max)
    else:
        recipe = fit_recipe(model, s_min, s_max, tier=tier, cls=cls)
        apply_default_router_override(recipe, cls)
    return model, cls, recipe


def router_overridden(recipe) -> bool:
    """Переопределён ли роутер рецепта (вёдра группы router не в пине)."""
    return any(ty is not None for key, ty in recipe.assignment.items()
               if key.startswith("router"))


# Кэш проб поддержки override роутера: (quantizer, model_path, имена) -> bool.
# Проба — два dry-run'а исходника; в batch-прогоне 15 ступеней она делается
# один раз.
_ROUTER_PROBE_CACHE = {}

ROUTER_PROBE_TIMEOUT = 600


def _probe_quant_size(quantizer: str, model_path: str, lines: list):
    """Dry-run llama-quantize с заданным tensor-type-file: итоговый размер
    (байты) или None (прогон не удался / размер не разобран)."""
    fd, typefile = tempfile.mkstemp(prefix="router-probe.",
                                    suffix=".tensor-types.txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("".join(line + "\n" for line in lines))
        probe_out = model_path + ".router-probe.gguf"
        cmd = [quantizer, "--dry-run", "--tensor-type-file", typefile,
               model_path, probe_out, BASE_TYPE]
        proc = subprocess.run(cmd, text=True, errors="replace",
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,
                              timeout=ROUTER_PROBE_TIMEOUT)
        if proc.returncode != 0:
            return None
        m = QUANT_SIZE_RE.search(proc.stdout or "")
        return float(m.group(1)) * 1024 * 1024 if m else None
    except (OSError, subprocess.TimeoutExpired) as e:
        print("предупреждение: проба поддержки override роутера не удалась (%s)"
              % e, file=sys.stderr)
        return None
    finally:
        os.unlink(typefile)


def router_override_supported(quantizer: str, model_path: str, cls) -> bool:
    """Учитывает ли бинарник строки tensor-type-file для ffn_gate_inp.

    В ванильной llama.cpp строки для ffn_gate_inp игнорируются (тензор вне
    квантизации, фикс db2c80945 отсутствует) — роутер остаётся в исходном
    типе. Проба (как для PTQ1_0 на ступени 15) — дифференциальный dry-run:
    два прогона исходника с позиционным типом q8_0, у одного роутер в
    tensor-type-file закреплён в f32, у другого назначен q8_0. Бинарник
    учитывает строки, если размеры проб различаются (q8_0 плотнее f32);
    равные размеры — строки игнорируются. Ошибка прогона трактуется как
    отсутствие поддержки (безопасный фолбэк — предсказание сходится с
    ванильным поведением). Результат кэшируется по бинарнику и модели.
    """
    router_names = sorted(t.name for b in cls.buckets.values()
                          if b.group == "router" for t in b.tensors)
    if not router_names:
        return True  # переопределять нечего — фолбэк не нужен
    cache_key = (quantizer, model_path, tuple(router_names))
    if cache_key in _ROUTER_PROBE_CACHE:
        return _ROUTER_PROBE_CACHE[cache_key]
    sz_pinned = _probe_quant_size(
        quantizer, model_path,
        [_anchored(n) + "=f32" for n in router_names])
    sz_quant = _probe_quant_size(
        quantizer, model_path,
        [_anchored(n) + "=" + ROUTER_DEFAULT_TYPE for n in router_names])
    if sz_pinned is None or sz_quant is None:
        print("предупреждение: проба поддержки override роутера не удалась — "
              "считаем поддержку отсутствующей (фолбэк: роутер в исходном "
              "типе)", file=sys.stderr)
        supported = False
    else:
        supported = sz_quant < sz_pinned
        if not supported and sz_quant != sz_pinned:
            print("предупреждение: проба override роутера дала неожиданное "
                  "соотношение размеров (q8_0 %.3f ГиБ >= f32 %.3f ГиБ) — "
                  "считаем поддержку отсутствующей"
                  % (sz_quant / GB, sz_pinned / GB), file=sys.stderr)
    _ROUTER_PROBE_CACHE[cache_key] = supported
    return supported


def ensure_router_override_compatible(recipe, model_path: str,
                                      quantizer: str, cls=None,
                                      label: str = None):
    """Фолбэк совместимости рецепта с ванильной llama.cpp.

    Если в рецепте переопределён роутер (дефолт ступеней 9–14 или явный
    --override), а бинарник игнорирует строки tensor-type-file для
    ffn_gate_inp (router_override_supported — False), вёдра роутера
    возвращаются в исходный тип (F32-пин, «как было») с предупреждением:
    предсказание mapex2 пересчитывается и соответствует фактической сборке.
    Тернарный рецепт и рецепты без override роутера не затрагиваются.
    """
    if recipe.ternary or not router_overridden(recipe):
        return recipe
    if cls is None:
        cls = classify(read_gguf_meta(model_path))
    if router_override_supported(quantizer, model_path, cls):
        return recipe
    name = label if label is not None else \
        ("ступень %d" % recipe.tier if recipe.tier is not None else "рецепт")
    print("предупреждение: [%s] бинарник %s игнорирует строки tensor-type-file "
          "для ffn_gate_inp (ванильная llama.cpp, фикс db2c80945 отсутствует): "
          "роутер остаётся в исходном типе, рецепт пересобран под фактический"
          % (name, quantizer), file=sys.stderr)
    return revert_group_override(recipe, "router", cls)


def ternary_supported(quantizer: str, model_path: str) -> bool:
    """Поддерживает ли бинарник llama-quantize тип PTQ1_0: dry-run с позиционным
    типом ptq1_0 — бинарник без Prism-типов падает на разборе имени типа."""
    probe_out = model_path + ".ptq1_0-probe.gguf"
    cmd = [quantizer, "--dry-run", model_path, probe_out, TQ_TYPE]
    try:
        proc = subprocess.run(cmd, text=True, errors="replace",
                              stdout=subprocess.PIPE,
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
    Нет ключа version -> False: обычный путь — фолд-on-quantize (флаги
    --fold/--fold-block-size в команде llama-quantize).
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


def quantize_with_recipe(recipe, model_path: str, out_path: str, quantizer: str,
                         imatrix: str = None, dry_run: bool = False,
                         label: str = None) -> str:
    """Запуск llama-quantize по рецепту: временный tensor-type-file, команда,
    прогон. Для --dry-run возвращает вывод llama-quantize, иначе None.

    Тернарный рецепт (recipe.ternary): если в метаданных источника уже есть
    prism.hadamard.version (источник сфолднут), флаги фолдинга не добавляются
    — квантизуется источник как есть (параметры фолдинга сверяются с
    рецептом, несовпадение — отказ, см. check_ternary_source). Иначе
    используется встроенный fold-on-quantize бинарника: в команду добавляются
    --fold=<паттерн экспертов базовых блоков> и --fold-block-size (FWHT с
    identity-знаками прямо перед квантизацией, метаданные prism.hadamard.*
    пишет сам llama-quantize); флаги передаются и при --dry-run — на размер
    тензора фолдинг не влияет.

    Отдельная функция — её же вызывает пакетный скрипт batch_quantize.py.
    """
    tier = recipe.tier
    if not recipe.ternary:
        # Фолбэк совместимости: ванильная llama.cpp игнорирует строки
        # tensor-type-file для ffn_gate_inp — рецепт пересобирается под
        # фактический (роутер в исходном типе). Проба кэшируется.
        recipe = ensure_router_override_compatible(recipe, model_path,
                                                   quantizer, label=label)
    fold_pattern = None
    if recipe.ternary:
        name = label if label is not None else \
            ("ступень %d" % tier if tier is not None else "тернарный рецепт")
        meta = read_gguf_meta(model_path)
        if not check_ternary_source(meta, name):
            fold_pattern = ternary_fold_pattern(meta)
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
        if fold_pattern is not None:
            cmd += ["--fold=" + fold_pattern,
                    "--fold-block-size", str(TQ_FOLD_BLOCK_SIZE)]
        if imatrix is not None:
            cmd += ["--imatrix", imatrix]
        cmd += [model_path, out_path, BASE_TYPE]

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


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not os.path.isfile(args.model):
        sys.exit("ошибка: файл модели не найден: %s" % args.model)
    quantizer = resolve_binary(args.bin, "llama-quantize")

    model, cls, recipe = prepare_recipe(args.model, args.tier)

    for ov in args.override:
        group, _, ty = ov.partition("=")
        if not ty:
            sys.exit("ошибка: --override ожидает GROUP=TYPE, получено %r" % ov)
        try:
            apply_group_override(recipe, group.strip(), ty.strip(), cls)
        except ValueError as e:
            sys.exit("ошибка: --override %s: %s" % (ov, e))
        print("override: группа %s -> %s" % (group.strip(), ty.strip()))

    # Фолбэк совместимости с ванильной llama.cpp — до печати рецепта, чтобы
    # таблица и оценка соответствовали фактически собираемому рецепту
    # (повторный вызов внутри quantize_with_recipe дешёв: проба кэшируется).
    recipe = ensure_router_override_compatible(recipe, args.model, quantizer,
                                               cls=cls)

    print("модель: %s" % args.model)
    print("arch: %s, S_min %s ГиБ, S_max %s ГиБ"
          % (model.arch, _gb(recipe.min_bytes), _gb(recipe.max_bytes)))
    print("рецепт ступени %d%s: оценка mapex2 %s ГиБ"
          % (args.tier, " (тернарный, PTQ1_0 + WHT-фолдинг на лету)"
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
        stem = clean_stem(re.sub(r"\.gguf$", "", args.model))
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
