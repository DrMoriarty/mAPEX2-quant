#!/usr/bin/env python3
"""Пакетная квантизация GGUF-модели в набор ступеней лестницы mix-квантов.

Использование:
    python3 batch_quantize.py <model.gguf> [--from N] [--to N]
                              [--std-quants [Q8_0,Q4_K_M,...]]
                              [--imatrix FILE] [--kld base_logits.kld]
                              [--dataset FILE] [--out DIR] [--bin DIR]
    python3 batch_quantize.py [--out DIR] [--from N] [--to N] --readme-only

Для каждой ступени N из диапазона --from..--to (по умолчанию все 15) генерируется
рецепт пакетом mapex2 и запускается llama-quantize (через переиспользуемые
функции quantize_tier.py, с теми же запретами imatrix-типов: если рецепт
ступени содержит ptq1_0/iq2_xxs/iq2_xs/iq3_xxs/iq1_m/iq1_s/q2_k, а --imatrix
не задан, весь запуск отказывает ДО квантизации). Ступень 15 — тернарный
квант («ternary v2», Prism PTQ1_0): фолдинг выполняется на лету самим
llama-quantize (--fold/--fold-block-size, метаданные prism.hadamard.*); если
бинарник не поддерживает PTQ1_0 — предупреждение, ступень пропускается,
диапазон продолжается. В README для готовой тернарной ступени добавляется пометка:
файл считается только специализированной llama.cpp (atomic-llama-cpp-
turboquant). Итог — папка --out:

    <имя модели>-TierN.gguf   по одному файлу на ступень
    README.md                 таблица tier / файл / размер / KLD
    size-kld.png              график размер ↔ KLD (если KLD измерялся;
                              ось X — размер без MTP/NextN-слоёв)
    kld.json                  измеренные KLD-значения по ступеням
    logs/TierN.kld.log        логи llama-perplexity

«Имя модели» — basename исходного GGUF без .gguf, из которого срезаны
хвостовые номер шарда (`-NNNNN-of-NNNNN`) и тег исходного кванта
(bf16/f16/f32/fp16/fp32/bf32; см. mapex2.naming.clean_stem).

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

Флаг --std-quants (например, ``--std-quants Q8_0,Q4_K_M``; без значений —
дефолтный спектр из 10 квантов Q8_0 Q6_K Q5_K_M Q4_K_M Q3_K_M Q2_K IQ4_XS
IQ3_M IQ2_M IQ1_M) дополнительно к ступеням квантизует модель в стандартные
кванты llama.cpp: прямой вызов llama-quantize без рецепта mapex2, файлы
``<имя>-<КВАНТ>.gguf``, KLD (при заданном --kld) — тем же прогоном
llama-perplexity в тот же kld.json, ключи std-квантов — имена квантов
(числовые "1".."15" заняты ступенями), логи — ``logs/<КВАНТ>.kld.log``;
на графике это вторая серия (красная, mAPEX2 — синяя), в README — отдельная
таблица. Ось X графика — размер файла без тензоров MTP/NextN-слоёв: у
mAPEX2-ступеней тип MTP задаёт политика ступени (bf16 до T6, q6_k с T7,
q4_k с T12), у std-квантов llama.cpp MTP квантуется вместе с моделью;
вычитание фактического размера MTP-тензоров каждого файла (по его
метаданным) делает точки сравнимыми и отражает требуемую
VRAM (в таблицах README при этом фактический размер файла). Перечень через запятую/пробел, регистр не важен, флаг можно
повторять. При i-квантах без --imatrix — предупреждение в stderr, но не
отказ: регламент imatrix AGENTS.md относится к рецептам mapex2, llama.cpp
сам решает. Идемпотентность (готовый файл не переквантизуется, KLD из
kld.json не пересчитывается, кроме пересоздания файла в этом запуске) и
режим --readme-only работают для std-квантов так же, как для ступеней.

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
from mapex2.naming import clean_stem
from mapex2.groups import classify
from mapex2.tiers import GB, N_TIERS, TERNARY_TIER

from quantize_tier import (check_imatrix, prepare_recipe,
                           quantize_with_recipe, resolve_binary,
                           ternary_supported)

# Переменная окружения с датасетом для KLD-прогонов (приоритет ниже --dataset,
# дефолтного пути нет) — в стиле MAPEX2_GGUF_PY.
DATASET_ENV = "MAPEX2_DATASET"

TIER_FILE_RE = re.compile(r"^(.*)-Tier(\d+)\.gguf$")

# Файлы стандартных квантов llama.cpp: <stem>-<КВАНТ>.gguf (КВАНТ —
# верхний регистр букв/цифр/подчёркиваний); tier-файлы проверяются раньше
# и сюда не попадают, числовые имена исключены (ключи kld.json ступеней).
STD_FILE_RE = re.compile(r"^(.*)-([A-Za-z0-9_]+)\.gguf$")

# Допустимое имя std-кванта (после нормализации регистра).
STD_QUANT_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")

# Дефолтный спектр --std-quants без значений: 10 точек от q8 до iq1
# (k-кванты и i-кванты).
DEFAULT_STD_QUANTS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M",
                      "Q2_K", "IQ4_XS", "IQ3_M", "IQ2_M", "IQ1_M"]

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


def is_tier_key(key: str) -> bool:
    """Ключ ступени mAPEX2 в kld.json — числовая строка ("1".."15");
    ключи std-квантов — нечисловые имена квантов, коллизий нет."""
    return key.isdigit()


def parse_std_quants(raw):
    """Разбор --std-quants: None (флаг не задан) или список имён квантов.

    raw — собранное argparse значение (action="append", nargs="*"): список
    вхождений флага, каждое — список строк одного вхождения. ``--std-quants``
    без значений даёт дефолтный спектр DEFAULT_STD_QUANTS. Разделители
    значений — запятая и/или пробел, регистр не важен (нормализация в
    верхний), повторы схлопываются с сохранением порядка. Числовые имена
    отклоняются — ключи kld.json "1".."15" закреплены за ступенями.
    """
    if raw is None:
        return None
    names = []
    for chunk in raw:
        if isinstance(chunk, str):
            chunk = [chunk]
        for part in chunk:
            names.extend(p for p in re.split(r"[,\s]+", part) if p)
    if not names:
        return list(DEFAULT_STD_QUANTS)
    out = []
    for name in names:
        q = name.upper()
        if not STD_QUANT_NAME_RE.match(q):
            raise ValueError("недопустимое имя кванта: %r (ожидается "
                             "^[A-Za-z0-9_]+$)" % name)
        if is_tier_key(q):
            raise ValueError("имя кванта %r занято: числовые ключи kld.json "
                             "закреплены за ступенями mAPEX2" % name)
        if q not in out:
            out.append(q)
    return out


def run_kld(perplexity: str, tier_file: str, base_kld: str, dataset: str,
            log_path: str):
    """Прогон KLD ступени по методике AGENTS.md; возвращает (kld, kld_unc, ppl)."""
    cmd = [perplexity, "-m", tier_file, "-f", dataset,
           "--kl-divergence", "--kl-divergence-base", base_kld, "-ngl", "99", "--ctx-size", "2048"]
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


def measure_kld(kld_doc: dict, key: str, out_file: str, log_path: str,
                regenerated: bool, label: str, perplexity: str,
                base_kld: str, dataset: str, kld_path: str):
    """KLD одного файла (ступени или std-кванта) с идемпотентностью tier'ов:
    готовая запись kld.json не пересчитывается, старый лог используется как
    резерв; файл, пересозданный в ЭТОМ запуске, меряется всегда — прежняя
    запись относится к удалённому файлу и удаляется, если новый прогон не
    удался. Обновляет kld_doc и пишет kld.json при новом прогоне."""
    kld, kld_unc = kld_value(kld_doc.get(key))
    if regenerated:
        # Файл пересоздан в этом запуске: прежние значения (kld.json, старый
        # лог) относятся к удалённому файлу — не годятся.
        if kld is not None:
            print("предупреждение: %s пересоздан, прежнее KLD из kld.json "
                  "игнорируется, будет новый прогон"
                  % os.path.basename(out_file), file=sys.stderr)
        kld = kld_unc = None
    elif kld is None and os.path.isfile(log_path):
        kld, kld_unc, _ = parse_kld_log(log_path)
    if kld is None:
        kld, kld_unc, _ = run_kld(perplexity, out_file, base_kld, dataset,
                                  log_path)
        if kld is not None:
            rec = {"kld": kld}
            if kld_unc is not None:
                rec["kld_unc"] = kld_unc
            kld_doc[key] = rec
            save_kld(kld_path, kld_doc)
        elif regenerated:
            # Прогон не удался: устаревшую запись оставлять нельзя,
            # иначе README покажет KLD от старого файла.
            if kld_doc.pop(key, None) is not None:
                save_kld(kld_path, kld_doc)
    if kld is not None:
        msg = "[%s] KLD: %.4f" % (label, kld)
        if kld_unc is not None:
            msg += " ± %.4f" % kld_unc
        print(msg)
    sys.stdout.flush()


def mtp_bytes(path: str) -> int:
    """Фактический размер MTP/NextN-тензоров файла, байт (по метаданным GGUF).

    Суммирует n_bytes тензоров из блоков >= base_block_count — это вычитаемая
    часть оси X графика Size↔KLD (см. build_plot). Ошибки чтения метаданных
    (ImportError/OSError/ValueError — не-GGUF файл, битый заголовок, нет
    пакета gguf) не фатальны: предупреждение в stderr и 0 — точки графика
    остаются в прежних координатах фактического размера файла.
    """
    try:
        model = read_gguf_meta(path)
        blocks = model.mtp_blocks
        return sum(t.n_bytes for t in model.tensors
                   if t.block is not None and t.block in blocks)
    except (ImportError, OSError, ValueError) as e:
        print("предупреждение: метаданные %s не прочитаны, MTP не вычитается "
              "из оси X графика (%s)" % (os.path.basename(path), e),
              file=sys.stderr)
        return 0


# ------------------------------------------------------------------ README ---

def build_plot(out_dir: str, rows: list, std_rows: list = None) -> str:
    """График размер ↔ KLD; возвращает имя png или None.

    Серия mAPEX2 — синяя (подписи T<N>), серия std-квантов llama.cpp —
    красная (подписи — имена квантов). Координата X обеих серий — размер
    файла без тензоров MTP/NextN-слоёв (поле mtp строки), чтобы точки были
    сравнимы между собой и отражали требуемую VRAM: у mAPEX2-ступеней тип
    MTP задаёт политика ступени (bf16 до T6, q6_k с T7, q4_k с T12),
    у std-квантов llama.cpp MTP квантуется вместе с моделью. Графа
    «размер, ГиБ» в README.md при этом показывает фактический размер файла
    (для скачивания).

    При двух сериях подписи разводятся по разные стороны точки: mAPEX2 —
    слева-снизу, std-квант — справа-сверху (иначе они наслаиваются); у
    одиночной серии подписи справа-сверху, как раньше.
    """
    std_rows = std_rows or []
    series = []  # (цвет, легенда, [(x, y, подпись)] по возрастанию x)
    tier_pts = [((r["size"] - r["mtp"]) / GB, r["kld"], "T%d" % r["tier"])
                for r in rows if r["kld"] is not None]
    if tier_pts:
        series.append(("#4477aa", "mAPEX2 tier", sorted(tier_pts)))
    std_pts = [((r["size"] - r["mtp"]) / GB, r["kld"], r["quant"])
               for r in std_rows if r["kld"] is not None]
    if std_pts:
        series.append(("#cc3311", "llama.cpp квант", sorted(std_pts)))
    if sum(len(pts) for _, _, pts in series) < 2:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print("предупреждение: график не построен, matplotlib недоступен (%s)" % e,
              file=sys.stderr)
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    # якорь подписи: при двух сериях разводим по разные стороны точки,
    # чтобы подписи mAPEX2 и std-квантов не наслаивались друг на друга
    for i, (color, legend, pts) in enumerate(series):
        if len(series) > 1 and i == 0:
            # mAPEX2-ступени: текст слева-снизу от точки
            xytext, ha, va = (-8, -6), "right", "top"
        else:
            # std-квант и одиночная серия: текст справа-сверху от точки
            xytext, ha, va = (8, 6), "left", "bottom"
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, "-", color=color, zorder=2, label=legend)
        ax.scatter(xs, ys, s=45, color=color, zorder=3)
        for x, y, text in pts:
            ax.annotate(text, (x, y), textcoords="offset points",
                        xytext=xytext, ha=ha, va=va, fontsize=9)
    if len(series) > 1:
        ax.legend(loc="best")
    ax.set_xlabel("размер без MTP-слоёв, ГиБ")
    ax.set_ylabel("KLD (Mean KLD)")
    ax.set_title("Размер ↔ KLD"
                 if len(series) > 1 else "Размер ↔ KLD по ступеням лестницы")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    png = "size-kld.png"
    fig.savefig(os.path.join(out_dir, png), dpi=150)
    plt.close(fig)
    return png


def build_readme(out_dir: str, stem: str, rows: list, png: str, args,
                 std_rows: list = None) -> None:
    """README.md папки: таблица ступеней (+ таблица std-квантов, график)."""
    std_rows = std_rows or []
    have_kld = any(r["kld"] is not None for r in rows)
    have_kld_std = any(r["kld"] is not None for r in std_rows)
    lines = []
    lines.append("# %s — лестница mAPEX2-квантов" % stem)
    lines.append("")
    if args.model:
        lines.append("Исходная модель: `%s`" % args.model)
    head = "Сгенерировано batch_quantize.py, %s." % datetime.now().strftime(
        "%Y-%m-%d %H:%M")
    if rows:
        head = ("Ступени: %d–%d из %d. "
                % (min(r["tier"] for r in rows), max(r["tier"] for r in rows),
                   N_TIERS)) + head
    lines.append(head)
    if args.readme_only:
        lines.append("")
        lines.append("Режим --readme-only: README пересобран из готовой папки "
                     "(файлы ступеней на диске, KLD — из `kld.json`).")
    lines.append("")
    if rows:
        lines.append("| tier | файл | размер, ГиБ |" +
                     (" KLD |" if have_kld else ""))
        lines.append("|---:|---|---:|" + ("---:|" if have_kld else ""))
        for r in sorted(rows, key=lambda r: r["tier"]):
            row = "| %d | `%s` | %.3f |" % (r["tier"], r["file"],
                                            r["size"] / GB)
            if have_kld:
                row += _kld_cell(r)
            lines.append(row)
    # Пометка тернарной ступени: файл с Prism-типом PTQ1_0 и метаданными
    # prism.hadamard.* обычная llama.cpp не читает.
    if any(r["tier"] == TERNARY_TIER for r in rows):
        lines.append("")
        lines.append("> **Tier%d (тернарный)** запускается только на "
                     "специализированной llama.cpp (atomic-llama-cpp-"
                     "turboquant): пер-тензорный тип `PTQ1_0` и метаданные "
                     "`prism.hadamard.*` обычная llama.cpp не поддерживает — "
                     "модель на ней считается неправильно." % TERNARY_TIER)
    if std_rows:
        lines.append("")
        lines.append("## Стандартные кванты llama.cpp")
        lines.append("")
        lines.append("| квант | файл | размер, ГиБ |" +
                     (" KLD |" if have_kld_std else ""))
        lines.append("|:---|---|---:|" + ("---:|" if have_kld_std else ""))
        for r in sorted(std_rows, key=lambda r: r["quant"]):
            row = "| %s | `%s` | %.3f |" % (r["quant"], r["file"],
                                            r["size"] / GB)
            if have_kld_std:
                row += _kld_cell(r)
            lines.append(row)
    if png:
        lines.append("")
        lines.append("![Size-KLD](%s)" % png)
        lines.append("")
        lines.append("Ось X графика — размер без MTP/NextN-слоёв (оценка "
                     "VRAM); в таблицах выше — фактический размер файла "
                     "(для скачивания).")
    lines.append("")
    closing = ("Квантование — mAPEX2 (per-tensor mix по 15-ступенчатой "
               "шкале), пакет mapex2 + llama-quantize "
               "(`--tensor-type-file`).")
    if std_rows:
        closing += (" Стандартные кванты — прямой вызов llama-quantize "
                    "(без рецепта mapex2).")
    if have_kld or have_kld_std:
        closing += (" KLD измерен `llama-perplexity --kl-divergence` против "
                    "`base_logits.kld`" +
                    (", датасет `%s`" % args.dataset
                     if args.dataset else "") + ".")
    lines.append(closing)
    lines.append("")

    path = os.path.join(out_dir, "README.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("README.md: %s" % path)


def _kld_cell(r: dict) -> str:
    """Ячейка KLD таблицы README для одной строки rows/std_rows."""
    if r["kld"] is None:
        return " — |"
    if r["kld_unc"] is not None:
        return " %.4f ± %.4f |" % (r["kld"], r["kld_unc"])
    return " %.4f |" % r["kld"]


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


def find_std_files(out_dir: str, stem: str = None):
    """Готовые файлы стандартных квантов llama.cpp: {quant: (stem, путь)};
    при заданном stem — только его файлы. Tier-файлы исключены."""
    found = {}
    for name in sorted(os.listdir(out_dir)):
        if TIER_FILE_RE.match(name):
            continue
        m = STD_FILE_RE.match(name)
        if not m:
            continue
        quant = m.group(2)
        if is_tier_key(quant) or quant != quant.upper():
            continue
        if stem is not None and m.group(1) != stem:
            continue
        found[quant] = (m.group(1), os.path.join(out_dir, name))
    return found


def readme_only_mode(args) -> int:
    """Пересборка README.md/графика из готовой папки, без квантизации."""
    if args.out is None:
        if args.model:
            stem = clean_stem(
                re.sub(r"\.gguf$", "", os.path.basename(args.model)))
            args.out = os.path.join(
                os.path.dirname(os.path.abspath(args.model)),
                stem + "-tiers")
        else:
            sys.exit("ошибка: в режиме --readme-only укажите папку "
                     "результата: --out DIR (в обычном режиме дефолт — "
                     "<модель>-tiers рядом с исходным GGUF)")
    if not os.path.isdir(args.out):
        sys.exit("ошибка: папка вывода не найдена: %s" % args.out)
    stem = None
    if args.model:
        stem = clean_stem(re.sub(r"\.gguf$", "", os.path.basename(args.model)))
    files = find_tier_files(args.out, stem)
    std_files = find_std_files(args.out, stem)
    if not files and not std_files:
        sys.exit("ошибка: в %s нет файлов вида <модель>-TierN.gguf "
                 "или <модель>-<КВАНТ>.gguf" % args.out)
    stems = {s for s, _ in files.values()}
    stems.update(s for s, _ in std_files.values())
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
                     "size": os.path.getsize(path), "mtp": mtp_bytes(path),
                     "kld": kld, "kld_unc": unc})
    std_rows = []
    for quant, (_, path) in sorted(std_files.items()):
        kld, unc = kld_value(kld_doc.get(quant))
        std_rows.append({"quant": quant, "file": os.path.basename(path),
                         "size": os.path.getsize(path),
                         "mtp": mtp_bytes(path), "kld": kld, "kld_unc": unc})
    if not rows and not std_rows:
        sys.exit("ошибка: в диапазоне %d–%d нет готовых tier-файлов"
                 % (args.from_tier, args.to_tier))
    print("режим --readme-only: %d ступеней, %d std-квантов, KLD из kld.json"
          % (len(rows), len(std_rows)))
    png = build_plot(args.out, rows, std_rows)
    if png:
        print("график: %s" % os.path.join(args.out, png))
    build_readme(args.out, stem, rows, png, args, std_rows)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dataset is None:
        args.dataset = os.environ.get(DATASET_ENV)
    try:
        std_quants = parse_std_quants(args.std_quants)
    except ValueError as e:
        sys.exit("ошибка: --std-quants: %s" % e)
    if std_quants is None:
        std_quants = []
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

    stem = clean_stem(re.sub(r"\.gguf$", "", os.path.basename(args.model)))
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
    if std_quants:
        print("std-кванты: %s" % ", ".join(std_quants))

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
            if recipe.ternary and not ternary_supported(quantizer, args.model):
                print("предупреждение: ступень %d (тернарная) пропущена: "
                      "бинарник не поддерживает PTQ1_0; остальной диапазон "
                      "продолжается" % tier, file=sys.stderr)
                failed.append(tier)
                continue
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
        measure_kld(kld_doc, str(tier), out_file,
                    os.path.join(logs_dir, "Tier%d.kld.log" % tier),
                    regenerated, label, perplexity, args.kld, args.dataset,
                    kld_path)

    # ------------------------------------------------ Стандартные кванты ---
    for quant in std_quants:
        label = quant
        out_file = os.path.join(args.out, "%s-%s.gguf" % (stem, quant))
        print()
        print("[%s] === %s: стандартный квант llama.cpp ===" % (_now(), label))
        sys.stdout.flush()

        regenerated = False
        if os.path.isfile(out_file) and os.path.getsize(out_file) > 0:
            print("[%s] файл уже готов, пропуск квантизации: %s"
                  % (label, out_file))
        else:
            regenerated = True
            if quant.startswith("IQ") and args.imatrix is None:
                print("предупреждение: %s — i-квант, --imatrix не задан; "
                      "регламент imatrix AGENTS.md относится к рецептам "
                      "mapex2, llama.cpp сам решает — возможен отказ "
                      "квантизации или худшее качество" % quant,
                      file=sys.stderr)
            cmd = [quantizer]
            if args.imatrix is not None:
                cmd += ["--imatrix", args.imatrix]
            cmd += [args.model, out_file, quant.lower()]
            print("[%s] запуск: %s" % (label, " ".join(cmd)))
            sys.stdout.flush()
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                print("ошибка: квантизация %s не удалась (rc=%d)"
                      % (quant, proc.returncode), file=sys.stderr)
                failed.append(quant)
                continue
            if not (os.path.isfile(out_file) and os.path.getsize(out_file) > 0):
                print("ошибка: выходной файл не создан: %s" % out_file,
                      file=sys.stderr)
                failed.append(quant)
                continue
            print("[%s] готово: %s (%.3f ГиБ)"
                  % (label, out_file, os.path.getsize(out_file) / GB))
        sys.stdout.flush()

        if args.kld is None:
            continue
        measure_kld(kld_doc, quant, out_file,
                    os.path.join(logs_dir, "%s.kld.log" % quant),
                    regenerated, label, perplexity, args.kld, args.dataset,
                    kld_path)

    # ---------------------------------------------------------- README.md ---
    rows = []
    for tier in range(args.from_tier, args.to_tier + 1):
        out_file = os.path.join(args.out, "%s-Tier%d.gguf" % (stem, tier))
        if not os.path.isfile(out_file):
            continue
        kld, unc = kld_value(kld_doc.get(str(tier)))
        rows.append({"tier": tier, "file": os.path.basename(out_file),
                     "size": os.path.getsize(out_file),
                     "mtp": mtp_bytes(out_file), "kld": kld, "kld_unc": unc})
    std_rows = []
    for quant in std_quants:
        out_file = os.path.join(args.out, "%s-%s.gguf" % (stem, quant))
        if not (os.path.isfile(out_file) and os.path.getsize(out_file) > 0):
            continue
        kld, unc = kld_value(kld_doc.get(quant))
        std_rows.append({"quant": quant, "file": os.path.basename(out_file),
                         "size": os.path.getsize(out_file),
                         "mtp": mtp_bytes(out_file),
                         "kld": kld, "kld_unc": unc})
    if not rows and not std_rows:
        print("ошибка: ни одна ступень не квантизована, README не пишется",
              file=sys.stderr)
        return 1
    png = build_plot(args.out, rows, std_rows)
    if png:
        print("график: %s" % os.path.join(args.out, png))
    build_readme(args.out, stem, rows, png, args, std_rows)

    if failed:
        print()
        print("не удалось квантизовать: %s" % ", ".join(str(t) for t in failed),
              file=sys.stderr)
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
    ap.add_argument("--std-quants", dest="std_quants", nargs="*",
                    action="append", metavar="QUANT",
                    help="дополнительно к ступеням квантизовать модель в "
                         "стандартные кванты llama.cpp прямым llama-quantize "
                         "(без рецепта mapex2): перечень через запятую/пробел, "
                         "регистр не важен, флаг можно повторять; без "
                         "значений — дефолтный спектр %s"
                         % " ".join(DEFAULT_STD_QUANTS))
    return ap


if __name__ == "__main__":
    sys.exit(main())
