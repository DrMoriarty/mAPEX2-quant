"""Тесты тернарной ступени 15 («ternary v2», Prism PTQ1_0).

Фиксируются:
(а) правила tensor-type-file тернарного рецепта — ровно 6 правил
    референс-рецепта (паттерны, типы и порядок; модель 40 базовых блоков +
    MTP blk.40), проверенного измерениями 2026-12-25
    (KLD 0.6707 ± 0.0038 @ 8.50 ГиБ);
(б) раскладка вёдер тернарного рецепта по группам;
(в) imatrix-требование PTQ1_0 (отказ без --imatrix до запуска);
(г) проверка поддержки PTQ1_0 в бинарнике (dry-run с типом падает -> ступень
    пропускается);
(д) fold-on-quantize: несфолднутый источник квантизуется с флагами
    --fold=<паттерн> --fold-block-size 512 (temp-файла фолда нет),
    уже сфолднутый — без флагов фолдинга.
"""
import os
import stat
import subprocess
import sys

import pytest

from mapex2.gguf_meta import GgufModel, TensorInfo, quant_bytes, read_gguf_meta
from mapex2.groups import classify
from mapex2.recipes import (TQ_ATTN_TYPE, TQ_D_TYPE, TQ_FOLD_BLOCK_SIZE,
                            TQ_FOLD_SIGN_MODE, TQ_TYPE, ternary_fold_pattern,
                            ternary_recipe, ternary_rules, ternary_type_file,
                            tensor_type_file)
from mapex2.tiers import TERNARY_TIER, compute_anchors
from quantize_tier import IMATRIX_REQUIRED_TYPES, check_imatrix, \
    check_ternary_source, quantize_with_recipe, ternary_supported

# Референс-файл из задачи-исследования (Ornith-1.5-35B-A3B, 40 блоков + MTP):
# ровно эти 7 правил, в этом порядке (правило f32-пина роутера добавлено
# задачей override роутера: до catch-all, иначе «.*» навязал бы роутеру Q4_K).
REFERENCE_RULES = [
    (r"^blk\.40\.ffn_(gate|up|down)_exps\.weight", "ptq1_0"),
    (r"^blk\.40\..*", "q4_k"),
    (r"^blk\.([0-9]|[12][0-9]|3[0-9])\.ffn_down_exps\.weight", "iq2_xxs"),
    (r"ffn_(gate|up)_exps\.weight", "ptq1_0"),
    (r"ffn_down_exps\.weight", "ptq1_0"),
    (r"ffn_gate_inp\.weight", "f32"),
    (r".*", "q4_k"),
]
REFERENCE_FILE = "".join("%s=%s\n" % r for r in REFERENCE_RULES)


def _ornith_like_model(n_blocks=40, nextn=1, arch="qwen35moe"):
    """Модель-каркас Ornith: 40 базовых блоков MoE + MTP/NextN-слой."""
    tensors = []

    def add(name, ty, n):
        tensors.append(TensorInfo(
            name=name, ggml_type=ty, n_elements=n,
            n_bytes=n * 2 if ty in ("bf16", "f16") else n * 4))

    for b in range(n_blocks + (nextn or 0)):
        add("blk.%d.attn_q.weight" % b, "bf16", 2048 * 2048)
        add("blk.%d.attn_output.weight" % b, "bf16", 2048 * 2048)
        add("blk.%d.attn_norm.weight" % b, "f32", 2048)
        add("blk.%d.ffn_gate_inp.weight" % b, "f32", 2048 * 8)
        add("blk.%d.ffn_gate_exps.weight" % b, "bf16", 2048 * 512 * 256)
        add("blk.%d.ffn_up_exps.weight" % b, "bf16", 2048 * 512 * 256)
        add("blk.%d.ffn_down_exps.weight" % b, "bf16", 512 * 2048 * 256)
        add("blk.%d.ffn_gate_shexp.weight" % b, "bf16", 2048 * 512)
    for name in ("token_embd.weight", "output.weight"):
        add(name, "bf16", 2048 * 32000)
    return GgufModel(path="<synthetic>", arch=arch,
                     block_count=n_blocks + (nextn or 0),
                     nextn_layers=nextn or 0, tensors=tensors)


# ------------------------------------------------------------ правила (а) ----

def test_ternary_rules_exact_reference():
    """40 базовых блоков + MTP blk.40: ровно 7 правил референс-рецепта
    (паттерны, типы, порядок)."""
    model = _ornith_like_model()
    assert ternary_rules(model) == REFERENCE_RULES


def test_ternary_type_file_exact_reference():
    model = _ornith_like_model()
    assert ternary_type_file(model) == REFERENCE_FILE


def test_tensor_type_file_dispatches_ternary():
    model = _ornith_like_model()
    cls = classify(model)
    recipe = ternary_recipe(model, cls)
    assert recipe.ternary is True
    assert tensor_type_file(recipe) == REFERENCE_FILE


def test_ternary_rules_without_mtp():
    """Без MTP/NextN-слоя правил MTP нет — остаются 5 правил базовых блоков
    (включая f32-пин роутера до catch-all)."""
    model = _ornith_like_model(nextn=0)
    rules = ternary_rules(model)
    assert len(rules) == 5
    assert all(not pat.startswith("^blk.40") for pat, _ in rules)
    assert (r"ffn_gate_inp\.weight", "f32") in rules
    assert rules[-1] == (r".*", "q4_k")


def test_ternary_fold_pattern_matches_base_experts():
    import re
    model = _ornith_like_model()
    rx = re.compile(ternary_fold_pattern(model))
    assert rx.search("blk.0.ffn_gate_exps.weight")
    assert rx.search("blk.39.ffn_down_exps.weight")
    # MTP-слой фолдуется отдельно/не фолдуется этим паттерном
    assert not rx.search("blk.40.ffn_gate_exps.weight")
    assert not rx.search("blk.0.attn_q.weight")


# --------------------------------------------------------- раскладка (б) ----

def test_ternary_recipe_assignment_by_group():
    model = _ornith_like_model()
    cls = classify(model)
    recipe = ternary_recipe(model, cls)
    assert recipe.tier == TERNARY_TIER == 15
    for key, ty in recipe.assignment.items():
        g = cls.buckets[key].group
        expect = (TQ_TYPE if g == "exps_gu" else
                  TQ_D_TYPE if g == "exps_d" else TQ_ATTN_TYPE)
        assert ty == expect, (key, ty, expect)
    assert set(recipe.assignment.values()) == {"ptq1_0", "iq2_xxs", "q4_k"}


def test_ptq1_0_block_size():
    """Размер PTQ1_0: 1.75 bpw, группа 128 — 28 байт на 128 весов
    (снято с dry-run llama-quantize: 268435456 эл. -> 56.00 MiB)."""
    assert quant_bytes(268435456, "ptq1_0") == 58720256
    assert quant_bytes(128, "ptq1_0") == 28
    assert quant_bytes(127, "ptq1_0") == 28  # округление вверх по блокам


def test_ternary_recipe_estimated_size():
    """Оценка = вёдра в назначенных типах + остальное по правилам
    (MTP-эксперты PTQ1_0, прочий не-ведерный вес Q4_K/F32)."""
    model = _ornith_like_model()
    cls = classify(model)
    recipe = ternary_recipe(model, cls)
    bucket_names = {t.name for b in cls.buckets.values() for t in b.tensors}
    total = 0
    for key, ty in recipe.assignment.items():
        total += sum(quant_bytes(t.n_elements, ty)
                     for t in cls.buckets[key].tensors)
    for t in model.tensors:
        if t.name in bucket_names and t.quantizable:
            continue
        if not t.quantizable:
            # f32-роутер (в т.ч. вёдра router) — вне квантизации, исходные байты
            total += t.n_bytes
        elif "ffn_gate_exps" in t.name or "ffn_up_exps" in t.name \
                or "ffn_down_exps" in t.name:
            total += quant_bytes(t.n_elements, TQ_TYPE)
        else:
            total += quant_bytes(t.n_elements, TQ_ATTN_TYPE)
    assert recipe.estimated_bytes == total


# ---------------------------------------------------------- imatrix (в) ----

def test_ptq1_0_is_imatrix_required():
    assert "ptq1_0" in IMATRIX_REQUIRED_TYPES


def test_ternary_without_imatrix_refuses(tmp_path, capsys):
    """Тернарный рецепт без --imatrix — отказ (SystemExit) до квантизации."""
    model = _ornith_like_model()
    cls = classify(model)
    recipe = ternary_recipe(model, cls)
    with pytest.raises(SystemExit) as e:
        check_imatrix(recipe, None)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "imatrix" in err
    assert "ptq1_0" in err and "iq2_xxs" in err


def test_ternary_with_imatrix_passes(tmp_path):
    model = _ornith_like_model()
    cls = classify(model)
    recipe = ternary_recipe(model, cls)
    imatrix = tmp_path / "imatrix.gguf"
    imatrix.write_bytes(b"\x00")
    check_imatrix(recipe, str(imatrix))  # не падает


# ------------------------------------------ уже сфолднутый источник (д) ----

def _write_gguf(tmp_path, prism=None, block_count=0, nextn=0):
    """Минимальный GGUF (без тензоров) с опциональными KV prism.hadamard.*
    и block_count/nextn (для fold-паттерна тернарного рецепта)."""
    from mapex2.gguf_meta import _import_gguf
    gguf = _import_gguf()
    p = tmp_path / "mini.gguf"
    w = gguf.GGUFWriter(str(p), arch="llama")
    if block_count:
        w.add_uint32("llama.block_count", block_count)
    if nextn:
        w.add_uint32("llama.nextn_predict_layers", nextn)
    if prism:
        for k, v in prism.items():
            if isinstance(v, str):
                w.add_string(k, v)
            else:
                w.add_uint32(k, v)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return p


def test_read_gguf_meta_reads_prism_hadamard(tmp_path):
    p = _write_gguf(tmp_path, {
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": 512,
        "prism.hadamard.sign_mode": "identity",
    })
    ph = read_gguf_meta(str(p)).prism_hadamard
    assert ph["prism.hadamard.version"] == 1
    assert ph["prism.hadamard.block_size"] == 512
    assert ph["prism.hadamard.sign_mode"] == "identity"


def test_read_gguf_meta_without_prism_hadamard(tmp_path):
    p = _write_gguf(tmp_path)
    assert read_gguf_meta(str(p)).prism_hadamard == {}


def _folded_model(block_size=TQ_FOLD_BLOCK_SIZE,
                  sign_mode=TQ_FOLD_SIGN_MODE):
    model = _ornith_like_model()
    model.prism_hadamard = {
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": block_size,
        "prism.hadamard.sign_mode": sign_mode,
    }
    return model


def test_check_ternary_source_matching_params_skips_fold(capsys):
    """Сфолднут с теми же block_size/sign_mode -> True, фолдинг пропущен."""
    assert check_ternary_source(_folded_model(), "T15") is True
    out = capsys.readouterr().out
    assert "уже сфолднут" in out and "фолдинг пропущен" in out
    assert "version=1" in out and "block_size=512" in out


def test_check_ternary_source_mismatch_params_refuses(capsys):
    """Сфолднут с другими параметрами (block_size=256) — отказ до квантизации."""
    with pytest.raises(SystemExit) as e:
        check_ternary_source(_folded_model(block_size=256), "T15")
    assert e.value.code != 0
    msg = str(e.value.code)
    assert "block_size=256" in msg and "неприменим" in msg


def test_check_ternary_source_mismatch_sign_mode_refuses():
    with pytest.raises(SystemExit) as e:
        check_ternary_source(_folded_model(sign_mode="sign-flip"), "T15")
    assert "sign_mode=sign-flip" in str(e.value.code)


def test_check_ternary_source_not_folded():
    """Нет prism.hadamard.version — обычный путь (фолдинг)."""
    assert check_ternary_source(_ornith_like_model(), "T15") is False


# ------------------------------------------ fold-on-quantize (д) ----

def test_quantize_unfolded_adds_fold_flags(tmp_path, capsys):
    """Несфолднутый источник: в команде llama-quantize есть
    --fold=<паттерн экспертов> и --fold-block-size 512; исходник идёт
    в команду напрямую — temp-файла фолда нет."""
    p = _write_gguf(tmp_path, block_count=41, nextn=1)
    quantizer = _make_quantizer(tmp_path, 'echo "quant size = 1.0 MiB"')
    model = _ornith_like_model()
    pattern = ternary_fold_pattern(model)
    recipe = ternary_recipe(model, classify(model))
    quantize_with_recipe(recipe, str(p), str(tmp_path / "out.gguf"),
                         quantizer, dry_run=True)
    out = capsys.readouterr().out
    assert "--fold=%s" % pattern in out
    assert "--fold-block-size %d" % TQ_FOLD_BLOCK_SIZE in out
    # исходник квантизуется напрямую, двухшагового фолдинга нет
    assert str(p) in out
    assert "mapex2-ternary-folded" not in out
    assert "gguf_hadamard_fold" not in out


def test_quantize_folded_source_has_no_fold_flags(tmp_path, capsys):
    """Уже сфолднутый источник (совпадающие параметры): флаги --fold/
    --fold-block-size НЕ добавляются — бинарник отказывает при повторном
    фолде, квантизуем как есть."""
    p = _write_gguf(tmp_path, {
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": TQ_FOLD_BLOCK_SIZE,
        "prism.hadamard.sign_mode": TQ_FOLD_SIGN_MODE,
    })
    quantizer = _make_quantizer(tmp_path, 'echo "quant size = 1.0 MiB"')
    model = _ornith_like_model()
    recipe = ternary_recipe(model, classify(model))
    quantize_with_recipe(recipe, str(p), str(tmp_path / "out.gguf"),
                         quantizer, dry_run=True)
    out = capsys.readouterr().out
    assert "--fold" not in out
    assert "фолдинг пропущен" in out


def test_quantize_dry_run_already_folded_skips_fold(tmp_path, capsys):
    """--dry-run на сфолднутом источнике: фолдинг не запускается, печатается
    сообщение о пропуске, квантизация (dry-run) идёт как есть."""
    p = _write_gguf(tmp_path, {
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": TQ_FOLD_BLOCK_SIZE,
        "prism.hadamard.sign_mode": TQ_FOLD_SIGN_MODE,
    })
    quantizer = _make_quantizer(tmp_path, 'echo "quant size = 1.0 MiB"')
    model = _ornith_like_model()
    recipe = ternary_recipe(model, classify(model))
    out_path = str(tmp_path / "out.gguf")
    quantize_with_recipe(recipe, str(p), out_path, quantizer, dry_run=True)
    out = capsys.readouterr().out
    assert "фолдинг пропущен" in out
    assert "gguf_hadamard_fold" not in out


def test_quantize_dry_run_mismatch_params_refuses(tmp_path):
    """--dry-run на сфолднутом с block_size=256 — отказ до квантизации."""
    p = _write_gguf(tmp_path, {
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": 256,
        "prism.hadamard.sign_mode": TQ_FOLD_SIGN_MODE,
    })
    quantizer = _make_quantizer(tmp_path, 'echo "quant size = 1.0 MiB"')
    model = _ornith_like_model()
    recipe = ternary_recipe(model, classify(model))
    with pytest.raises(SystemExit) as e:
        quantize_with_recipe(recipe, str(p), str(tmp_path / "out.gguf"),
                             quantizer, dry_run=True)
    assert e.value.code != 0


# -------------------------------------------------- поддержка бинарника (г) ----

def _make_quantizer(tmp_path, body):
    p = tmp_path / "llama-quantize"
    p.write_text("#!/bin/sh\n%s\n" % body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_ternary_supported_ok(tmp_path):
    quantizer = _make_quantizer(tmp_path, "exit 0")
    assert ternary_supported(quantizer, str(tmp_path / "fake.gguf")) is True


def test_ternary_supported_missing_type(tmp_path, capsys):
    """Бинарник без PTQ1_0 (dry-run с типом падает) -> False + предупреждение."""
    quantizer = _make_quantizer(tmp_path,
                                'echo "error: invalid type ptq1_0" >&2\n'
                                "exit 1")
    assert ternary_supported(quantizer, str(tmp_path / "fake.gguf")) is False
    assert "ptq1_0" in capsys.readouterr().err
