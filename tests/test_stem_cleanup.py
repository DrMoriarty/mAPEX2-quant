"""Тесты эвристики «умного» stem'а (mapex2.naming.clean_stem)."""
import mapex2
from mapex2.naming import clean_stem


def test_shard_and_quant_suffix():
    assert clean_stem("flint-v1.1-BF16-00001-of-00003") == "flint-v1.1"


def test_dot_quant_suffix():
    assert clean_stem("model.F16") == "model"


def test_short_name_both_suffixes():
    assert clean_stem("m-F16-00001-of-00003") == "m"


def test_quant_tag_case_insensitive():
    assert clean_stem("model-bf16") == "model"
    assert clean_stem("model-Bf16") == "model"
    assert clean_stem("model-BF16") == "model"
    assert clean_stem("model-fp32") == "model"


def test_no_suffixes_unchanged():
    assert clean_stem("plain-model") == "plain-model"
    assert clean_stem("model-v1.1") == "model-v1.1"


def test_empty_result_returns_original():
    assert clean_stem("BF16-00001-of-00003") == "BF16-00001-of-00003"
    assert clean_stem("bf16") == "bf16"


def test_shard_only():
    assert clean_stem("model-00001-of-00003") == "model"


def test_quant_only():
    assert clean_stem("model-F16") == "model"


def test_reversed_suffix_order():
    assert clean_stem("model-00001-of-00003-F16") == "model"
    assert clean_stem("m-00001-of-00003-bf16") == "m"


def test_all_tags():
    for tag in ("bf16", "f16", "f32", "fp16", "fp32", "bf32"):
        assert clean_stem("model-" + tag) == "model"


def test_midword_tag_not_stripped():
    # Тег срезается только как отдельный сегмент с разделителем на конце
    assert clean_stem("model-bf16x") == "model-bf16x"
    assert clean_stem("model-f16a") == "model-f16a"


def test_exported_from_package():
    assert mapex2.clean_stem is clean_stem
