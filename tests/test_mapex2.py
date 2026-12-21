"""Тесты пакета mapex2.

Фиксируются:
(а) target_bytes 15 ступеней — точное совпадение с quant-ladder/ladder.json
    Mellum (S_min=3747632128, S_max=12921828352 байт) и Ornith (8.5/36.0 ГиБ);
(б) суммарные base_bytes групп по метаданным Ornith GGUF — в допуске ±2% к
    значениям reports/formula.md (attn 2.39, exps_gu 40.0, exps_d 20.0,
    shexp 0.23, embed 1.89 ГиБ);
(в) расчётный размер «вся модель в q8_0» по метаданным Mellum GGUF =
    12921828352 байт ±1%; расчётные размеры всей модели по всем 14 типам
    совпадают с измеренными variant-байтами manifest.json Ornith в допуске 1%.
"""
import json
import os
import subprocess
import sys

import pytest

from conftest import (MELLUM_GGUF, MELLUM_LADDER, ORNITH_GGUF,
                      ORNITH_LADDER, ORNITH_MANIFEST,
                      requires_mellum_gguf, requires_mellum_ladder,
                      requires_ornith_gguf, requires_ornith_ladder,
                      requires_ornith_manifest)

from mapex2 import (GB, N_TIERS, SEVERITY_CHAIN, classify, compute_anchors,
                    fit_recipe, group_of, ladder_targets, quant_bytes,
                    read_gguf_meta, recipe_to_dict, rules_file,
                    target_bytes, tensor_type_file)
from mapex2.groups import (ATTN_BUCKETS, EXPERT_BUCKETS, INVARIANT_PAIRS,
                           SEVERITY_RANK)
from mapex2.recipes import TIER_TEMPLATES, unit_menus
from mapex2.tiers import model_type_bytes

import functools


# --------------------------------------------------------------- юнитные ----

def test_quant_bytes_block_structure():
    assert quant_bytes(32, "q8_0") == 34
    assert quant_bytes(256, "q6_k") == 210
    assert quant_bytes(256, "iq1_s") == 50
    assert quant_bytes(100, "f32") == 400
    # округление вверх по блокам
    assert quant_bytes(33, "q8_0") == 68
    assert quant_bytes(1, "q8_0") == 34


def test_group_patterns_first_match_wins():
    assert group_of("blk.0.attn_q.weight") == "attn"
    assert group_of("blk.40.ssm_out.weight") == "attn"
    assert group_of("blk.7.ffn_gate_exps.weight") == "exps_gu"
    assert group_of("blk.7.ffn_up_exps.weight") == "exps_gu"
    assert group_of("blk.7.ffn_down_exps.weight") == "exps_d"
    assert group_of("blk.7.ffn_gate_shexp.weight") == "shexp"
    assert group_of("token_embd.weight") == "embed"
    assert group_of("output.weight") == "embed"
    # вне групп: роутер, нормы, ssm_conv1d, ssm_a/dt, MTP-веса
    assert group_of("blk.0.ffn_gate_inp.weight") is None
    assert group_of("blk.0.attn_norm.weight") is None
    assert group_of("blk.0.ssm_conv1d.weight") is None
    assert group_of("blk.0.ssm_a.weight") is None
    assert group_of("blk.0.ssm_dt.weight") is None
    assert group_of("output_norm.weight") is None


def _synthetic_model(n_blocks=40, nextn=0, arch="testmoe"):
    from mapex2.gguf_meta import GgufModel, TensorInfo
    tensors = []
    def add(name, ty, n):
        tensors.append(TensorInfo(name=name, ggml_type=ty, n_elements=n,
                                  n_bytes=n * 2 if ty == "bf16" else n * 4))
    for b in range(n_blocks):
        add("blk.%d.attn_q.weight" % b, "bf16", 2048 * 2048)
        add("blk.%d.attn_norm.weight" % b, "f32", 2048)
        add("blk.%d.ffn_gate_inp.weight" % b, "f32", 2048 * 8)
        add("blk.%d.ffn_gate_exps.weight" % b, "bf16", 2048 * 768)
        add("blk.%d.ffn_up_exps.weight" % b, "bf16", 2048 * 768)
        add("blk.%d.ffn_down_exps.weight" % b, "bf16", 768 * 2048)
        add("blk.%d.ffn_gate_shexp.weight" % b, "bf16", 2048 * 768)
    add("token_embd.weight", "bf16", 2048 * 32000)
    add("output.weight", "bf16", 2048 * 32000)
    return GgufModel(path="<synthetic>", arch=arch, block_count=n_blocks,
                     nextn_layers=nextn, tensors=tensors)


def test_buckets_head_edge_split():
    model = _synthetic_model(n_blocks=40, nextn=1)
    cls = classify(model)
    # MTP-блок (последний) вне квантизации
    assert "blk.39.attn_q.weight" in [t.name for t in cls.fixed]
    gu_head = cls.buckets["exps_gu:head"]
    gu_tail = cls.buckets["exps_gu:tail"]
    # голова = первые 20% блоков: 40 -> 8 (0..7)
    assert gu_head.blocks == list(range(8))
    assert gu_tail.blocks == list(range(8, 39))
    # attn edge = первый + последний не-MTP блок
    assert cls.buckets["attn:edge"].blocks == [0, 38]
    assert set(range(1, 38)) == set(cls.buckets["attn:mid"].blocks)
    assert cls.buckets["embed"].tensors[0].name == "token_embd.weight"
    assert len(cls.buckets["shexp"].tensors) == 39
    assert "exps_d:head" in cls.buckets and "exps_d:tail" in cls.buckets


def test_buckets_small_group_not_split():
    model = _synthetic_model(n_blocks=3)
    cls = classify(model)
    assert "exps_gu:head" not in cls.buckets
    assert "exps_gu" in cls.buckets
    assert "attn" in cls.buckets and "attn:edge" not in cls.buckets


def test_mtp_layers_excluded():
    model = _synthetic_model(n_blocks=41, nextn=1)
    cls = classify(model)
    all_bucket_tensors = {t.name for b in cls.buckets.values() for t in b.tensors}
    assert not any(name.startswith("blk.40.") for name in all_bucket_tensors)


def test_severity_chain_deliverable_order():
    assert SEVERITY_CHAIN == ["q8_0", "q6_k", "q5_k", "q4_k", "iq4_nl",
                              "iq4_xs", "iq3_s", "q3_k", "iq3_xxs", "q2_k",
                              "iq2_xs", "iq2_xxs", "iq1_m", "iq1_s"]
    assert SEVERITY_RANK["iq4_nl"] == SEVERITY_RANK["iq4_xs"] == SEVERITY_RANK["q4_k"]


def test_degradation_chain_strict_size_steps():
    model = _synthetic_model()
    cls = classify(model)
    menus = unit_menus(cls)
    from mapex2.recipes import degradation_chain
    ch = degradation_chain(menus["exps_gu:tail"])
    assert ch[0] == "q8_0" and ch[-1] == "iq1_s"
    assert all(menus["exps_gu:tail"][a] > menus["exps_gu:tail"][b]
               for a, b in zip(ch, ch[1:]))
    # q4_k и iq4_nl дают равные байты — в цепочке только один из них
    q4k, iq4nl = menus["exps_gu:tail"]["q4_k"], menus["exps_gu:tail"]["iq4_nl"]
    if q4k == iq4nl:
        assert not ("q4_k" in ch and "iq4_nl" in ch)


def test_all_tier_templates_defined():
    assert sorted(TIER_TEMPLATES) == list(range(1, N_TIERS + 1))
    for tier, tmpl in TIER_TEMPLATES.items():
        for key, ty in tmpl.items():
            assert ty in SEVERITY_RANK, (tier, key, ty)


# ------------------------------------------------------------ ступени (а) ----

def _ladder(path):
    with open(path) as f:
        return json.load(f)


def test_targets_mellum_exact():
    mn, mx = 3747632128, 12921828352
    lad = _ladder(MELLUM_LADDER)
    for t in lad["tiers"]:
        assert target_bytes(t["tier"], mn, mx) == t["target_bytes"]


def test_targets_ornith_exact():
    mn, mx = round(8.5 * GB), round(36.0 * GB)
    lad = _ladder(ORNITH_LADDER)
    for t in lad["tiers"]:
        assert target_bytes(t["tier"], mn, mx) == t["target_bytes"]


def test_targets_endpoints_and_monotonic():
    mn, mx = 1000, 9000
    ts = ladder_targets(mn, mx)
    assert len(ts) == 15
    assert ts[0] == mx and ts[-1] == mn
    assert all(a > b for a, b in zip(ts, ts[1:]))
    with pytest.raises(ValueError):
        target_bytes(0, mn, mx)
    with pytest.raises(ValueError):
        target_bytes(16, mn, mx)


# ------------------------------------------------------- метаданные (б, в) ----

@functools.lru_cache(maxsize=None)
def _ornith():
    m = read_gguf_meta(ORNITH_GGUF)
    return m, classify(m)


@functools.lru_cache(maxsize=None)
def _mellum():
    m = read_gguf_meta(MELLUM_GGUF)
    return m, classify(m)


def _formula_md_group_gibs():
    """Значения колонки base, ГиБ из reports/formula.md (таблица групп §2)."""
    return {"attn": 2.39, "exps_gu": 40.0, "exps_d": 20.0,
            "shexp": 0.23, "embed": 1.89}


@requires_ornith_gguf
def test_ornith_group_base_bytes_match_formula_md():
    model, cls = _ornith()
    consts = _formula_md_group_gibs()
    for g in ("attn", "exps_gu", "exps_d", "shexp", "embed"):
        keys = [k for k in cls.buckets if cls.buckets[k].group == g]
        base = sum(t.n_bytes for k in keys for t in cls.buckets[k].tensors)
        expect = consts[g] * GB
        assert abs(base - expect) <= 0.02 * expect, \
            "%s: base %.3f GiB != %.3f GiB (formula.md)" % (g, base / GB, consts[g])


@requires_ornith_gguf
@requires_ornith_manifest
def test_ornith_all_14_types_match_manifest_within_1pct():
    model, cls = _ornith()
    with open(ORNITH_MANIFEST) as f:
        man = json.load(f)["tensors"]
    for ty in SEVERITY_CHAIN:
        computed = model_type_bytes(model, ty, cls)
        measured = 0
        for name, td in man.items():
            v = td["variants"][ty]
            measured += v["bytes"] if v.get("quantized") else td["base_bytes"]
        assert abs(computed - measured) <= 0.01 * measured, \
            "%s: computed %d != measured %d (%.4f%%)" % (
                ty, computed, measured, (computed - measured) / measured * 100)


@requires_ornith_gguf
def test_ornith_metadata_shape():
    model, cls = _ornith()
    assert model.arch == "qwen35moe"
    assert model.nextn_layers == 1 and model.base_block_count == 40
    assert len(model.tensors) == 753
    assert model.mtp_blocks == {40}


@requires_mellum_gguf
def test_mellum_q8_0_anchor_exact():
    """(в): расчётный размер «вся модель в q8_0» = 12921828352 байт ±1%."""
    model, cls = _mellum()
    s_min, s_max = compute_anchors(model, cls)
    assert abs(s_max - 12921828352) <= 0.01 * 12921828352
    assert s_min < s_max


@requires_mellum_gguf
def test_mellum_metadata_shape():
    model, cls = _mellum()
    assert model.arch == "mellum"
    assert model.nextn_layers == 0 and model.base_block_count == 28
    assert len(model.tensors) == 339
    # head = 20% от 28 блоков -> 6 блоков
    assert cls.buckets["exps_gu:head"].blocks == list(range(6))
    assert cls.buckets["attn:edge"].blocks == [0, 27]
    assert "shexp" not in cls.buckets  # у Mellum нет shared expert


# --------------------------------------------------------- рецепты tier'ов ----

def _check_invariants(recipe):
    assign = recipe.assignment
    expert_rank = min(SEVERITY_RANK[assign[k]] for k in assign
                      if k in EXPERT_BUCKETS)
    for k in assign:
        if k in ATTN_BUCKETS:
            assert SEVERITY_RANK[assign[k]] <= expert_rank, (k, assign)
    for hi, lo in INVARIANT_PAIRS:
        if hi in assign and lo in assign:
            assert SEVERITY_RANK[assign[hi]] <= SEVERITY_RANK[assign[lo]], \
                (hi, assign[hi], lo, assign[lo])


@pytest.mark.parametrize("model_kind", ["mellum", "ornith"])
def test_recipes_all_15_tiers_within_tolerance(model_kind):
    if model_kind == "mellum":
        model, cls = _mellum()
        lad = _ladder(MELLUM_LADDER)
        mn, mx = lad["tiers"][-1]["target_bytes"], lad["tiers"][0]["target_bytes"]
    else:
        model, cls = _ornith()
        lad = _ladder(ORNITH_LADDER)
        mn, mx = lad["tiers"][-1]["target_bytes"], lad["tiers"][0]["target_bytes"]
    prev = None
    for t in lad["tiers"]:
        r = fit_recipe(model, mn, mx, tier=t["tier"], cls=cls)
        assert r.target == t["target_bytes"]
        dev = (r.estimated_bytes - r.target) / r.target
        assert abs(dev) <= 0.10, "tier %d: отклонение %+.2f%%" % (t["tier"], dev * 100)
        _check_invariants(r)
        if prev is not None:
            assert r.estimated_bytes < prev, "размеры ступеней не убывают"
        prev = r.estimated_bytes


def test_recipe_fits_arbitrary_target():
    model = _synthetic_model(n_blocks=8, nextn=0)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, size_bytes=(mn + mx) // 2, cls=cls)
    assert r.tier is None
    assert abs(r.estimated_bytes - r.target) <= 0.10 * r.target
    _check_invariants(r)


def test_recipe_tier1_is_all_q8_0():
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=1, cls=cls)
    assert set(r.assignment.values()) == {"q8_0"}
    assert r.estimated_bytes == mx


def test_recipe_size_estimation_matches_sum():
    """Оценка размера = fixed + сумма вёдер в назначенных типах."""
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=5, cls=cls)
    from mapex2.gguf_meta import quant_bytes as qb
    per_unit = sum(r.unit_bytes.values())
    assert r.estimated_bytes == r.fixed_bytes + per_unit
    for key, ty in r.assignment.items():
        assert r.unit_bytes[key] == sum(qb(t.n_elements, ty)
                                        for t in cls.buckets[key].tensors)


# ---------------------------------------------------------------- эмиссия ----

def test_tensor_type_file_lines():
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=6, cls=cls)
    lines = tensor_type_file(r).strip().splitlines()
    quantized = {t.name for b in cls.buckets.values() for t in b.tensors}
    seen = {}
    for line in lines:
        name, ty = line.split("=")
        assert name in quantized
        seen[name] = ty
    assert set(seen) == quantized
    for key, ty in r.assignment.items():
        for name in r.buckets[key]:
            assert seen[name] == ty


def test_rules_file_first_match_wins():
    import re
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=5, cls=cls)
    rules = []
    for line in rules_file(r, "/store").strip().splitlines():
        pat, path = line.split()
        rules.append((re.compile(pat), path.rsplit("/", 1)[-1][:-5]))
    # каждое квантуемое ведро покрывается ровно тем типом, что назначен
    for key, ty in r.assignment.items():
        for name in r.buckets[key]:
            for rx, t in rules:
                if rx.fullmatch(name):
                    assert t == ty, (name, t, ty)
                    break
            else:
                pytest.fail("rules не покрывают тензор %s" % name)


def test_recipe_to_dict_roundtrip():
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=3, cls=cls)
    d = recipe_to_dict(r)
    for k in ("tier", "target_bytes", "estimated_bytes", "assignment", "units"):
        assert k in d
    assert d["tier"] == 3 and d["assignment"] == r.assignment


# -------------------------------------------------------------------- CLI ----

def _write_synthetic_gguf(path):
    np = pytest.importorskip("numpy")
    gguf = pytest.importorskip("gguf")
    w = gguf.GGUFWriter(path, arch="testmoe")
    w.add_uint32("testmoe.block_count", 8)
    w.add_uint32("testmoe.nextn_predict_layers", 0)
    w.add_uint32("testmoe.expert_count", 8)
    for b in range(8):
        w.add_tensor("blk.%d.attn_q.weight" % b,
                     np.zeros((2048, 2048), dtype=np.float16))
        w.add_tensor("blk.%d.attn_norm.weight" % b,
                     np.zeros(2048, dtype=np.float32))
        w.add_tensor("blk.%d.ffn_gate_inp.weight" % b,
                     np.zeros((2048, 8), dtype=np.float32))
        w.add_tensor("blk.%d.ffn_gate_exps.weight" % b,
                     np.zeros((8, 2048, 768), dtype=np.float16))
        w.add_tensor("blk.%d.ffn_up_exps.weight" % b,
                     np.zeros((8, 2048, 768), dtype=np.float16))
        w.add_tensor("blk.%d.ffn_down_exps.weight" % b,
                     np.zeros((8, 768, 2048), dtype=np.float16))
    w.add_tensor("token_embd.weight", np.zeros((2048, 512), dtype=np.float16))
    w.add_tensor("output.weight", np.zeros((2048, 512), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_cli_synthetic_model(tmp_path):
    gguf_path = tmp_path / "tiny.gguf"
    _write_synthetic_gguf(str(gguf_path))
    out = subprocess.run(
        [sys.executable, "-m", "mapex2", str(gguf_path), "--tier", "5",
         "--breakdown"],
        capture_output=True, text=True, timeout=120,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0, out.stderr
    assert "рецепт ступени 5" in out.stdout
    assert "exps_gu:head" in out.stdout
    # tier 1 — всё в q8_0
    out1 = subprocess.run(
        [sys.executable, "-m", "mapex2", str(gguf_path), "--tier", "1"],
        capture_output=True, text=True, timeout=120,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out1.returncode == 0
    assert "q8_0" in out1.stdout
