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
from dataclasses import replace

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
from mapex2.recipes import (TIER_TEMPLATES, apply_group_override,
                            build_all_tiers, check_monotonicity,
                            template_assignment, ternary_recipe,
                            ternary_rules)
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
    assert group_of("blk.0.ffn_gate_inp.weight") == "router"
    # ffn_gate_inp_shexp — не роутер-вёдра (мелкий тензор вне групп)
    assert group_of("blk.0.ffn_gate_inp_shexp.weight") is None
    assert group_of("token_embd.weight") == "embed"
    assert group_of("output.weight") == "embed"
    # вне групп: нормы, ssm_conv1d, ssm_a/dt, MTP-веса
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
        add("blk.%d.attn_output.weight" % b, "bf16", 2048 * 2048)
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
    # роутер — своё ведро целиком, включая F32-тензоры
    router = cls.buckets["router"]
    assert len(router.tensors) == 39
    assert all(t.ggml_type == "f32" for t in router.tensors)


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
    # MTP-блок (последний) не входит в вёдра ни на какой ступени: его тип
    # задаёт политика ступени (см. test_mtp_policy_by_tier), а не шаблон
    assert not any(name.startswith("blk.40.") for name in all_bucket_tensors)


def test_tensor_type_file_anchors_and_pins_mtp():
    """Имена в tensor-type-file экранированы и анкорены (^...$): строки
    рецепта не совпадают regex_search'ом с чужими тензорами (регрессия:
    «output.weight=iq1_s» embed-вёдра подстрочно совпадала с MTP-тензором
    «blk.40.attn_output.weight» и навязывала ему iq1_s, требующий imatrix —
    Tier 15 падал). Шаблонный рецепт ступени 15 (как и ступени 1–6) держит
    квантуемый вес MTP-блока в исходном типе: строки закрепления в файле
    (иначе позиционный q8_0 деградировал бы его); тернарный рецепт
    (ternary_recipe) квантизует MTP по своим правилам — другой тест.
    """
    import re
    model = _synthetic_model(n_blocks=41, nextn=1)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=15, cls=cls)
    entries = {}
    for line in tensor_type_file(r).strip().splitlines():
        pat, ty = line.split("=", 1)
        entries[pat] = ty
        # (а) никакая строка не матчится re.search'ом с MTP-тензором,
        # кроме его собственной закреплённой строки (исходный тип)
        if re.search(pat, "blk.40.attn_output.weight"):
            assert ty == "bf16", line
    # (б) каждый MTP-тензор: квантуемый — ровно одна строка с исходным
    # типом; f32 (не квантизуется) — строк нет
    for t in model.tensors:
        if not t.name.startswith("blk.40."):
            continue
        hit = [ty for pat, ty in entries.items()
               if re.fullmatch(pat, t.name)]
        if t.quantizable:
            assert hit == [t.ggml_type], (t.name, hit)
        else:
            assert not hit, (t.name, hit)


def test_mtp_policy_by_tier():
    """Политика типа MTP/NextN-слоя по тирам («простая схема»):
    ступени 1–6 — pinned в исходном типе (и вне вёдер); 7–11 — весь
    квантуемый вес MTP q6_k; 12–14 — q4_k; 15 — тернарный рецепт
    (эксперты MTP PTQ1_0, остальное Q4_K). Оценка размера на 7+ учитывает
    MTP-байты по блочной структуре типа политики."""
    import re
    model = _synthetic_model(n_blocks=41, nextn=1)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    mtp_quant = [t for t in model.tensors
                 if t.name.startswith("blk.40.") and t.quantizable]
    assert mtp_quant  # в синтетике у MTP есть квантуемый вес

    # ступени 1–6: pinned в исходном типе, в mtp-полях пусто
    for tier in (1, 5, 6):
        r = fit_recipe(model, mn, mx, tier=tier, cls=cls)
        assert r.mtp == {} and r.mtp_bytes == 0, tier
        mtp_pinned = {n: ty for n, ty in r.pinned.items()
                      if n.startswith("blk.40.")}
        assert mtp_pinned, tier
        assert set(mtp_pinned.values()) == {"bf16"}, tier
        # на tier 1 оценка совпадает с S_max (всё, включая MTP, в q8_0
        # нельзя: MTP pinned — оценка = S_max по определению якорей)
        if tier == 1:
            assert r.estimated_bytes == mx

    # ступень 7: весь квантуемый вес MTP — q6_k, вне pinned
    r7 = fit_recipe(model, mn, mx, tier=7, cls=cls)
    assert set(r7.mtp) == {t.name for t in mtp_quant}
    assert set(r7.mtp.values()) == {"q6_k"}
    assert not any(n.startswith("blk.40.") for n in r7.pinned)
    assert r7.mtp_bytes == sum(quant_bytes(t.n_elements, "q6_k")
                               for t in mtp_quant)
    assert r7.estimated_bytes == (r7.fixed_bytes + r7.mtp_bytes
                                  + sum(r7.unit_bytes.values()))

    # ступень 12: q4_k
    r12 = fit_recipe(model, mn, mx, tier=12, cls=cls)
    assert set(r12.mtp.values()) == {"q4_k"}
    assert r12.mtp_bytes == sum(quant_bytes(t.n_elements, "q4_k")
                                for t in mtp_quant)

    # tensor_type_file: на tier 7 нет pinned-строк для MTP, каждая строка
    # MTP-тензора — анкоренная с типом политики
    lines = [line.split("=", 1)
             for line in tensor_type_file(r7).strip().splitlines()]
    for t in mtp_quant:
        hits = [ty for pat, ty in lines if re.fullmatch(pat, t.name)]
        assert hits == ["q6_k"], (t.name, hits)
    for pat, ty in lines:
        if re.search(pat, "blk.40.attn_q.weight"):
            assert ty == "q6_k" and pat.startswith("^blk\\.40\\."), (pat, ty)

    # rules_file на tier 7: специфичное анкоренное правило MTP перед
    # generic-правилами, тип политики
    rules = []
    for line in rules_file(r7, "/store").strip().splitlines():
        pat, path = line.split()
        rules.append((re.compile(pat), path.rsplit("/", 1)[-1][:-5]))
    first_mtp_hit = next(rx for rx, _ in rules
                         if rx.search("blk.40.ffn_gate_exps.weight"))
    for t in mtp_quant:
        hits = [ty for rx, ty in rules if rx.fullmatch(t.name)]
        assert hits == ["q6_k"], (t.name, hits)
    assert rules[0][0].pattern.startswith("^blk\\.(?:40)\\.")
    assert first_mtp_hit.pattern.startswith("^blk\\.(?:40)\\.")
    # на tier 5 MTP в rules не попадает (остаётся в base)
    r5 = fit_recipe(model, mn, mx, tier=5, cls=cls)
    for line in rules_file(r5, "/store").strip().splitlines():
        assert not re.search(line.split()[0], "blk.40.attn_q.weight")

    # ступень 15: тернарный рецепт — MTP-правила PTQ1_0/Q4_K как раньше
    tr = ternary_recipe(model, cls, mn, mx)
    assert tr.ternary_rules[0] == (
        r"^blk\.40\.ffn_(gate|up|down)_exps\.weight", "ptq1_0")
    assert tr.ternary_rules[1] == (r"^blk\.40\..*", "q4_k")
    assert tr.mtp == {} and tr.pinned == {}


def test_rules_file_anchored_generic_patterns():
    """Generic-паттерны rules-файла анкорены: embed-тело
    «(?:token_embd|output)\.weight» не матчится подстрочно с
    attn_output-тензором вне рецепта."""
    import re
    model = _synthetic_model(n_blocks=41, nextn=1)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=15, cls=cls)
    rules = []
    for line in rules_file(r, "/store").strip().splitlines():
        pat, path = line.split()
        rules.append((re.compile(pat), path.rsplit("/", 1)[-1][:-5]))
    for victim in ("blk.40.attn_output.weight", "blk.7.attn_output.weight"):
        hits = [t for rx, t in rules if rx.search(victim)]
        if victim.startswith("blk.40."):
            assert hits == []  # MTP-тензор вне рецепта: не матчится ничем
        else:
            assert hits == [r.assignment["attn:mid"]], (victim, hits)


def test_severity_chain_deliverable_order():
    assert SEVERITY_CHAIN == ["q8_0", "q6_k", "q5_k", "q4_k", "iq4_nl",
                              "iq4_xs", "iq3_s", "q3_k", "iq3_xxs", "q2_k",
                              "iq2_xs", "iq2_xxs", "iq1_m", "iq1_s"]
    assert SEVERITY_RANK["iq4_nl"] == SEVERITY_RANK["iq4_xs"] == SEVERITY_RANK["q4_k"]


def test_all_tier_templates_defined():
    assert sorted(TIER_TEMPLATES) == list(range(1, N_TIERS + 1))
    for tier, tmpl in TIER_TEMPLATES.items():
        for key, ty in tmpl.items():
            assert ty in SEVERITY_RANK, (tier, key, ty)


def test_tier15_template_attn_embed_not_deeper_than_iq3_s():
    """Инвариант качества Tier 15: attn-вёдра и embed не глубже iq3_s
    (эксперты — iq1_s, shexp — iq3_s): attn_output и embedding — тензоры
    внимания, никогда не квантуются «в самый пол»."""
    tmpl = TIER_TEMPLATES[15]
    for key in ("attn_edge", "attn_mid", "embed"):
        assert SEVERITY_RANK[tmpl[key]] <= SEVERITY_RANK["iq3_s"], \
            (key, tmpl[key])
    # эксперты остаются на дне шкалы
    assert tmpl["gu_head"] == tmpl["gu_tail"] == \
        tmpl["d_head"] == tmpl["d_tail"] == "iq1_s"
    assert tmpl["shexp"] == "iq3_s"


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
def test_recipes_all_15_tiers_exact_template(model_kind):
    """Рецепт каждой ступени — точное совпадение с шаблоном (без подгонки)."""
    if model_kind == "mellum":
        model, cls = _mellum()
        lad = _ladder(MELLUM_LADDER)
    else:
        model, cls = _ornith()
        lad = _ladder(ORNITH_LADDER)
    mn, mx = lad["tiers"][-1]["target_bytes"], lad["tiers"][0]["target_bytes"]
    for t in lad["tiers"]:
        r = fit_recipe(model, mn, mx, tier=t["tier"], cls=cls)
        assert r.assignment == template_assignment(t["tier"], list(cls.buckets)), \
            "tier %d: раскладка не совпадает с шаблоном" % t["tier"]
        _check_invariants(r)


def test_recipe_tier1_is_all_q8_0():
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=1, cls=cls)
    # роутер по умолчанию пиннут в исходном типе (F32), остальное q8_0
    assert {v for v in r.assignment.values() if v is not None} == {"q8_0"}
    assert r.assignment["router"] is None
    assert r.estimated_bytes == mx


# ------------------------------------------------- монотонность диапазона ----

def test_check_monotonicity_inversion_warning(capsys):
    """Инверсия (размер ступени N+1 больше ступени N) — предупреждение
    в stderr с именами ступеней, размерами и различающимися вёдрами."""
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r1 = fit_recipe(model, mn, mx, tier=1, cls=cls)
    r2 = fit_recipe(model, mn, mx, tier=2, cls=cls)
    assert r1.estimated_bytes > r2.estimated_bytes
    inv2 = replace(r2, estimated_bytes=r1.estimated_bytes + 1234)
    check_monotonicity([r1, inv2])
    err = capsys.readouterr().err
    assert "инверсия" in err
    assert "ступени 2" in err and "ступени 1" in err
    assert "ГиБ" in err  # размеры ступеней присутствуют в сообщении
    # различающееся ведро между шаблонами tier 1 и 2 — exps_gu:tail
    assert "exps_gu:tail: q8_0→q6_k" in err


def test_check_monotonicity_identical_layouts_warning(capsys):
    """Совпадающие раскладки соседних ступеней — предупреждение в stderr."""
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r2 = fit_recipe(model, mn, mx, tier=2, cls=cls)
    r2_clone = replace(r2, tier=3)
    check_monotonicity([r2, r2_clone])
    err = capsys.readouterr().err
    assert "совпадают" in err
    assert "ступеней 2 и 3" in err


def test_check_monotonicity_equal_sizes_different_layouts_silent(capsys):
    """Равные размеры при различных раскладках — допустимы, без предупреждения."""
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r2 = fit_recipe(model, mn, mx, tier=2, cls=cls)
    r3 = fit_recipe(model, mn, mx, tier=3, cls=cls)
    assert r2.assignment != r3.assignment
    check_monotonicity([replace(r3, estimated_bytes=r2.estimated_bytes), r2])
    assert capsys.readouterr().err == ""


def test_build_all_tiers_returns_recipes_as_is_on_inversion(
        monkeypatch, capsys):
    """При инверсии build_all_tiers печатает предупреждение и возвращает
    рецепты без изменений (типы не двигаются)."""
    import mapex2.recipes as recipes_mod
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    genuine = [fit_recipe(model, mn, mx, tier=t, cls=cls)
               for t in range(1, 16)]
    # инверсия: рецепт ступени 2 искусственно крупнее ступени 1;
    # assignment (типы вёдер) при этом не трогается
    fake = list(genuine)
    fake[1] = replace(genuine[1],
                      estimated_bytes=genuine[0].estimated_bytes + 10 ** 9)
    by_tier = {r.tier: r for r in fake}
    monkeypatch.setattr(
        recipes_mod, "fit_recipe",
        lambda model_, mn_, mx_, tier, cls=None: by_tier[tier])
    out = recipes_mod.build_all_tiers(model, mn, mx, cls=cls)
    assert out == fake  # рецепты возвращены как есть
    assert [r.tier for r in out] == list(range(1, 16))
    assert all(out[i].assignment == genuine[i].assignment  # типы не двигались
               for i in range(15))
    err = capsys.readouterr().err
    assert "инверсия" in err and "ступени 2" in err and "ступени 1" in err


def test_build_all_tiers_synthetic_no_warning(capsys):
    # 40 блоков: эксперты доминируют над embed — реалистичные пропорции
    model = _synthetic_model(n_blocks=40)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    recipes = build_all_tiers(model, mn, mx, cls=cls)
    assert capsys.readouterr().err == ""
    sizes = [r.estimated_bytes for r in recipes]
    assert all(a > b for a, b in zip(sizes, sizes[1:])), sizes
    for a, b in zip(recipes, recipes[1:]):
        assert a.assignment != b.assignment, (a.tier, b.tier)


@pytest.mark.parametrize("model_kind", ["mellum", "ornith"])
def test_build_all_tiers_reference_models_no_warning(model_kind, capsys):
    """Референс-модели: размеры не возрастают с номером ступени, раскладки
    соседних ступеней различаются. Для модели с MTP-слоем (Ornith) ожидаема
    ровно одна инверсия 14→15: по политике ступеней 7–14 MTP квантуется
    (на T14 — q4_k), а шаблонный Tier 15 держит MTP в исходном типе
    (фактическая ступень 15 — тернарный рецепт с фиксированным размером
    ~8.50 ГиБ, из диапазона проверки исключён намеренно). У модели без
    MTP (Mellum) предупреждений нет."""
    if model_kind == "mellum":
        model, cls = _mellum()
        expect_inversion = False
    else:
        model, cls = _ornith()
        expect_inversion = True
    mn, mx = compute_anchors(model, cls)
    recipes = build_all_tiers(model, mn, mx, cls=cls)
    err = capsys.readouterr().err
    sizes = [r.estimated_bytes for r in recipes]
    if expect_inversion:
        assert "инверсия" in err and "ступени 15" in err and "ступени 14" in err
        # вёдра шаблонных ступеней 1..14 монотонны по размеру
        assert all(a >= b for a, b in zip(sizes[:14], sizes[1:14])), sizes
    else:
        assert err == ""
        assert all(a >= b for a, b in zip(sizes, sizes[1:])), sizes
    for a, b in zip(recipes, recipes[1:]):
        assert a.assignment != b.assignment, (a.tier, b.tier)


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
        if ty is None:
            # ведро-пин (роутер): байты — исходные
            assert r.unit_bytes[key] == sum(t.n_bytes
                                            for t in cls.buckets[key].tensors)
            continue
        assert r.unit_bytes[key] == sum(qb(t.n_elements, ty)
                                        for t in cls.buckets[key].tensors)


# ---------------------------------------------------------------- эмиссия ----

def test_tensor_type_file_lines():
    import re
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=6, cls=cls)
    lines = tensor_type_file(r).strip().splitlines()
    quantized = {t.name for key, ty in r.assignment.items()
                 if ty is not None for t in cls.buckets[key].tensors}
    quantized |= set(r.pinned)
    seen = {}
    for line in lines:
        pat, ty = line.split("=", 1)
        m = re.fullmatch(r"\^(.+)\$", pat)
        assert m, "имя не анкорено: %r" % pat
        cand = [n for n in quantized if re.escape(n) == m.group(1)]
        assert len(cand) == 1, "имя не совпадает с тензором: %r" % pat
        seen[cand[0]] = ty
    assert set(seen) == quantized
    for key, ty in r.assignment.items():
        if ty is None:
            # роутер-пин: f32-членам строк нет, квантуемые — с исходным типом
            for name in r.buckets[key]:
                t = next(t for t in cls.buckets[key].tensors
                         if t.name == name)
                if t.quantizable:
                    assert seen[name] == t.ggml_type
                else:
                    assert name not in seen
            continue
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
    # каждое квантуемое ведро покрывается ровно тем типом, что назначен;
    # ведро-пин (роутер) в variants-замере не участвует
    for key, ty in r.assignment.items():
        if ty is None:
            for name in r.buckets[key]:
                assert not any(rx.fullmatch(name) for rx, _ in rules), name
            continue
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
    for k in ("tier", "estimated_bytes", "assignment", "units"):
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


# ---------------------------------------------------------------- роутер ----

def test_router_pinned_by_default():
    """Роутер ffn_gate_inp по умолчанию вне квантизации: тип-пин (None),
    байты вёдер — исходные, строк в tensor-type-file нет."""
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    r = fit_recipe(model, mn, mx, tier=12, cls=cls)
    assert r.assignment["router"] is None
    assert r.unit_bytes["router"] == sum(t.n_bytes
                                         for t in cls.buckets["router"].tensors)
    assert not any("ffn_gate_inp" in l
                   for l in tensor_type_file(r).splitlines())


def test_router_override_bf16_q8_0():
    """--override router=bf16|q8_0: тип вёдер, анкоренные строки в
    tensor-type-file, размер пересчитывается (bf16 < q8_0 < пин)."""
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    base = fit_recipe(model, mn, mx, tier=12, cls=cls)
    sizes = {}
    for ty in ("bf16", "q8_0"):
        r = fit_recipe(model, mn, mx, tier=12, cls=cls)
        apply_group_override(r, "router", ty, cls)
        assert r.assignment["router"] == ty
        lines = [l for l in tensor_type_file(r).strip().splitlines()
                 if "ffn_gate_inp" in l]
        assert len(lines) == 8
        assert all(l.endswith("=" + ty) for l in lines)
        sizes[ty] = r.estimated_bytes
    # q8_0 (~1.06 байта/эл.) плотнее bf16 (2 байта/эл.), оба меньше пина F32
    assert sizes["q8_0"] < sizes["bf16"] < base.estimated_bytes


def test_ternary_router_stays_f32():
    """Тернарный рецепт не квантизует роутер: ведро без типа, явное правило
    f32 до catch-all (иначе «.*» навязал бы роутеру Q4_K)."""
    import re
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    r = ternary_recipe(model, cls)
    assert "router" not in r.assignment
    # первый совпавший паттерн выигрывает (llama-quantize regex_search)
    hit = next(ty for pat, ty in ternary_rules(model)
               if re.search(pat, "blk.0.ffn_gate_inp.weight"))
    assert hit == "f32"
