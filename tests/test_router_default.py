"""Тесты дефолтного override роутера (решение по router-override-report.md,
модель flint-v1.1).

Фиксируются:
(а) ступени 9–14 — роутер ffn_gate_inp.weight по умолчанию q8_0; ступени
    1–8 — пин в исходном типе (F32), ступень 15 (тернарная) — не задевается;
(б) явный --override router=... пользователя побеждает дефолт;
(в) revert_group_override — обратная операция (фолбэк «как было»);
(г) проба поддержки override в ванильной llama.cpp (дифференциальный
    dry-run: строки ffn_gate_inp игнорируются — размеры проб равны) и
    фолбэк ensure_router_override_compatible с предупреждением.
"""
import stat

import pytest

from mapex2.gguf_meta import read_gguf_meta
from mapex2.groups import classify
from mapex2.recipes import (ROUTER_DEFAULT_TIERS, ROUTER_DEFAULT_TYPE,
                            TIER_TEMPLATES, _TEMPLATE_KEY_OF_BUCKET,
                            apply_default_router_override,
                            apply_group_override, default_router_type,
                            fit_recipe, revert_group_override,
                            ternary_recipe, tensor_type_file)
from mapex2.tiers import compute_anchors
from quantize_tier import (_ROUTER_PROBE_CACHE,
                           ensure_router_override_compatible,
                           prepare_recipe, router_overridden,
                           router_override_supported)
from test_mapex2 import _synthetic_model


def _tier_model():
    model = _synthetic_model(n_blocks=8)
    cls = classify(model)
    mn, mx = compute_anchors(model, cls)
    return model, cls, mn, mx


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    _ROUTER_PROBE_CACHE.clear()
    yield
    _ROUTER_PROBE_CACHE.clear()


# ------------------------------------------------------- дефолт (а) ----

def test_default_router_type_tiers():
    """q8_0 ровно на ступенях 9–14, None (пин) — на остальных."""
    assert ROUTER_DEFAULT_TIERS == frozenset(range(9, 15))
    assert default_router_type(8) is None
    assert default_router_type(15) is None
    for tier in range(9, 15):
        assert default_router_type(tier) == "q8_0"


@pytest.mark.parametrize("tier", range(1, 9))
def test_default_low_tiers_router_pinned(tier):
    model, cls, mn, mx = _tier_model()
    r = fit_recipe(model, mn, mx, tier=tier, cls=cls)
    apply_default_router_override(r, cls)
    assert r.assignment["router"] is None
    assert not any("ffn_gate_inp" in l
                   for l in tensor_type_file(r).splitlines())


@pytest.mark.parametrize("tier", range(9, 15))
def test_default_high_tiers_router_q8_0(tier):
    model, cls, mn, mx = _tier_model()
    base = fit_recipe(model, mn, mx, tier=tier, cls=cls)
    r = fit_recipe(model, mn, mx, tier=tier, cls=cls)
    apply_default_router_override(r, cls)
    assert r.assignment["router"] == "q8_0"
    lines = [l for l in tensor_type_file(r).strip().splitlines()
             if "ffn_gate_inp" in l]
    assert len(lines) == 8
    assert all(l.endswith("=q8_0") for l in lines)
    # q8_0 плотнее f32-пина: оценка меньше исторической (F32-пин) раскладки
    assert r.estimated_bytes < base.estimated_bytes


def test_default_not_applied_to_ternary():
    """Ступень 15 (тернарная) дефолтом не задевается: рецепт фиксированный."""
    model, cls, mn, mx = _tier_model()
    r = ternary_recipe(model, cls, mn, mx)
    before = (dict(r.assignment), list(r.ternary_rules), r.estimated_bytes)
    apply_default_router_override(r, cls)
    assert r.ternary is True
    assert (dict(r.assignment), list(r.ternary_rules),
            r.estimated_bytes) == before
    assert "router" not in r.assignment


def test_default_idempotent_when_already_overridden():
    """Роутер, уже переопределённый (не пин), дефолт не трогает."""
    model, cls, mn, mx = _tier_model()
    r = fit_recipe(model, mn, mx, tier=12, cls=cls)
    apply_group_override(r, "router", "bf16", cls)
    apply_default_router_override(r, cls)
    assert r.assignment["router"] == "bf16"


# ------------------------------------------- явный override побеждает ----

def test_explicit_override_wins_over_default():
    model, cls, mn, mx = _tier_model()
    r = fit_recipe(model, mn, mx, tier=12, cls=cls)
    apply_default_router_override(r, cls)          # дефолт: q8_0
    apply_group_override(r, "router", "bf16", cls)  # явный --override
    assert r.assignment["router"] == "bf16"
    lines = [l for l in tensor_type_file(r).strip().splitlines()
             if "ffn_gate_inp" in l]
    assert all(l.endswith("=bf16") for l in lines)


# ------------------------------------------------------- фолбэк (в) ----

def test_revert_group_override_roundtrip():
    """revert_group_override возвращает рецепт к исторической (F32-пин)
    раскладке: типы, оценка и tensor-type-file как у fit_recipe."""
    model, cls, mn, mx = _tier_model()
    base = fit_recipe(model, mn, mx, tier=12, cls=cls)
    r = fit_recipe(model, mn, mx, tier=12, cls=cls)
    apply_default_router_override(r, cls)
    assert r.assignment["router"] == "q8_0"
    revert_group_override(r, "router", cls)
    assert r.assignment["router"] is None
    assert r.estimated_bytes == base.estimated_bytes
    assert r.unit_bytes["router"] == base.unit_bytes["router"]
    assert not any("ffn_gate_inp" in l
                   for l in tensor_type_file(r).splitlines())


def test_router_overridden_flag():
    model, cls, mn, mx = _tier_model()
    r8 = fit_recipe(model, mn, mx, tier=8, cls=cls)
    assert router_overridden(r8) is False
    r12 = fit_recipe(model, mn, mx, tier=12, cls=cls)
    assert router_overridden(r12) is False
    apply_default_router_override(r12, cls)
    assert router_overridden(r12) is True


# --------------------------------- проба поддержки ванилью + фолбэк (г) ----

def _make_quantizer(tmp_path, body):
    p = tmp_path / "llama-quantize"
    p.write_text("#!/bin/sh\n%s\n" % body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


# Фейк, учитывающий строки ffn_gate_inp (модифицированный llama.cpp):
# размер зависит от типа роутера в tensor-type-file (q8_0 плотнее f32).
SUPPORTING = '''
tf=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--tensor-type-file" ]; then tf="$a"; fi
  prev="$a"
done
if grep -q "ffn_gate_inp.*=q8_0" "$tf" 2>/dev/null; then
  echo "quant size = 100.0 MiB"
else
  echo "quant size = 100.5 MiB"
fi
'''

# Фейк-ваниль: строки ffn_gate_inp игнорируются, размер всегда одинаков.
VANILLA = 'echo "quant size = 100.0 MiB"'


def _q80_recipe():
    model, cls, mn, mx = _tier_model()
    r = fit_recipe(model, mn, mx, tier=12, cls=cls)
    apply_default_router_override(r, cls)
    return r, cls


def test_router_override_supported_differential(tmp_path):
    quantizer = _make_quantizer(tmp_path, SUPPORTING)
    _, cls, _, _ = _tier_model()
    assert router_override_supported(quantizer, str(tmp_path / "m.gguf"),
                                     cls) is True


def test_router_override_vanilla_ignores_lines(tmp_path):
    quantizer = _make_quantizer(tmp_path, VANILLA)
    _, cls, _, _ = _tier_model()
    assert router_override_supported(quantizer, str(tmp_path / "m.gguf"),
                                     cls) is False


def test_router_override_probe_failure_means_unsupported(tmp_path, capsys):
    """Проба не удалась (бинарник падает) — трактуется как отсутствие
    поддержки (безопасный фолбэк)."""
    quantizer = _make_quantizer(tmp_path, "exit 3")
    _, cls, _, _ = _tier_model()
    assert router_override_supported(quantizer, str(tmp_path / "m.gguf"),
                                     cls) is False
    assert "проба" in capsys.readouterr().err


def test_ensure_falls_back_on_vanilla(tmp_path, capsys):
    """Ванильный бинарник: предупреждение, роутер возвращён в исходный тип,
    оценка совпадает с исторической (F32-пин) раскладкой."""
    quantizer = _make_quantizer(tmp_path, VANILLA)
    model, cls, mn, mx = _tier_model()
    base = fit_recipe(model, mn, mx, tier=12, cls=cls)
    r, _ = _q80_recipe()
    out = ensure_router_override_compatible(r, str(tmp_path / "m.gguf"),
                                            quantizer, cls=cls, label="T12")
    assert out.assignment["router"] is None
    assert out.estimated_bytes == base.estimated_bytes
    err = capsys.readouterr().err
    assert "ffn_gate_inp" in err and "предупреждение" in err


def test_ensure_keeps_recipe_on_supporting_binary(tmp_path, capsys):
    quantizer = _make_quantizer(tmp_path, SUPPORTING)
    model, cls, mn, mx = _tier_model()
    r, _ = _q80_recipe()
    before = r.estimated_bytes
    out = ensure_router_override_compatible(r, str(tmp_path / "m.gguf"),
                                            quantizer, cls=cls)
    assert out.assignment["router"] == "q8_0"
    assert out.estimated_bytes == before
    assert "предупреждение" not in capsys.readouterr().err


def test_ensure_noop_without_override(tmp_path, capsys):
    """Рецепт без override роутера (ступень 8): проба не запускается вовсе
    (фейк-бинарник падал бы — но ensure до него не доходит)."""
    quantizer = _make_quantizer(tmp_path, "exit 3")
    model, cls, mn, mx = _tier_model()
    r = fit_recipe(model, mn, mx, tier=8, cls=cls)
    out = ensure_router_override_compatible(r, str(tmp_path / "m.gguf"),
                                            quantizer, cls=cls)
    assert out.assignment["router"] is None
    assert capsys.readouterr().err == ""


def test_ensure_noop_for_ternary(tmp_path):
    """Тернарный рецепт не задевается фолбэком даже с ванильным бинарником."""
    quantizer = _make_quantizer(tmp_path, VANILLA)
    model, cls, mn, mx = _tier_model()
    r = ternary_recipe(model, cls, mn, mx)
    out = ensure_router_override_compatible(r, str(tmp_path / "m.gguf"),
                                            quantizer, cls=cls)
    assert out.ternary is True and "router" not in out.assignment


# --------------------------------------- prepare_recipe на реальном GGUF ----

def _write_moefile(tmp_path, n_blocks=8):
    """Минимальный MoE-GGUF (эксперты q8_0, роутер f32) для prepare_recipe."""
    import numpy as np
    from mapex2.gguf_meta import _import_gguf
    gguf = _import_gguf()
    p = tmp_path / "moe.gguf"
    w = gguf.GGUFWriter(str(p), arch="testmoe")
    w.add_uint32("testmoe.block_count", n_blocks)

    def add_q80(name, n_blocks_data=8):
        w.add_tensor(name, np.zeros(n_blocks_data * 34, dtype=np.uint8),
                     raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def add_f32(name, n):
        w.add_tensor(name, np.zeros(n, dtype=np.float32))

    for b in range(n_blocks):
        add_q80("blk.%d.attn_q.weight" % b)
        add_q80("blk.%d.ffn_gate_exps.weight" % b)
        add_q80("blk.%d.ffn_up_exps.weight" % b)
        add_q80("blk.%d.ffn_down_exps.weight" % b)
        add_f32("blk.%d.ffn_gate_inp.weight" % b, 2048 * 8)
    add_q80("token_embd.weight", 8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return p


def test_prepare_recipe_applies_router_default(tmp_path):
    p = _write_moefile(tmp_path)
    for tier in range(9, 15):
        _, _, recipe = prepare_recipe(str(p), tier)
        assert recipe.assignment["router"] == "q8_0", tier
    for tier in range(1, 9):
        _, _, recipe = prepare_recipe(str(p), tier)
        assert recipe.assignment["router"] is None, tier


def test_prepare_recipe_ternary_untouched(tmp_path):
    p = _write_moefile(tmp_path)
    _, _, recipe = prepare_recipe(str(p), 15)
    assert recipe.ternary is True
    assert "router" not in recipe.assignment
