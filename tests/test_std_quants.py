"""Тесты --std-quants в batch_quantize.py: разбор флага (явный список /
дефолт / нормализация регистра / валидация имён), различение ключей kld.json
(числовые — ступени mAPEX2, имена квантов — std-кванты) и подхват std-файлов
режимом --readme-only."""
import pytest

from batch_quantize import (DEFAULT_STD_QUANTS, build_parser, find_std_files,
                            is_tier_key, main, mtp_bytes, parse_std_quants)


# ------------------------------------------------------------ разбор флага ---

def test_absent_flag_is_none():
    # Флаг не задан — std-кванты не квантизуются, поведение прежнее.
    assert parse_std_quants(None) is None


def test_bare_flag_gives_default_spectrum():
    got = parse_std_quants([[]])
    assert got == DEFAULT_STD_QUANTS
    assert got[0] == "Q8_0" and got[-1] == "IQ1_M" and len(got) == 10


def test_explicit_list_comma_and_space():
    got = parse_std_quants([["Q8_0,Q4_K_M", "IQ4_XS Q2_K"]])
    assert got == ["Q8_0", "Q4_K_M", "IQ4_XS", "Q2_K"]


def test_case_insensitive_and_dedup():
    got = parse_std_quants([["q8_0", "Q8_0,q4_k_m,Q4_K_M"]])
    assert got == ["Q8_0", "Q4_K_M"]


def test_repeated_flags_accumulate():
    got = parse_std_quants([["Q8_0"], ["Q6_K,IQ1_M"]])
    assert got == ["Q8_0", "Q6_K", "IQ1_M"]


def test_invalid_name_rejected():
    with pytest.raises(ValueError):
        parse_std_quants([["Q4-K-M"]])
    with pytest.raises(ValueError):
        parse_std_quants([["Q4 K_M;"]])


def test_numeric_name_rejected_tier_collision():
    # Числовые ключи kld.json "1".."15" заняты ступенями.
    with pytest.raises(ValueError):
        parse_std_quants([["15"]])


def test_parser_flag_roundtrip():
    args = build_parser().parse_args(
        ["m.gguf", "--std-quants", "Q8_0", "Q4_K_M",
         "--std-quants", "IQ4_XS"])
    assert parse_std_quants(args.std_quants) == ["Q8_0", "Q4_K_M", "IQ4_XS"]


def test_help_documents_flag_and_default():
    text = build_parser().format_help()
    assert "--std-quants" in text
    assert "Q8_0" in text and "IQ1_M" in text


# ------------------------------------------------------------- ключи kld.json ---

def test_tier_vs_std_keys_distinct():
    for tier in range(1, 16):
        assert is_tier_key(str(tier))
    for quant in DEFAULT_STD_QUANTS:
        assert not is_tier_key(quant)
    assert not is_tier_key("Q4_K_M")
    assert is_tier_key("10")  # числовые строки закреплены за ступенями


# --------------------------------------------------------------- README-only ---

def _make_out(tmp_path, tier1=True, q4km=True):
    out = tmp_path / "out"
    out.mkdir()
    if tier1:
        (out / "Model-Tier1.gguf").write_bytes(b"\x00")
    if q4km:
        (out / "Model-Q4_K_M.gguf").write_bytes(b"\x00")
    (out / "kld.json").write_text('{"1": 2.5, "Q4_K_M": {"kld": 1.5}}')
    return out


def test_readme_only_includes_std_table(tmp_path, capsys):
    out = _make_out(tmp_path, tier1=True, q4km=True)
    rc = main(["--readme-only", "--out", str(out),
               "--from", "1", "--to", "1"])
    assert rc == 0
    readme = (out / "README.md").read_text()
    assert "| tier | файл | размер, ГиБ |" in readme
    assert "## Стандартные кванты llama.cpp" in readme
    assert "Q4_K_M" in readme
    assert "2.5000" in readme and "1.5000" in readme
    assert "mAPEX2" in readme and "llama-quantize" in readme


def test_readme_only_without_std_files_no_std_section(tmp_path):
    out = _make_out(tmp_path, tier1=True, q4km=False)
    rc = main(["--readme-only", "--out", str(out),
               "--from", "1", "--to", "1"])
    assert rc == 0
    readme = (out / "README.md").read_text()
    assert "| tier | файл |" in readme
    assert "Стандартные кванты" not in readme


def test_find_std_files_skips_tiers(tmp_path):
    out = _make_out(tmp_path, tier1=True, q4km=True)
    found = find_std_files(str(out))
    assert set(found) == {"Q4_K_M"}
    assert found["Q4_K_M"][0] == "Model"


def test_readme_only_error_when_no_files(tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    with pytest.raises(SystemExit):
        main(["--readme-only", "--out", str(out)])


# ------------------------------------------------------------- MTP на оси X ---

def test_mtp_bytes_fallback_zero_on_fake_file(tmp_path, capsys):
    # Не-GGUF файл: предупреждение в stderr и mtp=0 (прежнее поведение).
    fake = tmp_path / "Model-Tier1.gguf"
    fake.write_bytes(b"\x00")
    assert mtp_bytes(str(fake)) == 0
    err = capsys.readouterr().err
    assert "предупреждение" in err and "Model-Tier1.gguf" in err


def test_readme_only_survives_fake_files(tmp_path, capsys):
    # readme-only на фейковых (не-GGUF) файлах не падает: mtp=0, график
    # строится по фактическому размеру, README обычный.
    out = _make_out(tmp_path, tier1=True, q4km=True)
    rc = main(["--readme-only", "--out", str(out), "--from", "1", "--to", "1"])
    assert rc == 0
    err = capsys.readouterr().err
    assert err.count("MTP") == 2  # по предупреждению на каждый файл
    readme = (out / "README.md").read_text()
    assert "| tier | файл | размер, ГиБ |" in readme
