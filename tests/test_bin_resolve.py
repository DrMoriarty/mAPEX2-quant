"""Тесты резолва llama-бинарников: --bin DIR → MAPEX2_BIN_DIR → PATH.

Проверяются приоритеты схемы и внятный отказ (SystemExit с подсказкой про
--bin DIR и MAPEX2_BIN_DIR), когда бинарник не найден ни одним из способов.
"""
import os
import stat

import pytest

from quantize_tier import BIN_DIR_ENV, resolve_binary


def _make_bin(tmp_path, *names):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    for name in names:
        p = bin_dir / name
        p.write_text("#!/bin/sh\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(bin_dir)


def test_flag_beats_env(tmp_path, monkeypatch):
    flag_dir = _make_bin(tmp_path / "flag", "llama-quantize")
    env_dir = _make_bin(tmp_path / "env", "llama-quantize")
    monkeypatch.setenv(BIN_DIR_ENV, env_dir)
    got = resolve_binary(flag_dir, "llama-quantize")
    assert got == os.path.join(flag_dir, "llama-quantize")


def test_env_used_when_no_flag(tmp_path, monkeypatch):
    env_dir = _make_bin(tmp_path, "llama-quantize", "llama-perplexity")
    monkeypatch.setenv(BIN_DIR_ENV, env_dir)
    assert resolve_binary(None, "llama-quantize") == \
        os.path.join(env_dir, "llama-quantize")
    assert resolve_binary(None, "llama-perplexity") == \
        os.path.join(env_dir, "llama-perplexity")


def test_path_fallback(tmp_path, monkeypatch):
    path_dir = _make_bin(tmp_path, "llama-quantize")
    monkeypatch.delenv(BIN_DIR_ENV, raising=False)
    monkeypatch.setenv("PATH", path_dir)
    assert resolve_binary(None, "llama-quantize") == \
        os.path.join(path_dir, "llama-quantize")


def test_not_found_error_mentions_flag_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv(BIN_DIR_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))  # пустой PATH
    with pytest.raises(SystemExit) as e:
        resolve_binary(None, "llama-quantize")
    msg = str(e.value)
    assert "--bin" in msg and BIN_DIR_ENV in msg


def test_flag_dir_missing_binary_error(tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv(BIN_DIR_ENV, _make_bin(tmp_path, "llama-quantize"))
    # флаг сильнее env: даже при рабочем env неверный --bin — отказ
    with pytest.raises(SystemExit):
        resolve_binary(str(empty_dir), "llama-quantize")


def test_env_dir_missing_binary_error(tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv(BIN_DIR_ENV, str(empty_dir))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        resolve_binary(None, "llama-quantize")
    assert BIN_DIR_ENV in str(e.value)
