"""Общие фикстуры тестов mapex2: пути к внешним материалам моделей.

Внешние файлы (GGUF-модели, ladder.json, manifest.json, отчёты) лежат в
каталогах проектов моделей; тесты, зависящие от них, помечаются skipif.
"""
import os

import pytest

ORNITH_DIR = "/Users/vasi.makarov/pr/models/Ornith-1.5-35B-A3B"
MELLUM_DIR = "/Users/vasi.makarov/pr/models/Mellum2-12B-A2.5B"

ORNITH_GGUF = os.path.join(ORNITH_DIR, "Ornith-1.5-35B-BF16.gguf")
MELLUM_GGUF = os.path.join(MELLUM_DIR, "Mellum2-12B-A2.5B-Thinking-bf16.gguf")
ORNITH_LADDER = os.path.join(ORNITH_DIR, "quant-ladder", "ladder.json")
MELLUM_LADDER = os.path.join(MELLUM_DIR, "quant-ladder", "ladder.json")
ORNITH_MANIFEST = os.path.join(ORNITH_DIR, "mix", "manifest.json")
MELLUM_MANIFEST = os.path.join(MELLUM_DIR, "mix", "manifest.json")
ORNITH_FORMULA_MD = os.path.join(ORNITH_DIR, "quant-ladder", "reports", "formula.md")

requires_ornith_gguf = pytest.mark.skipif(
    not os.path.exists(ORNITH_GGUF), reason="нет Ornith GGUF")
requires_mellum_gguf = pytest.mark.skipif(
    not os.path.exists(MELLUM_GGUF), reason="нет Mellum GGUF")
requires_ornith_ladder = pytest.mark.skipif(
    not os.path.exists(ORNITH_LADDER), reason="нет Ornith ladder.json")
requires_mellum_ladder = pytest.mark.skipif(
    not os.path.exists(MELLUM_LADDER), reason="нет Mellum ladder.json")
requires_ornith_manifest = pytest.mark.skipif(
    not os.path.exists(ORNITH_MANIFEST), reason="нет Ornith manifest.json")
