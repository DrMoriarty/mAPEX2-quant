"""Чтение метаданных GGUF-файла (без деквантизации) через пакет gguf.

Из файла берутся только заголовок и таблица тензоров: имя тензора, число
элементов, исходный GGML-тип и фактический размер данных в файле. Для оценки
размера в произвольном квантованном типе используется блочная структура типа
GGML_QUANT_SIZES (block_size, type_size):

    bytes = ceil(n_elements / block_size) * type_size

Пакет gguf опционален: если он не импортируется (нет numpy), используется
встроенная копия таблицы GGML_QUANT_SIZES, а путь к gguf-py берётся из
переменной окружения MAPEX2_GGUF_PY либо из стандартных расположений локальных
чекаутов llama.cpp.
"""
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

GGUF_PY_PATH_ENV = "MAPEX2_GGUF_PY"

# Локальные чекауты, где лежит gguf-py (используются только если пакет gguf
# не установлен в окружении).
_GGUF_PY_CANDIDATES = [
    "/Users/vasi.makarov/pr/atomic-llama-cpp-turboquant/gguf-py",
    "/Users/vasi.makarov/pr/llama.cpp/gguf-py",
]

# Встроенная копия gguf-py GGML_QUANT_SIZES: ggml-тип -> (block_size, type_size).
GGML_QUANT_SIZES = {
    "f32": (1, 4),
    "f16": (1, 2),
    "q4_0": (32, 18),
    "q4_1": (32, 20),
    "q5_0": (32, 22),
    "q5_1": (32, 24),
    "q8_0": (32, 34),
    "q8_1": (32, 40),
    "q2_k": (256, 84),
    "q3_k": (256, 110),
    "q4_k": (256, 144),
    "q5_k": (256, 176),
    "q6_k": (256, 210),
    "q8_k": (256, 292),
    "iq2_xxs": (256, 66),
    "iq2_xs": (256, 74),
    "iq3_xxs": (256, 98),
    "iq1_s": (256, 50),
    "iq4_nl": (32, 18),
    "iq3_s": (256, 110),
    "iq2_s": (256, 82),
    "iq4_xs": (256, 136),
    "i8": (1, 1),
    "i16": (1, 2),
    "i32": (1, 4),
    "i64": (1, 8),
    "f64": (1, 8),
    "iq1_m": (256, 56),
    "bf16": (1, 2),
    "tq1_0": (256, 54),
    "tq2_0": (256, 66),
    "mxfp4": (32, 17),
    # Тернарный тип Prism (atomic-llama-cpp-turboquant): 1.75 bpw, группа 128 —
    # 28 байт на 128 весов. В таблице gguf-py отсутствует (кастомный тип),
    # размер снят с dry-run llama-quantize (268435456 эл. -> 56.00 MiB).
    "ptq1_0": (128, 28),
}

# Типы, НЕ являющиеся квантуемым весом: F32 — роутеры, нормы, ssm_conv1d,
# ssm_a/dt и т.п., плюс целочисленные служебные. Всё прочее (f16, bf16 и
# любые k/i-кванты) — квантуемый вес: размер в целевом типе считается по
# n_elements и блочной структуре, исходный квант значения не имеет
# (перезаквантизация уже квантизованного GGUF даёт тот же размер).
NON_WEIGHT_TYPES = ("f32", "f64", "i8", "i16", "i32", "i64")

BLK_RE = re.compile(r"blk\.(\d+)\.")

# KV-ключи метаданных WHT-фолдинга (gguf_hadamard_fold): их наличие означает,
# что модель уже сфолднута — повторный фолдинг испортил бы её.
PRISM_HADAMARD_KEYS = (
    "prism.hadamard.version",
    "prism.hadamard.block_size",
    "prism.hadamard.sign_mode",
)

# Сплит-GGUF (формат llama.cpp/unsloth): <base>-000NN-of-NNNNNN.gguf.
# Весь KV-блок метаданных лежит в первом шарде (tensor_count = 0 в остальных),
# тензоры распределены по всем шардам.
GGUF_SPLIT_RE = re.compile(
    r"^(?P<base>.*)-(?P<first>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE)


def _split_shard_paths(path: str) -> List[str]:
    """Список шард(-ов) GGUF: для сплита — все шарды 1..total, иначе сам файл."""
    m = GGUF_SPLIT_RE.match(os.path.basename(path))
    if not m:
        return [path]
    d = os.path.dirname(path) or "."
    base = m.group("base")
    total = int(m.group("total"))
    return [os.path.join(d, "%s-%05d-of-%05d.gguf" % (base, i, total))
            for i in range(1, total + 1)]


def quant_bytes(n_elements: int, ggml_type: str) -> int:
    """Размер тензора из n_elements в типе ggml_type по блочной структуре."""
    try:
        block_size, type_size = GGML_QUANT_SIZES[ggml_type]
    except KeyError:
        raise ValueError("неизвестный ggml-тип: %r" % ggml_type)
    return -(-n_elements // block_size) * type_size


@dataclass
class TensorInfo:
    name: str
    ggml_type: str          # исходный тип, нижний регистр ("bf16", "f32", ...)
    n_elements: int
    n_bytes: int            # фактический размер данных в файле
    shape: Tuple[int, ...] = ()

    @property
    def quantizable(self) -> bool:
        return self.ggml_type not in NON_WEIGHT_TYPES

    @property
    def block(self) -> Optional[int]:
        mm = BLK_RE.match(self.name)
        return int(mm.group(1)) if mm else None


@dataclass
class GgufModel:
    path: str
    arch: str
    block_count: int                 # blk.N в файле, включая MTP-слой
    nextn_layers: int                # <arch>.nextn_predict_layers (0 если нет)
    tensors: List[TensorInfo]
    prism_hadamard: Dict[str, object] = field(default_factory=dict)
    """Метаданные prism.hadamard.* (пусто — модель не фолдована)."""

    @property
    def base_block_count(self) -> int:
        """Число «обычных» блоков без MTP/NextN-слоя."""
        return self.block_count - self.nextn_layers

    @property
    def mtp_blocks(self) -> set:
        """Блоки MTP/NextN — вне вёдер (грузятся из базы; их квантуемый вес
        квантуется по политике ступени — recipes.MTP_POLICY_TYPES)."""
        return set(range(self.base_block_count, self.block_count))

    def tensor(self, name: str) -> Optional[TensorInfo]:
        for t in self.tensors:
            if t.name == name:
                return t
        return None


def _import_gguf():
    try:
        import gguf
        return gguf
    except ImportError:
        pass
    candidates = []
    env = os.environ.get(GGUF_PY_PATH_ENV)
    if env:
        candidates.append(env)
    candidates.extend(_GGUF_PY_CANDIDATES)
    for p in candidates:
        if os.path.isdir(p):
            sys.path.insert(0, p)
            try:
                import gguf
                return gguf
            except ImportError:
                sys.path.pop(0)
    raise ImportError(
        "пакет gguf недоступен: установите его (pip install gguf numpy) "
        "или укажите %s=<путь к каталогу gguf-py>" % GGUF_PY_PATH_ENV)


def _field_scalar(fields, key):
    """Скалярное значение KV-поля GGUF (строка или число), None если нет."""
    fl = fields.get(key)
    if fl is None:
        return None
    try:
        return fl.contents()
    except Exception:
        pass
    # запасной разбор: данные скаляра — последняя part
    part = fl.parts[-1]
    if fl.types and "STRING" in str(fl.types[0]):
        return bytes(bytearray(part)).decode("utf-8", "replace")
    try:
        return int(part[0])
    except Exception:
        return None


def read_gguf_meta(path: str) -> GgufModel:
    """Читает заголовок GGUF: arch, блоки, nextn и все тензоры.

    Данные тензоров не читаются (mmap только заголовков) — работает на файлах
    любого размера. Для сплит-GGUF («-00001-of-00003.gguf») KV-метаданные
    берутся из первого шарда, список тензоров собирается по всем шардам.
    """
    gguf = _import_gguf()
    shards = _split_shard_paths(path)
    missing = [p for p in shards if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "нет шард(-а) сплит-GGUF: %s" % ", ".join(missing))
    reader = gguf.GGUFReader(shards[0])
    fields = reader.fields

    arch = _field_scalar(fields, "general.architecture")
    if not arch or not isinstance(arch, str):
        arch = "llama"

    block_count = _field_scalar(fields, "%s.block_count" % arch)
    block_count = int(block_count) if block_count is not None else 0
    nextn = _field_scalar(fields, "%s.nextn_predict_layers" % arch)
    nextn = int(nextn) if nextn is not None else 0

    prism_hadamard = {k: v for k in PRISM_HADAMARD_KEYS
                      if (v := _field_scalar(fields, k)) is not None}

    tensors = []
    for i, shard in enumerate(shards):
        shard_reader = reader if i == 0 else gguf.GGUFReader(shard)
        for t in shard_reader.tensors:
            shape = tuple(int(d) for d in t.shape)
            n_elements = int(t.n_elements)
            tensors.append(TensorInfo(
                name=str(t.name),
                ggml_type=str(t.tensor_type).rsplit(".", 1)[-1].lower(),
                n_elements=n_elements,
                n_bytes=int(t.n_bytes),
                shape=shape,
            ))

    if block_count == 0:
        # запасной путь: максимальный номер blk.N среди всех тензоров
        blocks = [t.block for t in tensors if t.block is not None]
        block_count = (max(blocks) + 1) if blocks else 0

    return GgufModel(path=path, arch=arch, block_count=block_count,
                     nextn_layers=nextn, tensors=tensors,
                     prism_hadamard=prism_hadamard)
