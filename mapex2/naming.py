"""Формирование «умного» stem'а результирующих файлов из имени исходного GGUF.

Из basename исходного GGUF (без .gguf) срезаются хвостовые фрагменты —
номер шарда и тег исходного кванта; полученный stem используется для имён
результирующих файлов (tier/std-файлов, папки по умолчанию):

    flint-v1.1-BF16-00001-of-00003  ->  flint-v1.1
    model.F16                       ->  model
    m-F16-00001-of-00003            ->  m

Защиты: пустой результат срезания означает «stem не трогаем»; цикл
останавливается, когда ни один суффикс не срезан, поэтому разбираются
оба порядка суффиксов (``X-F16-00001-of-00003`` и ``X-00001-of-00003-F16``).
"""
import re

# Номер шарда: конвенция llama.cpp/safetensors — `-NNNNN-of-NNNNN`.
_SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$")

# Тег исходного кванта: сегмент, отделённый `-`, `.` или `_` (либо вся
# строка целиком — тогда срабатывает защита от пустого результата),
# без учёта регистра.
_QUANT_TAG_RE = re.compile(r"(?:^|[-_.])(bf16|f16|f32|fp16|fp32|bf32)$",
                           re.IGNORECASE)


def clean_stem(stem: str) -> str:
    """Срезает хвостовые суффиксы шарда и исходного кванта из stem'а.

    Если после срезания строка пустая, возвращается исходный stem без
    изменений.
    """
    result = stem
    while True:
        stripped = _SHARD_SUFFIX_RE.sub("", result)
        stripped = _QUANT_TAG_RE.sub("", stripped)
        if stripped == result:
            break
        if not stripped:
            return stem
        result = stripped
    return result
