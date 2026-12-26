import importlib

import pytest

replay = importlib.import_module("benchmarks.compare.respa-fixes.replay")


@pytest.mark.parametrize("corrupt", [None, 3, 7, 12])
def test_check_continuation_compares_each_chunk(corrupt):
    zeros = [0.0] * 12288
    prefixes = [
        {"step": step, "x": zeros, "v": zeros, "f": zeros} for step in (3, 7, 12)
    ]
    chunks = [sample.copy() for sample in prefixes]
    for chunk in chunks:
        if chunk["step"] == corrupt:
            chunk["f"] = [1.0] + zeros[1:]
    records = iter(prefixes + chunks)
    if corrupt is None:
        replay.check_continuation(records, prefixes[-1], (0, 0))
        assert next(records, None) is None
    else:
        with pytest.raises(ValueError, match="'f'"):
            replay.check_continuation(records, prefixes[-1], (0, 0))
