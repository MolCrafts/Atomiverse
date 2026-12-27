"""RHF virtual level shifts on fresh Cartesian core guesses."""

from benchmarks.framework.specification import Method
from benchmarks.scf import hf

_rows = []
for _basis, _tag in (("STO-3G", "sto3g"), ("6-31G", "631g")):
    for _shift, _suffix in ((0.0, "zero"), (0.5, "half"), (2.0, "two")):
        _row = hf.row("RHF", f"{_tag}.level_shift.{_suffix}", "energy", _basis, ["water"])
        if _basis == "STO-3G":
            _row.systems.extend([*hf.systems("water_chain16"), hf.thirty_two_water_chain()])
        _row.capability = "hf.level_shift"
        _row.cuda_only = False
        _row.model["level_shift"] = _shift
        _row.participants = [p for p in _row.participants if p.backend == "cpu"]
        _rows.append(_row)

SPEC = Method(id="rhf_level_shift", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
