"""Independent RHF CDIIS history and activation controls."""

from itertools import product

from benchmarks.framework.specification import Method
from benchmarks.scf.hf import row

_rows = []
for _space, _start in product((2, 8), (1, 4)):
    _row = row("RHF", f"def2svp.diis.s{_space}.c{_start}", "energy", "def2-SVP", ["water"])
    _row.capability = "hf.diis"
    _row.cuda_only = False
    _row.model.update(diis_space=_space, diis_start_cycle=_start)
    _row.participants = [p for p in _row.participants if p.backend == "cpu"]
    _rows.append(_row)

SPEC = Method(id="rhf_diis", rows=_rows)
