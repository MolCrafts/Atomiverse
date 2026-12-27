"""Contracted spin-free X2C-1e RHF energies and analytic molecular forces."""
from benchmarks.framework.specification import Method
from benchmarks.scf.hf import row

_rows = []
for slug, basis, systems, tasks in [
    ("sto3g", "STO-3G", ["h2", "water_chain16"], ["energy", "forces"]),
    ("631g", "6-31G", ["water", "hcl"], ["energy", "forces"]),
    ("def2tzvp", "def2-TZVP", ["ar"], ["energy"]),
]:
    for task in tasks:
        suffix = f"{slug}.{task}"
        case = row("RHF", suffix, task, basis, systems)
        case.id = f"x2c.{suffix}"
        case.label = f"Spin-free X2C-1e {case.label}"
        case.capability = "hf.x2c"
        case.model["x2c"] = True
        case.participants = [p for p in case.participants if p.backend == "cpu"]
        case.cuda_only = False
        _rows.append(case)

SPEC = Method(id="x2c", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
