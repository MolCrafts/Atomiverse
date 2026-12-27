"""Closed-shell molecular HF: independent energy and force workloads."""
from benchmarks.framework.specification import Method
from benchmarks.scf.hf import row

_chain = row("RHF", "sto3g.water_chain16.energy", "energy", "STO-3G", ["water_chain16"], energy_atol=1e-6)
_chain.model["conv_tol"] = 1e-10
_damping = []
for _task, _name, _factor in (
    ("energy", "zero", 0.0),
    ("energy", "nonzero", 0.4),
    ("forces", "forces.zero", 0.0),
    ("forces", "forces.nonzero", 0.1),
):
    _case = row("RHF", f"sto3g.damping.{_name}", _task, "STO-3G", ["water", "water_chain16"])
    _case.capability = "hf.damping"
    _case.cuda_only = False
    _case.participants = [p for p in _case.participants if p.backend == "cpu"]
    # PySCF needs a previous Fock and cycle < diis_start_cycle - 1.
    _case.model.update(damping=_factor, diis_start_cycle=5)
    _damping.append(_case)

SPEC = Method(id="rhf", rows=[
    row("RHF", "sto3g.energy", "energy", "STO-3G", ["h2", "water"]),
    row("RHF", "sto3g.forces", "forces", "STO-3G", ["h2_stretched", "water"]),
    row("RHF", "631gs.energy", "energy", "6-31G*", ["water"]),
    row("RHF", "631gs.forces", "forces", "6-31G*", ["water"]),
    row("RHF", "def2svp.energy", "energy", "def2-SVP", ["water"]),
    row("RHF", "def2svp.forces", "forces", "def2-SVP", ["water"]),
    row("RHF", "def2tzvppd.energy", "energy", "def2-TZVPPD", ["znh_plus", "znh2"]),
    row("RHF", "def2tzvppd.forces", "forces", "def2-TZVPPD", ["znh_plus", "znh2"]),
    row("RHF", "def2tzvppd.cartesian.energy", "energy", "def2-TZVPPD-Cartesian", ["znh2"]),
    row("RHF", "def2tzvppd.cartesian.forces", "forces", "def2-TZVPPD-Cartesian", ["znh2"]),
    _chain,
    *_damping,
])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
