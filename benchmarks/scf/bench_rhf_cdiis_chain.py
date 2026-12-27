"""RHF energy with eight CDIIS slots on displaced and intact water chains."""
from benchmarks.framework.specification import Method
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, eight_water_chain, row

_chain = row("RHF", "sto3g.cdiis.chain", "energy", "STO-3G", ["water_chain16"], guess="minao")
_chain.capability = "hf.diis"
_chain.cuda_only = False
_chain.participants = [p for p in _chain.participants if p.backend == "cpu"]
_chain.model.update(conv_tol_grad=1e-10, level_shift=0.0, pyscf_diis_driver="evd")

_twelve = _chain.systems[0].model_copy(deep=True)
_twelve.id = "water_chain12"
_twelve.label = "Twelve-water chain"
_twelve.atomic_numbers = _twelve.atomic_numbers[:36]
_twelve.positions_angstrom = _twelve.positions_angstrom[:36]
_twelve.tiers = ["acceptance", "performance"]
_strict = _chain.model_copy(deep=True)
_strict.id += ".strict"
_strict.model["conv_tol_grad"] = 1e-12
_strict.systems = [_twelve]

_eight = eight_water_chain()
_chain.systems[0].tiers = ["performance"]
_chain.systems.extend([_eight, _twelve])
for coordinate in range(3 * len(_eight.atomic_numbers)):
    atom, axis = divmod(coordinate, 3)
    for sign, direction in ((1, "plus"), (-1, "minus")):
        displaced = _eight.model_copy(deep=True)
        displaced.id += f"_{coordinate}_{direction}"
        displaced.label += f", coordinate {coordinate} {direction} 0.0001 Bohr"
        displaced.tiers = ["acceptance"]
        displaced.positions_angstrom[atom][axis] += sign * 1e-4 * BOHR_IN_ANGSTROM
        _chain.systems.append(displaced)

SPEC = Method(id="rhf_cdiis_chain", rows=[_chain, _strict])


if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
