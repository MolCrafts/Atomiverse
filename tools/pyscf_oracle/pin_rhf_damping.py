"""Print PySCF RHF damping histories for the canonical benchmark inputs."""

import json
import math

import pyscf
from pyscf import gto, scf

from benchmarks.scf.bench_rhf import SPEC


def pin(row, system):
    model = row.model
    atoms = list(zip(system.atomic_numbers, system.positions_angstrom))
    mol = gto.M(atom=atoms, unit="Angstrom", charge=system.charge, spin=system.spin,
                basis=model["basis"], cart=model["cartesian"], verbose=0)
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.init_guess = "1e" if model["init_guess"] == "hcore" else model["init_guess"]
    mf.damp = model["damping"]
    mf.level_shift = 0.0
    for key in ("conv_tol", "conv_tol_grad", "max_cycle", "diis_space", "diis_start_cycle"):
        setattr(mf, key, model[key])
    history = []

    def record(env):
        history.append({key: env[key] for key in ("cycle", "e_tot", "norm_gorb", "norm_ddm")})

    mf.callback = record
    energy = mf.kernel()
    if not mf.converged or not math.isfinite(energy):
        raise RuntimeError(f"{row.id} {system.id} failed to converge")
    extra = {}
    if row.task == "forces":
        extra["gradient_Ha_Bohr"] = mf.nuc_grad_method().kernel().tolist()
    print(json.dumps(dict(pyscf=pyscf.__version__, row=row.id, system=system.id,
                          atoms_angstrom=atoms, charge=mol.charge, spin=mol.spin,
                          model=model, init_guess=mf.init_guess, level_shift=mf.level_shift,
                          converged=mf.converged, cycles=mf.cycles, history=history,
                          energy_hartree=energy, **extra), allow_nan=False), flush=True)


if __name__ == "__main__":
    for row in SPEC.rows:
        if row.capability == "hf.damping":
            for system in row.systems:
                pin(row, system)
