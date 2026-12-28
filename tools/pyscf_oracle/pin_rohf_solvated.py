"""Print the spherical triplet oxygen plus four waters ROHF reference."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf import gto, scf

deck = json.loads((Path(__file__).resolve().parents[2] / "benchmarks/systems/hf.json").read_text())[
    "o2_water4"
]
mol = gto.M(
    atom=list(zip(deck["atomic_numbers"], deck["positions_angstrom"], strict=True)),
    unit="Angstrom",
    basis="def2-svp",
    cart=False,
    symmetry=False,
    spin=deck["spin"],
    charge=deck["charge"],
    verbose=0,
)
mf = scf.ROHF(mol)
mf.init_guess = "minao"
mf.diis_space = 12
mf.diis_start_cycle = 1
mf.max_cycle = 200
mf.conv_tol = 1e-12
mf.conv_tol_grad = 1e-8


def trace(env):
    print(json.dumps(dict(version=pyscf.__version__, cycle=env["cycle"] + 1,
                          energy=env["e_tot"], gradient_norm=env["norm_gorb"],
                          density_change=env["norm_ddm"],
                          open=(env["mo_occ"] == 1).nonzero()[0].tolist())), flush=True)


mf.callback = trace
start = perf_counter()
energy = mf.kernel()
elapsed = perf_counter() - start
if not mf.converged:
    raise RuntimeError("ROHF did not converge")
if (mf.mo_occ == 2).sum() != 27 or (mf.mo_occ == 1).sum() != 2:
    raise RuntimeError("Unexpected triplet occupation")
gradient = mf.nuc_grad_method().kernel()
print(json.dumps(dict(version=pyscf.__version__, energy=energy, occupations=mf.mo_occ.tolist(),
                      gradient=gradient.tolist(), scf_s=elapsed, total_s=perf_counter() - start)))

# Optional occupied-column dump from regressions/scf/rohf/solvated.cpp.
if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        columns = np.loadtxt(sys.argv[1])
        overlap = mf.get_ovlp()
        np.testing.assert_allclose(columns.T @ overlap @ columns, np.eye(29), atol=1e-10, rtol=0)
        for occupation, block in [(2, columns[:, :27]), (1, columns[:, 27:])]:
            reference = mf.mo_coeff[:, mf.mo_occ == occupation]
            singular = np.linalg.svd(reference.T @ overlap @ block, compute_uv=False)
            print(json.dumps(dict(version=pyscf.__version__, occupation=occupation,
                                  singular_values=singular.tolist())))
            np.testing.assert_allclose(singular, np.ones(block.shape[1]), atol=1e-8, rtol=0)
