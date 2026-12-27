"""Pin frozen-reference UKS promotions with PySCF."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pyscf
from pyscf import dft, gto, scf


def pin(hole, particle, basis="sto-3g", acetone=False):
    xyz = [[0.0, 0.0, 0.0], [0.754, 0.0, 0.582], [-0.779, 0.0, 0.612]]
    numbers = [8, 1, 1]
    if acetone:
        numbers = [8, 6, 6, 6, 1, 1, 1, 1, 1, 1]
        xyz = [
            [0, 0, 1.22],
            [0, 0, 0],
            [1.29, 0, -0.77],
            [-1.31, 0, -0.75],
            [2.16, 0, -0.11],
            [1.34, 0.89, -1.40],
            [1.34, -0.89, -1.40],
            [-2.18, 0, -0.08],
            [-1.37, 0.89, -1.38],
            [-1.37, -0.89, -1.38],
        ]
    record, _ = promotion(numbers, xyz, basis, hole, particle)
    return record


def promotion(numbers, xyz, basis, hole, particle):
    """Return the reference record and seconds spent on both UKS solves."""
    mol = gto.M(
        atom=list(zip(numbers, xyz)), unit="Angstrom", basis=basis, cart=True, verbose=0
    )

    def solver():
        mf = dft.UKS(mol)
        mf.xc = "LDA_X,LDA_C_VWN"
        mf.grids.level = 3
        mf.grids.radi_method = dft.radi.treutler
        mf.grids.prune = dft.gen_grid.nwchem_prune
        mf.grids.radii_adjust = dft.radi.treutler_atomic_radii_adjust
        mf.grids.becke_scheme = dft.gen_grid.original_becke
        mf.small_rho_cutoff = 0
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-8
        mf.max_cycle = 200
        return mf

    start = perf_counter()
    ground = solver()
    eg = ground.kernel()
    occ = ground.mo_occ.copy()
    occ[0, hole], occ[0, particle] = 0, 1
    c = ground.mo_coeff
    excited = scf.addons.mom_occ_(solver(), c, occ)
    ee = excited.kernel(dm0=ground.make_rdm1(c, occ))
    seconds = perf_counter() - start
    v = ground.get_ovlp() @ c[0][:, [hole, particle]]
    h, p = (v.T @ excited.make_rdm1()[0] @ v).diagonal()
    if not (ground.converged and excited.converged and ee > eg and p > h):
        raise ValueError((ground.converged, excited.converged, eg, ee, h, p))
    record = dict(
        version=pyscf.__version__,
        xyz=xyz,
        numbers=numbers,
        nao=mol.nao,
        retained=int((abs(ground.grids.weights) > 1e-30).sum()),
        basis=basis,
        hole=hole,
        particle=particle,
        ground=eg,
        excited=ee,
        gap=ee - eg,
        iterations=[ground.cycles, excited.cycles],
        masks=excited.mo_occ.tolist(),
        counts=mol.nelec,
        spin=mol.spin,
        s2=excited.spin_square()[0],
        projections=[h, p],
        grid=len(ground.grids.weights),
        weights=ground.grids.weights.sum(),
    )
    return record, seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("w") as out:
        for args_case in [(4, 5), (3, 5), (15, 16, "6-31g*", True)]:
            row = json.dumps(pin(*args_case), allow_nan=False)
            print(row, flush=True)
            print(row, file=out)
