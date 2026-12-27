"""Pin frozen-reference UKS promotions with PySCF."""

import argparse
import json
from pathlib import Path

import pyscf
from pyscf import dft, gto, scf


def pin(hole, particle, basis="sto-3g"):
    xyz = [[0.0, 0.0, 0.0], [0.754, 0.0, 0.582], [-0.779, 0.0, 0.612]]
    mol = gto.M(
        atom=list(zip("OHH", xyz)), unit="Angstrom", basis=basis, cart=True, verbose=0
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

    ground = solver()
    eg = ground.kernel()
    occ = ground.mo_occ.copy()
    occ[0, hole], occ[0, particle] = 0, 1
    c = ground.mo_coeff
    excited = scf.addons.mom_occ_(solver(), c, occ)
    ee = excited.kernel(dm0=ground.make_rdm1(c, occ))
    v = ground.get_ovlp() @ c[0][:, [hole, particle]]
    h, p = (v.T @ excited.make_rdm1()[0] @ v).diagonal()
    if not (ground.converged and excited.converged and ee > eg and p > h):
        raise ValueError((ground.converged, excited.converged, eg, ee, h, p))
    return dict(
        version=pyscf.__version__,
        xyz=xyz,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("w") as out:
        for i in (4, 3):
            row = json.dumps(pin(i, 5), allow_nan=False)
            print(row, flush=True)
            print(row, file=out)
