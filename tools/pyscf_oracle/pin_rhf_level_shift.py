"""Print the initial RHF update and converged energy from PySCF 2.15.1."""

import json

import numpy as np
import pyscf
from pin_gaussian_cdiis import HASHES, check_source
from pyscf import gto, scf

WATER = [
    ("O", (0, 0, 0.1173)),
    ("H", (0, 0.7572, -0.4692)),
    ("H", (0, -0.7572, -0.4692)),
]
HEH = [("He", (0, 0, 0)), ("H", (0, 0, 0.8))]


def pin(atoms, basis, charge, shift):
    molecule = dict(
        atom=atoms, basis=basis, charge=charge, spin=0, unit="Angstrom", cart=True
    )
    controls = dict(
        init_guess="1e",
        damp=0.0,
        diis_space=8,
        diis_start_cycle=1,
        max_cycle=200,
        conv_tol=1e-12,
        conv_tol_grad=1e-8,
        level_shift=shift,
    )
    mf = scf.RHF(gto.M(**molecule, verbose=0)).set(**controls)
    mf.chkfile = None
    s, h = mf.get_ovlp(), mf.get_hcore()
    p = mf.get_init_guess(key=mf.init_guess)
    v = mf.get_veff(dm=p)
    f = mf.get_fock(h, s, v, p)
    shifted = mf.get_fock(h, s, v, p, cycle=0, diis=None)
    np.testing.assert_allclose(
        shifted, scf.hf.level_shift(s, p / 2, f, shift), rtol=0, atol=1e-12
    )
    record = dict(
        program="PySCF",
        version=pyscf.__version__,
        sha256=HASHES,
        molecule=molecule,
        controls=controls,
        S=s.tolist(),
        Hcore=h.tolist(),
        P0=p.tolist(),
        VHF=v.tolist(),
        F=f.tolist(),
        shifted=shifted.tolist(),
        error=scf.diis.get_err_vec(s, p, f).tolist(),
    )

    def capture(env):
        if env["cycle"] == 0:
            record.update(P1=env["dm"].tolist(), first_energy_ha=env["e_tot"])

    mf.callback = capture
    mf.kernel(dm0=p)
    if not mf.converged:
        raise RuntimeError((basis, shift))
    record.update(energy_ha=mf.e_tot, cycles=mf.cycles, converged=bool(mf.converged))
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    check_source(1)
    for geometry, basis, charge in [
        (HEH, "STO-3G", 1),
        (WATER, "STO-3G", 0),
        (WATER, "6-31G", 0),
    ]:
        for shift in (0.0, 0.5, 2.0):
            pin(geometry, basis, charge, shift)
