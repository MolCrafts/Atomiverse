"""Project PySCF A and B independently and solve the doubled response problem."""

import json
import sys
from time import perf_counter

import numpy as np
import pyscf
from pyscf import dft, tdscf
from scipy.linalg import eig

from tools.pyscf_oracle.pin_scf import _mol

EV = 27.211386245988


def reference(geom, xc, channel, mode, args, timing=False):
    mol = _mol("water3" if geom == "water6" else geom, "sto-3g", 0, 0, True)
    if geom == "water6":
        atoms = [
            (mol.atom_symbol(i), r + [0, y, 0])
            for y in (0, 4)
            for i, r in enumerate(mol.atom_coords(unit="Angstrom"))
        ]
        mol.set_geom_(atoms, unit="Angstrom")
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = 3
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    start = perf_counter()
    mf.kernel()
    assert mf.converged
    scf_s = perf_counter() - start
    td = tdscf.TDDFT(mf)
    td.singlet = channel == "singlet"
    occ = mf.mo_energy[mf.mo_occ == 2]
    virt = mf.mo_energy[mf.mo_occ == 0]
    gaps = (virt[None, :] - occ[:, None]) * EV
    if mode == "cvs":
        mask = np.zeros_like(gaps, dtype=bool)
        mask[np.argsort(occ, kind="stable")[: args[0]]] = True
    else:
        mask = (gaps >= args[0]) & (gaps <= args[1])
    idx = np.flatnonzero(mask)
    n = len(idx)
    assert n
    a, b = (m.reshape(gaps.size, gaps.size)[np.ix_(idx, idx)] for m in td.get_ab())
    response = np.block([[a, b], [-b, -a]])
    w, z = eig(response)
    assert np.max(abs(w.imag)) < 1e-10
    positive = np.argsort(w.real)[n:]
    td.e = w.real[positive]
    assert td.e.min() > 0
    z = z.real[:, positive]
    assert np.max(abs(response @ z - z * td.e)) < 1e-9
    norm = (z[:n] ** 2 - z[n:] ** 2).sum(axis=0)
    assert norm.min() > 0
    xy = np.zeros((n, 2, gaps.size))
    xy[:, :, idx] = (z / np.sqrt(2 * norm)).T.reshape(n, 2, n)
    td.xy = list(xy.reshape(n, 2, *gaps.shape))
    mu = td.transition_dipole()
    strength = td.oscillator_strength()
    elapsed = perf_counter() - start
    pin = dict(
        geom=geom,
        xc=xc,
        channel=channel,
        mode=mode,
        args=args,
        pyscf=pyscf.__version__,
        basis="sto-3g",
        cart=mol.cart,
        conv_tol=mf.conv_tol,
        conv_tol_grad=mf.conv_tol_grad,
        scf_cycles=mf.cycles,
        grid_level=mf.grids.level,
        grid_points=len(mf.grids.weights),
        xyz_angstrom=mol.atom_coords(unit="Angstrom").tolist(),
        atomic_numbers=mol.atom_charges().tolist(),
        e_tot_ha=mf.e_tot,
        gaps_ev=gaps.tolist(),
        pairs=np.argwhere(mask).tolist(),
        excitation_ev=(td.e * EV).tolist(),
        transition_dipole_au=mu.tolist(),
        oscillator_strength=strength.tolist(),
    )
    if timing:
        pin.update(t_s=elapsed, scf_s=scf_s)
    print(json.dumps(pin, allow_nan=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        geom, mode = sys.argv[1:]
        reference(
            geom,
            "pbe",
            "singlet",
            mode,
            [int(geom[-1])] if mode == "cvs" else [0, 25],
            True,
        )
    else:
        for xc in ("pbe", "b3lyp"):
            for channel in ("singlet", "triplet"):
                for geom, cores in (("water", 1), ("h2co", 2)):
                    reference(geom, xc, channel, "cvs", [cores])
                    reference(geom, xc, channel, "rew", [200, 800])
                reference("h2co", xc, channel, "rew", [0, 15])
            reference("water", xc, "singlet", "cvs", [5])
            reference("water", xc, "singlet", "rew", [0, 1000])
