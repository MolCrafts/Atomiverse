"""Print selected CI and two exhaustive controls from PySCF, in hartree."""

import json
import sys

import numpy as np
import pyscf
from pyscf import ao2mo, fci, gto, scf


class Trace(fci.selected_ci.SelectedCI):
    def enlarge_space(self, *args):
        result = super().enlarge_space(*args)
        vector = result[0] if isinstance(result, list) else result
        self.trace.append(vector.shape)
        return result


def pin(name, xyz, settings, cutoffs):
    def emit(**data):
        print(
            json.dumps(
                dict(pyscf=pyscf.__version__, case=name, **data), allow_nan=False
            ),
            flush=True,
        )

    mol = gto.M(atom=[("H", r) for r in xyz], verbose=0, **settings)
    mf = scf.RHF(mol)
    mf.conv_tol = tol = 1e-12
    hf = mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF failed")
    c = mf.mo_coeff
    n = c.shape[1]
    h = c.T @ mf.get_hcore() @ c
    g = ao2mo.restore(1, ao2mo.kernel(mol, c), n)
    args = h, g, n, mol.nelec
    kw = {"ecore": mol.energy_nuc(), "tol": tol, "nroots": 1}
    direct = fci.direct_spin1.FCI(mol)
    ef = direct.kernel(*args, **kw)[0]
    strings = tuple(fci.cistring.make_strings(range(n), k) for k in mol.nelec)
    fixed = fci.selected_ci.SelectedCI(mol)
    ex = fci.selected_ci.kernel_fixed_space(fixed, *args, strings, **kw)[0]
    if not (direct.converged and fixed.converged and abs(ex - ef) <= 1e-10):
        raise RuntimeError("FCI controls failed")
    emit(
        **kw,
        sector=mol.nelec,
        rhf=hf,
        rhf_tol=tol,
        mo=c.tolist(),
        eps=mf.mo_energy.tolist(),
        h=h.tolist(),
        g=g.tolist(),
        fci=ef,
        fixed=ex,
    )
    for select, prune in cutoffs:
        solver = Trace(mol)
        solver.trace = []
        solver.start_tol = 3e-4
        solver.tol_decay_rate = 0.3
        solver.select_cutoff = select
        solver.ci_coeff_cutoff = prune
        energy, ci = solver.kernel(*args, **kw)
        if not solver.converged:
            raise RuntimeError("Selected CI failed")
        absorbed = fci.direct_spin1.absorb_h1e(*args, 0.5)
        hc = solver.contract_2e(absorbed, ci, n, mol.nelec)
        residual = np.linalg.norm(hc - (energy - kw["ecore"]) * ci)
        if residual > np.sqrt(tol) or energy < ef - 1e-8:
            raise RuntimeError("Selected CI residual or variational bound failed")
        emit(
            residual=residual,
            select=select,
            prune=prune,
            total=energy,
            trace=solver.trace,
            strings=[s.tolist() for s in ci._strs],
            coefficients=ci.tolist(),
            exhaustive=all(np.array_equal(a, b) for a, b in zip(strings, ci._strs)),
            **{
                k: getattr(solver, k)
                for k in (
                    "start_tol",
                    "tol_decay_rate",
                    "level_shift",
                    "lindep",
                    "max_space",
                    "max_cycle",
                )
            },
        )


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        deck = json.load(stream)
    cases = deck.pop("hydrogen")
    thresholds = deck.pop("cutoffs")
    for label, coords in cases.items():
        pin(label, coords, deck, thresholds)
