"""Time paired Löwdin observations on converged Cartesian determinants.

Run OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.scf.lowdin
with Atomiverse and PySCF installed. SCF and the first pair are timed separately.
"""

import json
import os
from time import perf_counter
from timeit import timeit

import molpy
import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.lo import orth

from atomiverse.scf import RHF, UHF
from benchmarks.scf.hf import systems


def compare(spin):
    # Continue the canonical chain to the 32-water HF performance size.
    # Remove one terminal hydrogen for the doublet.
    chain = systems("water_chain16")[0]
    z = (chain.atomic_numbers * 2)[: 2 * len(chain.atomic_numbers) - spin]
    xyz = np.asarray(chain.positions_angstrom)
    xyz = np.vstack((xyz, xyz + [64, 0, 0]))[: len(z)]
    basis = "STO-3G"
    mol = gto.M(atom=list(zip(z, xyz)), basis=basis, cart=True, spin=spin, verbose=0)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, axis].copy())
    atoms.insert("atomic_number", np.asarray(z, dtype=np.uint32))
    atoms.insert("mass", mol.atom_mass_list(isotope_avg=True))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(float(np.ptp(xyz, axis=0).max()) + 24)

    kwargs = dict(tol=1e-10, max_iter=200)
    cpu = UHF(basis, *mol.nelec, **kwargs) if spin else RHF(basis, **kwargs)
    ref = scf.UHF(mol) if spin else scf.RHF(mol)
    ref.conv_tol = kwargs["tol"]
    ref.max_cycle = kwargs["max_iter"]
    cpu.conv_tol_grad = ref.conv_tol_grad = 1e-8
    cpu.init_guess = ref.init_guess = "minao"
    start = perf_counter()
    cpu.run(frame)
    middle = perf_counter()
    ref.kernel()
    end = perf_counter()
    if not cpu.converged() or not ref.converged:
        raise RuntimeError("SCF did not converge")

    def observe():
        return cpu.lowdin_charge(frame), cpu.lowdin_spin(frame)

    def oracle():
        # Same unit-normalized AO convention as tools/pin_charges_oracle.py.
        s = ref.get_ovlp()
        d = np.diag(1 / np.sqrt(s.diagonal()))
        c = orth.orth_ao(mol, method="lowdin", pre_orth_ao=d, s=s, adjust_phase=False)
        t = c.T @ s
        dm = t @ ref.make_rdm1() @ t.T
        identity = np.eye(mol.nao)
        if spin:
            _, q = scf.uhf.mulliken_pop(mol, dm, identity, verbose=0)
            return q, scf.uhf.mulliken_spin_pop(mol, dm, identity, verbose=0)[1]
        _, q = scf.hf.mulliken_pop(mol, dm, identity, verbose=0)
        return q, np.zeros_like(q)

    before = perf_counter()
    actual = np.asarray(observe())
    first = perf_counter() - before
    expected = np.asarray(oracle())
    error = np.max(np.abs(actual - expected), axis=1)
    print(
        json.dumps(
            dict(
                method=type(ref).__name__,
                atoms=len(z),
                nao=mol.nao,
                basis=basis,
                cart=True,
                pyscf=pyscf.__version__,
                threads=pyscf.lib.num_threads(),
                guess=ref.init_guess,
                energy_tol=ref.conv_tol,
                gradient_tol=ref.conv_tol_grad,
                density_tol=None,
                max_iter=ref.max_cycle,
                iterations=[cpu.iterations(), ref.cycles],
                scf_s=[middle - start, end - middle],
                first_cpu_s=first,
                errors=error.tolist(),
                load=os.getloadavg(),
            )
        ),
        flush=True,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=1), [0, spin], atol=1e-10, rtol=0)
    for _ in range(5):
        cpu_s = timeit(observe, number=10) / 10
        oracle_s = timeit(oracle, number=10) / 10
        print(
            json.dumps(dict(cpu_s=cpu_s, oracle_s=oracle_s, load=os.getloadavg())),
            flush=True,
        )


if __name__ == "__main__":
    compare(0)
    compare(1)
