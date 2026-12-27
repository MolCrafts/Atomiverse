"""Time fresh paired Löwdin calculations and repeated observations.

Run python -m benchmarks.scf.lowdin with PySCF installed for 32 and 30 waters. On the device
host use python -m benchmarks.scf.lowdin cuda to alternate CPU and CUDA.
Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS equally on both hosts.
"""

import json
import os
import sys
from time import perf_counter
from timeit import timeit

import molpy
import numpy as np
from atomiverse import scf

from benchmarks.scf.hf import thirty_two_water_chain


def compare(spin, participants=("cpu", "pyscf"), repeats=5, *, waters=32):
    chain = thirty_two_water_chain()
    # Remove one terminal hydrogen for the doublet.
    z = chain.atomic_numbers[: 3 * waters - spin]
    xyz = np.asarray(chain.positions_angstrom[: len(z)])
    basis = "STO-3G"
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, axis].copy())
    atoms.insert("atomic_number", np.asarray(z, dtype=np.uint32))
    atoms.insert("mass", np.where(np.asarray(z) == 8, 15.999, 1.008))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(float(np.ptp(xyz, axis=0).max()) + 24)

    if "pyscf" in participants:
        import pyscf

        from tools.pin_charges_oracle import lowdin_populations

        mol = pyscf.gto.M(atom=list(zip(z, xyz)), basis=basis, cart=True, spin=spin, verbose=0)

    beta = (sum(z) - spin) // 2
    tol, grad, cap = 1e-10, 1e-8, 200
    for trial in range(repeats):
        reference = None
        for backend in participants:
            if backend == "pyscf":
                solver = pyscf.scf.UHF(mol) if spin else pyscf.scf.RHF(mol)
                solver.conv_tol, solver.conv_tol_grad, solver.max_cycle = tol, grad, cap
                solver.init_guess = "minao"
                solve = solver.kernel

                def observe(solver=solver):
                    return lowdin_populations(solver)[:2]

            else:
                prefix = {"cpu": "", "cuda": "Cuda"}[backend]
                cls = getattr(scf, prefix + ("UHF" if spin else "RHF"))
                args = (basis, beta + spin, beta) if spin else (basis,)
                solver = cls(*args, tol=tol, max_iter=cap)
                if backend == "cpu":
                    solver.conv_tol_grad = grad
                    solver.init_guess = "minao"

                def solve(solver=solver):
                    solver.run(frame)

                def observe(solver=solver):
                    return solver.lowdin_charge(frame), solver.lowdin_spin(frame)

            load = os.getloadavg()
            start = perf_counter()
            solve()
            middle = perf_counter()
            pair = observe()
            end = perf_counter()
            if not (solver.converged if backend == "pyscf" else solver.converged()):
                raise RuntimeError("SCF did not converge")
            values = np.asarray(pair)
            if reference is None:
                reference = values
            print(
                json.dumps(
                    dict(
                        backend=backend,
                        trial=trial,
                        method="UHF" if spin else "RHF",
                        atoms=len(z),
                        nao=sum(5 if a == 8 else 1 for a in z),
                        basis=basis,
                        cart=True,
                        pyscf=pyscf.__version__ if backend == "pyscf" else None,
                        threads=int(os.environ["OMP_NUM_THREADS"]),
                        guess="minao",
                        energy_tol=tol,
                        gradient_tol=None if backend == "cuda" else grad,
                        density_tol=tol if backend == "cuda" else None,
                        max_iter=cap,
                        iterations=solver.cycles if backend == "pyscf" else solver.iterations(),
                        scf_s=middle - start,
                        first_s=end - middle,
                        total_s=end - start,
                        repeat_s=timeit(observe, number=10) / 10,
                        errors=np.max(np.abs(values - reference), axis=1).tolist(),
                        load=[load, os.getloadavg()],
                    )
                ),
                flush=True,
            )
            np.testing.assert_allclose(values.sum(axis=1), [0, spin], atol=1e-10, rtol=0)
            if backend == "cuda":
                np.testing.assert_allclose(values, reference, atol=0, rtol=1e-9)
            elif backend == "pyscf":
                np.testing.assert_allclose(values, reference, atol=1e-6, rtol=0)


if __name__ == "__main__":
    partner = sys.argv[1] if len(sys.argv) > 1 else "pyscf"
    # CUDA's signed dense ERI index fits at most 30 complete STO-3G waters.
    for waters in ((30,) if partner == "cuda" else (32, 30)):
        for spin in (0, 1):
            compare(spin, ("cpu", partner), waters=waters)
