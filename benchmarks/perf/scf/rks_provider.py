"""Python workload of scf.rks-provider-forces-cpu, loaded once by atv_perf."""

import atomiverse as atv
import molpy
import numpy as np


def exchange(a, b, aa, ab, bb):
    """Scaled exchange plus the three gradient terms pinned in test_ks_provider."""
    va = -0.8 * np.cbrt(6 / np.pi * a)
    vb = -0.8 * np.cbrt(6 / np.pi * b)
    total = aa + 2 * ab + bb

    def h(x):
        return 0.002 * x / (1 + x)

    def d(x):
        return 0.002 / (1 + x) ** 2

    dt = d(total)
    f = 0.75 * (a * va + b * vb) + h(aa) + h(bb) + h(total)
    return f, va, vb, d(aa) + dt, 2 * dt, d(bb) + dt


# Parallel monomers from water_chain.h, in Å.
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1] * 18, dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008] * 18))
atoms.insert("x", np.repeat(4.0 * np.arange(18), 3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572] * 18))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692] * 18))
chain = molpy.Frame()
chain.meta["units_style"] = "electronic"
chain["atoms"] = atoms
chain.box = molpy.Box.cube(92.0)


def evaluate():
    frame = chain.copy()
    xc = atv.scf.XcFunctional(exchange, "rho_sigma")
    method = atv.scf.RKS("STO-3G", xc, tol=1e-11, max_iter=200)
    method.set_grid("Fine")
    method.set_init_guess("hcore")
    method.set_convergence(1e-11, residual=1e-8)
    forces = method.calc_forces(frame)
    if not method.converged():
        raise RuntimeError("RKS did not converge")
    hartree = 27.211386245988
    return frame.meta["energy"] / hartree, np.linalg.norm(forces) / (hartree * 1.8897261245650618)
