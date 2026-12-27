"""Time MK and CHELPG on a Cartesian 6-31G* water lattice.

Run from the checkout with both packages installed, for example
PYTHONPATH=. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/esp-pyscf/compare.py
Use --pair oracle or --pair cuda to time fresh RHF fits and supplied samples.
Trial zero warms both implementations. Molecular fits include grid generation.
"""

import argparse
import json
import os
from time import perf_counter

import atomiverse
import atomiverse.scf
import molpy
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--pair",
    choices=["post-scf", "oracle", "cuda"],
    default="post-scf",
    help="Retained CPU vs PySCF, fresh CPU vs PySCF, or fresh CPU vs CUDA",
)
parser.add_argument(
    "--shape", type=int, nargs=3, default=(2, 2, 2), help="Water lattice dimensions"
)
parser.add_argument("--trials", type=int, default=5, help="Timed pairs after warmup")
args = parser.parse_args()
if args.pair != "cuda":
    import pyscf
    from pyscf import gto, scf

    from tools.pin_charges_oracle import chelpg_grid, esp_at, fit_esp, mk_grid

water = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
xyz = np.vstack([water + 3.217 * np.array(index) for index in np.ndindex(*args.shape)])
zs = [8, 1, 1] * (len(xyz) // 3)
atoms = molpy.Block()
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
atoms.insert("atomic_number", np.array(zs, dtype=np.uint32))
atoms.insert("mass", np.tile([15.999, 1.008, 1.008], (len(xyz) // 3)))
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

basis = "6-31G*"


def cpu_reference():
    rhf = atomiverse.scf.RHF(basis, tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-11
    if args.pair != "post-scf":
        rhf.conv_tol_dm = 1e-12
    rhf.run(frame)
    assert rhf.converged()
    return rhf


def oracle_reference():
    mol = gto.M(
        atom=list(zip(zs, xyz)), basis=basis, cart=True, unit="Angstrom", verbose=0
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    if args.pair != "post-scf":
        # Stop at the first iterate meeting all three gates, as in the CPU loop.
        # PySCF otherwise takes an extra unmixed step after convergence.
        mf.conv_check = False
        # norm_ddm is the Frobenius norm of the spin-summed AO density change.
        mf.check_convergence = lambda env: (
            abs(env["e_tot"] - env["last_hf_e"]) < 1e-12
            and env["norm_gorb"] < 1e-11
            and env["norm_ddm"] < 1e-12
        )
    mf.kernel()
    assert mf.converged
    return mf


def oracle_fit(mol, dm, grid):
    points = grid(xyz, zs)
    # Bound int1e_grids scratch to about 512 MiB even for large lattices.
    batch = max(1, (512 << 20) // (8 * mol.nao**2))
    potential = np.concatenate(
        [esp_at(mol, dm, points[i : i + batch]) for i in range(0, len(points), batch)]
    )
    return fit_esp(points, potential, xyz, 0)[0]


def timing_pair(family, workload, first, second):
    best = {}
    for trial in range(args.trials + 1):
        result = {}
        for backend, run in (
            ("cpu", first),
            ("cuda" if args.pair == "cuda" else "pyscf", second),
        ):
            start = perf_counter()
            charges, iterations = run()
            elapsed = perf_counter() - start
            result[backend] = np.asarray(charges)
            assert abs(sum(charges)) <= 1e-10
            if trial:
                best[backend] = min(elapsed, best.get(backend, elapsed))
            print(
                json.dumps(
                    {
                        "family": family,
                        "workload": workload,
                        "backend": backend,
                        "trial": trial,
                        "seconds": elapsed,
                        "iterations": iterations,
                        "atoms": len(zs),
                        "load": os.getloadavg(),
                    }
                ),
                flush=True,
            )
        np.testing.assert_allclose(*result.values(), atol=1e-3, rtol=0, equal_nan=False)
    print(
        json.dumps(
            {"family": family, "workload": workload, "atoms": len(zs), "best_s": best}
        ),
        flush=True,
    )


def benchmark(family, grid):
    model = getattr(atomiverse.scf, family)()
    points = np.asarray(model.grid(frame))
    if args.pair == "cuda":
        device = getattr(atomiverse.scf, "Cuda" + family)()
    else:
        np.testing.assert_allclose(
            points, grid(xyz, zs), atol=1e-12, rtol=0, equal_nan=False
        )
    if args.pair == "post-scf":
        timing_pair(
            family,
            "post-scf",
            lambda: (model.fit(retained, frame), retained.iterations()),
            lambda: (oracle_fit(reference.mol, density, grid), reference.cycles),
        )
        return

    def cpu_fit():
        method = cpu_reference()
        return model.fit(method, frame), method.iterations()

    def other_fit():
        if args.pair == "cuda":
            method = atomiverse.scf.CudaRHF(basis, tol=1e-12, max_iter=200)
            charges = device.fit(method, frame)
            assert method.converged()
            return charges, method.iterations()
        mf = oracle_reference()
        return oracle_fit(mf.mol, mf.make_rdm1(), grid), mf.cycles

    timing_pair(family, "molecular", cpu_fit, other_fit)
    # Prefabricate the same neutral point-charge field for both pairs.
    distances = np.linalg.norm(points[:, None] - xyz, axis=2)
    values = (1 / (1.8897261245650618 * distances)) @ np.tile(
        [-0.8, 0.4, 0.4], len(zs) // 3
    )
    samples = values * 27.211386245988
    probes = points.tolist()
    samples = samples.tolist()

    def other_supplied():
        if args.pair == "cuda":
            return device.fit_potential(samples, probes, frame, 0), 0
        return fit_esp(points, values, xyz, 0)[0], 0

    timing_pair(
        family,
        "supplied",
        lambda: (model.fit_potential(samples, probes, frame, 0), 0),
        other_supplied,
    )


print(
    json.dumps(
        {
            "atoms": len(zs),
            "basis": basis,
            "energy_tol": 1e-12,
            "gradient_tol": 1e-11,
            "density_tol": None if args.pair == "post-scf" else 1e-12,
            "max_cycles": 200,
            "threads": os.environ["OMP_NUM_THREADS"],
            "load": os.getloadavg(),
            "atomiverse": atomiverse.__version__,
            "pyscf": None if args.pair == "cuda" else pyscf.__version__,
        }
    ),
    flush=True,
)
if args.pair == "post-scf":
    retained = cpu_reference()
    reference = oracle_reference()
    density = reference.make_rdm1()
benchmark("MKCharges", None if args.pair == "cuda" else mk_grid)
benchmark("ChelpgCharges", None if args.pair == "cuda" else chelpg_grid)
