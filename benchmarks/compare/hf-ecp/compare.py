"""Alternate five fresh RHF solves on planar C6H(6-n)I(n), n=1..6.

Run with Atomiverse, molpy and PySCF on the Python path, for example
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python compare.py 2
The first two substitutions are para. Each subsequent iodine replaces
another hydrogen. Bond lengths in angstrom are fixed across the series.
"""

import argparse
import json
import os
from time import perf_counter

import molpy
import numpy as np
import pyscf
from pyscf import gto, scf

import atomiverse
import atomiverse.scf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("iodines", type=int, choices=range(1, 7))
n = parser.parse_args().iodines
theta = np.arange(6) * (np.pi / 3)
directions = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(6)])
z = np.array([6] * 6 + [1] * 6, dtype=np.uint32)
z[6 + np.array([0, 3, 1, 4, 2, 5][:n])] = 53
xyz = np.vstack([1.4 * directions, np.where(z[6:, None] == 53, 3.5, 2.48) * directions])
atoms = molpy.Block()
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
atoms.insert("atomic_number", z)
atoms.insert("mass", np.select([z == 6, z == 53], [12.011, 126.90], default=1.008))
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
mol = gto.M(
    atom=[(int(a), r) for a, r in zip(z, xyz)],
    unit="Angstrom",
    basis="def2-svp",
    ecp={"I": "def2-svp"},
    cart=False,
    verbose=0,
)
threads = int(os.environ["OMP_NUM_THREADS"])
pyscf.lib.num_threads(threads)
settings = dict(conv_tol_grad=1e-6, diis_space=8, diis_start_cycle=1)
tol, limit, memory = 1e-10, 200, 24000
print(
    json.dumps(
        dict(
            atoms=len(z),
            iodines=n,
            ao=mol.nao,
            electrons=mol.nelectron,
            threads=threads,
            blas=os.environ["OPENBLAS_NUM_THREADS"],
            energy_tol=tol,
            density_tol=None,
            guess="hcore",
            memory_mb=memory,
            max_iter=limit,
            load=os.getloadavg(),
            **settings,
        )
    ),
    flush=True,
)
cpu, oracle = [], []
for repeat in range(5):
    method = atomiverse.scf.RHF("def2-SVP", tol=tol, max_iter=limit)
    method.ecp = "def2-ECP"
    method.init_guess = "hcore"
    method.set_threads(threads)
    method.max_memory_mb = memory
    mf = scf.RHF(mol)
    mf.init_guess = "1e"
    mf.conv_tol = tol
    mf.max_cycle = limit
    mf.max_memory = memory
    mf.chkfile = None
    for key, value in settings.items():
        setattr(method, key, value)
        setattr(mf, key, value)

    start = perf_counter()
    method.run(frame)
    cpu.append(perf_counter() - start)
    print(
        json.dumps(
            dict(
                engine="Atomiverse",
                version=atomiverse.__version__,
                t_s=cpu[-1],
                cycles=method.iterations(),
                total_Ha=method.energy(),
                converged=method.converged(),
            )
        ),
        flush=True,
    )
    start = perf_counter()
    mf.kernel()
    oracle.append(perf_counter() - start)
    print(
        json.dumps(
            dict(
                engine="PySCF",
                version=pyscf.__version__,
                t_oracle_s=oracle[-1],
                cycles=int(mf.cycles),
                total_Ha=float(mf.e_tot),
                converged=bool(mf.converged),
            )
        ),
        flush=True,
    )
    assert method.converged() and mf.converged
    assert method.electron_count == mol.nelectron
    assert abs(method.energy() - mf.e_tot) <= 1e-8
    del mf, method
print(json.dumps(dict(t_s=min(cpu), t_oracle_s=min(oracle), load=os.getloadavg())))
