"""Alternate complete UHF + UMP2 calls from the same spin densities."""

import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np
import pyscf
from pin_pyscf import atoms
from pyscf import gto, mp, scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atv_perf")
    parser.add_argument("--size", type=int, default=13, help="water count")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    pyscf.lib.num_threads(args.threads)
    geometry = [
        (element, (0, y, z + x)) for element, (x, y, z) in atoms("water", args.size)
    ]
    mol = gto.M(
        atom=geometry,
        basis="sto-3g",
        cart=True,
        unit="Angstrom",
        charge=1,
        spin=1,
        verbose=0,
    )

    def reference():
        hf = scf.UHF(mol)
        hf.conv_tol = 1e-12
        hf.conv_tol_grad = 1e-10
        hf.max_cycle = 200
        return hf

    seed = reference()
    seed.kernel(dm0=seed.get_init_guess(key="1e"))
    if not seed.converged:
        raise RuntimeError("PySCF UHF seed did not converge")
    density = seed.make_rdm1()
    # Cartesian STO-3G contains only normalized s and px,py,pz functions.
    # Both codes keep these in atom and shell order.
    stdin = " ".join(map(str, density.ravel()))
    command = [
        args.atv_perf,
        "run",
        "--case",
        "scf.ump2-cpu",
        "--variant",
        "seeded",
        "--size",
        str(args.size),
        "--threads",
        str(args.threads),
        "--warmup",
        "0",
        "--repeats",
        "1",
        "--json",
    ]
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "atoms": mol.natm,
                "nao": mol.nao,
                "threads": args.threads,
                "energy_tol": 1e-12,
                "grad_tol": 1e-10,
                "density_tol": None,
                "max_cycle": 200,
                "seed_energy": seed.e_tot,
                "load": os.getloadavg(),
            }
        ),
        flush=True,
    )
    for sample in range(6):  # discard warmup pair
        hf = reference()
        start = time.perf_counter()
        hf.kernel(dm0=density.copy())
        if not hf.converged:
            raise RuntimeError("PySCF UHF did not converge")
        solver = mp.UMP2(hf)
        solver.kernel(with_t2=False)
        elapsed = time.perf_counter() - start
        energies = {
            "e_uhf": hf.e_tot,
            "e_ss": solver.e_corr_ss,
            "e_os": solver.e_corr_os,
            "e_corr": solver.e_corr,
            "e_tot": solver.e_tot,
        }
        print(
            json.dumps(
                dict(
                    pyscf=pyscf.__version__,
                    sample=sample,
                    t_oracle_s=elapsed,
                    iterations=hf.cycles,
                    converged=hf.converged,
                    **energies,
                )
            ),
            flush=True,
        )
        with tempfile.NamedTemporaryFile() as output:
            subprocess.run(
                [*command, output.name],
                input=stdin,
                text=True,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            report = json.load(output)[0]
        metrics = {k: v["value"] for k, v in report["metrics"].items()}
        print(
            json.dumps(
                dict(sample=sample, t_s=report["samples"][0]["seconds"], **metrics)
            ),
            flush=True,
        )
        if not metrics["converged"]:
            raise RuntimeError("Atomiverse UHF did not converge")
        for key, value in energies.items():
            np.testing.assert_allclose(
                metrics[key], value, rtol=1e-9, atol=0 if value else 1e-12, err_msg=key
            )
    print(json.dumps({"load": os.getloadavg()}))


if __name__ == "__main__":
    main()
