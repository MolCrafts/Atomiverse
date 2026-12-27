"""Compare complete singlet direct RPA spectra and RHF + response wall times."""

import argparse
import json
import math
import os
from time import perf_counter

import numpy as np

from benchmarks.scf.hf import NotConverged, ScientificFailure, eight_water_chain


def _check_spectrum(roots, states, trace, correlation, total, rhf):
    if (
        len(roots) != states
        or not np.isfinite(roots).all()
        or np.any(roots <= 0)
        or np.any(np.diff(roots) < 0)
    ):
        raise ScientificFailure(
            "Expected a complete, positive, ordered singlet spectrum"
        )
    if not abs(correlation - (math.fsum(roots) - trace) / 2) <= 1e-12:
        raise ScientificFailure("Direct RPA plasmon identity failed")
    if not abs(total - (rhf + correlation)) <= 1e-12:
        raise ScientificFailure("Direct RPA total energy identity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    system = eight_water_chain()
    parser.add_argument("--system", choices=[system.id], default=system.id)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    import molpy
    import pyscf
    from atomiverse import scf
    from pyscf import gto, tdscf

    basis = "STO-3G"
    tol, grad, cycles = 1e-12, 1e-9, 200
    mol = gto.M(
        atom=list(zip(system.atomic_numbers, system.positions_angstrom)),
        unit="Angstrom",
        basis=basis,
        cart=True,
        verbose=0,
    )
    occupied = mol.nelectron // 2
    states = occupied * (mol.nao - occupied)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(system.atomic_numbers, dtype=np.uint32))
    atoms.insert("mass", mol.atom_mass_list(isotope_avg=True))
    for key, column in zip("xyz", np.asarray(system.positions_angstrom).T):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(52.0)

    threads = scf.backend_info()["openmp_threads"]
    if threads != pyscf.lib.num_threads():
        raise RuntimeError(
            "Set OMP_NUM_THREADS to the same thread count for both engines"
        )
    print(
        json.dumps(
            dict(
                system=system.id,
                states=states,
                pyscf=pyscf.__version__,
                basis=basis,
                cart=True,
                threads=threads,
                energy_tol=tol,
                gradient_tol=grad,
                density_tol=None,
                max_cycles=cycles,
                guess="hcore",
                damping=0,
                diis_start=1,
                diis_space=8,
                load_before=os.getloadavg(),
            )
        )
    )
    best_cpu = best_ref = math.inf
    for run in range(args.repeat + 1):
        ref = pyscf.scf.RHF(mol)
        ref.init_guess = "1e"
        ref.conv_tol = tol
        ref.max_cycle = cycles
        cpu = scf.RHF(basis, tol=tol, max_iter=cycles)
        cpu.init_guess = "hcore"
        cpu.damping = ref.damp = 0.0
        cpu.conv_tol_grad = ref.conv_tol_grad = grad
        cpu.diis_start_cycle = ref.diis_start_cycle = 1
        cpu.diis_space = ref.diis_space = 8

        start = perf_counter()
        ref.kernel()
        if not ref.converged:
            raise NotConverged("PySCF RHF")
        # PySCF tdscf/rks.py dRPA removes exchange from the response only.
        # A-B is diagonal, so the symmetric Casida problem yields every pole.
        a, b = tdscf.dRPA(ref.to_rks(xc="HF")).get_ab()
        a, b = a.reshape(states, states), b.reshape(states, states)
        d = np.sqrt(np.diag(a - b))
        roots = np.sqrt(np.linalg.eigvalsh(d[:, None] * (a + b) * d))
        trace = float(np.trace(a))
        corr = (math.fsum(roots) - trace) / 2
        total = ref.e_tot + corr
        ref_s = perf_counter() - start

        start = perf_counter()
        cpu.run(frame)
        if not cpu.converged():
            raise NotConverged("Atomiverse RHF")
        result = scf.DirectRPA(cpu).run()
        poles = np.asarray(result.omega_ha)
        cpu_s = perf_counter() - start

        _check_spectrum(roots, states, trace, corr, total, ref.e_tot)
        _check_spectrum(
            poles, states, result.tr_A, result.e_corr, result.e_tot, cpu.energy()
        )
        errors = dict(
            pole=float(np.max(abs(poles - roots))),
            trace=abs(result.tr_A - trace),
            correlation=abs(result.e_corr - corr),
            total=abs(result.e_tot - total),
        )
        print(
            json.dumps(
                dict(
                    run=run,
                    warmup=run == 0,
                    pyscf=pyscf.__version__,
                    pyscf_cycles=ref.cycles,
                    cpu_cycles=cpu.iterations(),
                    pyscf_s=ref_s,
                    cpu_s=cpu_s,
                    errors_ha=errors,
                )
            ),
            flush=True,
        )
        if max(errors.values()) > 1e-6:
            raise ScientificFailure("Direct RPA difference exceeds 1e-6 Ha")
        if run:
            best_cpu = min(best_cpu, cpu_s)
            best_ref = min(best_ref, ref_s)
    print(
        json.dumps(
            dict(
                system=system.id,
                pyscf=pyscf.__version__,
                t_s=best_cpu,
                t_oracle_s=best_ref,
                load_after=os.getloadavg(),
            )
        )
    )


if __name__ == "__main__":
    main()
