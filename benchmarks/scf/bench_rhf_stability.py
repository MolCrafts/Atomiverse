"""Real RHF stability on converged references, one lowest root per channel."""

from unittest.mock import patch

from benchmarks.framework.specification import Check, Method
from benchmarks.scf import hf

_row = hf.row("RHF", "sto3g.stability", "stability", "STO-3G", ["h2", "water_chain16"])
_row.capability = "hf.stability"
_row.cuda_only = False
_row.model.update(conv_tol=1e-10, davidson_tol=1e-12)
_row.participants = [p for p in _row.participants if p.backend == "cpu"]
for _participant in _row.participants:
    _participant.entrypoint = (
        f"benchmarks.scf.bench_rhf_stability:{_participant.engine}_adapter"
    )
_row.checks = [
    Check(
        observable=f"{channel}_{field}",
        unit=unit,
        atol=tol,
        justification="PySCF real RHF A+B convention and matching stability verdicts away from zero.",
    )
    for channel in ("internal", "external")
    for field, unit, tol in (("hartree", "Ha", 1e-6), ("stable", "dimensionless", 0))
]
SPEC = Method(id="rhf_stability", rows=[_row])


def atomiverse_adapter(row, system, participant, threads):
    import molpy
    import numpy as np
    import threadpoolctl
    from atomiverse import _atomiverse, scf

    limits = threadpoolctl.threadpool_limits(threads)
    meta = hf._metadata(
        "atomiverse", _atomiverse, threadpoolctl, threads, backend="cpu"
    )
    model = row.model
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    xyz = np.asarray(system.positions_angstrom)
    for axis, values in zip("xyz", xyz.T):
        atoms.insert(axis, values.copy())
    atoms.insert("atomic_number", np.asarray(system.atomic_numbers, dtype=np.uint32))
    atoms.insert(
        "mass", np.array([{1: 1.008, 8: 15.999}[z] for z in system.atomic_numbers])
    )
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(float(np.ptp(xyz, axis=0).max()) + 24)
    mf = scf.RHF(model["basis"], system.charge, model["conv_tol"], model["max_cycle"])
    mf.max_memory_mb = participant.options["max_memory_mb"]
    for field in (
        "init_guess",
        "conv_tol_grad",
        "diis_space",
        "diis_start_cycle",
        "damping",
    ):
        setattr(mf, field, model[field])
    mf.run(frame)
    if not mf.converged():
        raise hf.NotConverged("RHF did not converge")
    meta["resolved_settings"] = dict(
        model, iterations=mf.iterations(), energy=mf.energy()
    )

    def run():
        _ = limits
        result = scf.Stability(mf).run()
        return dict(
            observables=dict(
                internal_hartree=result.internal_eigenvalue,
                external_hartree=result.external_eigenvalue,
                internal_stable=int(result.internal_stable),
                external_stable=int(result.external_stable),
            ),
            metadata=meta,
        )

    return run


def pyscf_adapter(row, system, participant, threads):
    import numpy as np
    import pyscf
    import threadpoolctl
    from pyscf import gto, lib, scf
    from pyscf.scf import stability

    lib.num_threads(threads)
    limits = threadpoolctl.threadpool_limits(threads)
    meta = hf._metadata("pyscf", pyscf, threadpoolctl, threads, backend="cpu")
    model = row.model
    mol = gto.M(
        atom=list(zip(system.atomic_numbers, system.positions_angstrom)),
        unit="Angstrom",
        charge=system.charge,
        basis=model["basis"],
        cart=True,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.init_guess = "1e"
    mf.damp = model["damping"]
    for field in (
        "conv_tol",
        "conv_tol_grad",
        "diis_space",
        "diis_start_cycle",
        "max_cycle",
    ):
        setattr(mf, field, model[field])
    mf.kernel()
    if not mf.converged:
        raise hf.NotConverged("PySCF RHF did not converge")
    meta["resolved_settings"] = dict(model, iterations=mf.cycles, energy=mf.e_tot)

    def run():
        _ = limits
        # PySCF scf/stability.py rhf_internal returns only orbitals and a flag.
        # Observe its actual Davidson root, including both factors of two.
        davidson = lib.davidson
        roots = []

        def record(*args, **kwargs):
            root, mode = davidson(*args, **kwargs)
            roots.append(root)
            return root, mode

        tol = model["davidson_tol"]
        with patch.object(lib, "davidson", record):
            _, stable = stability.rhf_internal(
                mf, nroots=1, tol=tol, return_status=True
            )
        # rhf_external also solves real -> complex. Select only its RHF -> UHF
        # operator, preserving PySCF's initial vector, preconditioner and rotation.
        _, _, hop, diag = stability._gen_hop_rhf_external(mf)
        initial = np.zeros_like(diag)
        initial[diag > 1e-5] = 1 / diag[diag > 1e-5]

        def precond(dx, e, x0):
            gap = diag - e
            gap[abs(gap) < 1e-8] = 1e-8
            return dx / gap

        external, mode = davidson(hop, initial, precond, tol=tol, nroots=1)
        if external < -1e-5:
            stability._rotate_mo(mf.mo_coeff, mf.mo_occ, mode)
        return dict(
            observables=dict(
                internal_hartree=roots[0] / 4,
                external_hartree=external,
                internal_stable=int(stable),
                external_stable=int(external >= -1e-5),
            ),
            metadata=meta,
        )

    return run


if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
