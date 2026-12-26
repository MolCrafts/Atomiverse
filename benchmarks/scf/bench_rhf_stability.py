"""Real RHF stability on converged references, one lowest root per channel."""

from benchmarks.framework.specification import Check, Method
from benchmarks.scf import hf

_row = hf.row("RHF", "sto3g.stability", "stability", "STO-3G", ["h2", "water_chain16"])
_row.capability = "hf.stability"
_row.cuda_only = False
_row.model.update(
    conv_tol=1e-10,
    davidson_tol=1e-13,
    residual_tol=1e-7,
)
_row.participants = [p for p in _row.participants if p.backend == "cpu"]
for _participant in _row.participants:
    if _participant.role == "oracle":
        _participant.options.update(max_space=160, max_davidson=1000)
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
    meta["resolved_settings"] = dict(
        model, **participant.options, iterations=mf.cycles, energy=mf.e_tot
    )

    def run():
        _ = limits
        # PySCF scf/stability.py rhf_internal and rhf_external. Use the
        # native operators with davidson1 to set a common normalized residual
        # tolerance and count products. The default 50 cycles can return
        # unconverged roots for a cluster of nearly degenerate excitations.
        diagnostics = {}

        def solve(name, action, diag, initial, scale):
            products = 0

            def apply(vectors):
                nonlocal products
                products += len(vectors)
                return [action(x) for x in vectors]

            def precond(dx, e, x0):
                gap = diag - e
                gap[abs(gap) < 1e-8] = 1e-8
                return dx / gap

            _, roots, modes = lib.davidson1(
                apply,
                initial,
                precond,
                nroots=1,
                tol=model["davidson_tol"] * scale,
                tol_residual=model["residual_tol"] * scale,
                max_cycle=participant.options["max_davidson"],
                max_space=participant.options["max_space"],
                verbose=0,
            )
            raw, mode = roots[0], modes[0]
            residual = np.linalg.norm(action(mode) - raw * mode) / scale
            if not residual <= model["residual_tol"]:
                raise hf.NotConverged(f"{name} residual {residual} Ha")
            diagnostics[name] = dict(products=products, residual=residual)
            if raw < -1e-5:
                stability._rotate_mo(mf.mo_coeff, mf.mo_occ, mode)
            return raw

        g, hop, diag = stability.newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ)
        diag *= 2
        initial = np.zeros_like(g)
        initial[g != 0] = 1 / diag[g != 0]
        internal = solve("singlet", lambda x: hop(x).real * 2, diag, initial, 4)
        _, _, triplet, diag = stability._gen_hop_rhf_external(mf)
        initial = np.zeros_like(diag)
        initial[diag > 1e-5] = 1 / diag[diag > 1e-5]
        external = solve("triplet", triplet, diag, initial, 1)
        return dict(
            observables=dict(
                internal_hartree=internal / 4,
                external_hartree=external,
                internal_stable=int(internal >= -1e-5),
                external_stable=int(external >= -1e-5),
            ),
            metadata=dict(meta, davidson=diagnostics),
        )

    return run


if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
