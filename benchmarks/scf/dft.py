"""Molecular KS benchmarks through public APIs and live independent PySCF.

Adapter factories import and fingerprint runtimes only. Each measured call
constructs its own frame, molecule, integration grid and solver, then releases
them. CUDA participation requires the matching molecular method.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Participant, Row, System
from benchmarks.scf.hf import (
    BOHR_IN_ANGSTROM,
    HARTREE_IN_EV,
    BindingMissing,
    CapabilityUnavailable,
    NotConverged,
    ScientificFailure,
    _metadata,
    _shared_libraries,
    _thread_mismatch,
)
from benchmarks.scf.hf import (
    systems as hf_systems,
)

# Explicit ingredients avoid PySCF alias changes and distinguish VWN5 LSDA
# from the VWN-RPA correlation used by ATV's B3LYP implementation.
PYSCF_XC = {
    "LSDA": "LDA_X,LDA_C_VWN",
    "PBE": "GGA_X_PBE,GGA_C_PBE",
    "PBEsol": "GGA_X_PBE_SOL,GGA_C_PBE_SOL",
    "RevPBE": "GGA_X_PBE_R,GGA_C_PBE",
    "RPBE": "GGA_X_RPBE,GGA_C_PBE",
    "OptB88VdW": "GGA_X_OPTB88_VDW,LDA_C_PW",
    "PW86PBE": "GGA_X_PW86,GGA_C_PBE",
    "PW92": "LDA_C_PW",
    "PBE0": "0.25*HF + 0.75*GGA_X_PBE,GGA_C_PBE",
    "BLYP": "GGA_X_B88,GGA_C_LYP",
    "B3LYP": "0.20*HF + 0.08*LDA_X + 0.72*GGA_X_B88,0.19*LDA_C_VWN_RPA + 0.81*GGA_C_LYP",
    # Standard libxc CAM includes attenuated B88 exchange and VWN5.
    # A custom B3LYP + long-range-HF composition is a different model.
    "CAMB3LYP": "HYB_GGA_XC_CAM_B3LYP",
    # PySCF uses the -V name even when nlc=0 excludes VV10.
    "WB97M": "wb97m-v",
}


def systems(*names: str) -> list[System]:
    """Read DFT-specific geometries and share the existing HF fixtures."""
    canonical = json.loads(
        (Path(__file__).resolve().parents[1] / "systems/dft.json").read_text()
    )
    if "water_chain12" in names:
        chain = hf_systems("water_chain16")[0]
        canonical["water_chain12"] = {
            "id": "water_chain12",
            "label": "12 parallel waters at 4 Angstrom intervals",
            "tiers": ["performance"],
            "atomic_numbers": chain.atomic_numbers[:36],
            "positions_angstrom": chain.positions_angstrom[:36],
        }
    return [
        System.model_validate(canonical[name])
        if name in canonical
        else hf_systems(name)[0]
        for name in names
    ]


def row(
    method: str,
    xc: str,
    task: str,
    names: list[str],
    *,
    basis: str = "STO-3G",
    vv10: bool = False,
) -> Row:
    if vv10 and (xc != "WB97M" or task != "energy" or method not in {"RKS", "UKS"}):
        raise ValueError("VV10 requires a WB97M RKS or UKS energy")
    double_hybrid = (method, xc, task) == ("RKS", "B2PLYP", "double_hybrid")
    if not double_hybrid and (
        method not in {"RKS", "UKS", "ROKS"}
        or xc not in PYSCF_XC
        or task not in {"energy", "forces", "hessian"}
    ):
        raise ValueError("unsupported molecular KS benchmark declaration")
    model = {
        "method": method,
        "xc": xc,
        "pyscf_xc": "0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP"
        if double_hybrid
        else PYSCF_XC[xc],
        "basis": basis,
        "cartesian": basis in {"STO-3G", "6-31G", "6-31G*"},
        "comparison_class": "matched_accuracy",
        "grid": "MatchPySCF",
        "pyscf_grid_level": 3,
        "grid_response": True,
        "small_rho_cutoff": 0.0,
        "init_guess": "minao",
        "conv_tol": 1e-12,
        "conv_tol_grad": 1e-8,
        "max_cycle": 200,
        "damping": 0.0,
        "diis_space": 8,
        "diis_start_cycle": 1,
    }
    if xc == "WB97M":
        model.update(nlc="" if vv10 else 0, disp=None, alignment=1, sort_grids=False)
    checks = [
        Check(
            observable="energy_hartree",
            unit="Ha",
            atol=1e-8,
            justification="Live PySCF KS with explicit XC ingredients and matched level-3 quadrature.",
        )
    ]
    if vv10:
        checks.append(
            Check(
                observable="nonlocal_hartree",
                unit="Ha",
                atol=1e-7,
                justification="PySCF nr_nlc_vxc on the final total density.",
            )
        )
    if task == "hessian":
        model["step_bohr"] = 1e-4
        checks.append(
            Check(
                observable="hessian_ev_a2",
                unit="eV/Å²",
                atol=0.02,
                justification="All Cartesian components against moving-grid PySCF gradient differences at the archived step.",
            )
        )
    if double_hybrid:
        checks = [
            Check(
                observable=name,
                unit="Ha",
                atol=1e-6,
                justification="Composed PySCF RKS and canonical MP2, scf/rks B2PLYP pin.",
            )
            for name in ("energy_hartree", "ks_hartree", "mp2_hartree", "pt2_hartree")
        ]
    if task == "forces":
        checks.append(
            Check(
                observable="forces_hartree_per_bohr",
                unit="Ha/Bohr",
                atol=1e-6,
                justification="Every analytic force component against live PySCF with full moving-grid response.",
            )
        )
    cuda_lsda = (method, xc, basis, task) == ("RKS", "LSDA", "STO-3G", "energy")
    if cuda_lsda:
        checks.extend(
            Check(
                observable=name,
                unit=unit,
                atol=1e-8,
                justification="PySCF nr_rks on the converged density without grid removal.",
            )
            for name, unit in (
                ("grid_electrons", "electrons"),
                ("grid_xc_hartree", "Ha"),
            )
        )
    selected = systems(*names)
    if basis != "STO-3G":
        for system in selected:
            system.tiers = [tier for tier in system.tiers if tier != "smoke"]
    return Row(
        id=f"{method.lower()}.{xc.lower()}{'v' if vv10 else ''}.{basis.lower().replace('-', '').replace('*', 's')}.{task}",
        label=f"{method} {xc}{'-V' if vv10 else ''}/{basis} {task}",
        capability="dft.b2plyp.energy"
        if double_hybrid
        else f"dft.{method.lower()}.{'gradient' if task == 'forces' else task}",
        task=task,
        model=model,
        systems=selected,
        reference="pyscf.cpu",
        participants=[
            Participant(
                id="atv.cpu",
                engine="atomiverse",
                backend="cpu",
                role="atv",
                required=True,
                entrypoint="benchmarks.scf.dft:atv_adapter",
                options={"max_memory_mb": 4000.0},
            ),
            Participant(
                id="atv.cuda",
                engine="atomiverse",
                backend="cuda",
                role="atv",
                available=cuda_lsda,
                unavailable_reason=None if cuda_lsda else (
                    f"Gaussian CUDA {method} {xc}{'-V' if vv10 else ''}/{basis} {task} is not implemented"
                ),
                entrypoint="benchmarks.scf.dft:atv_adapter",
            ),
            Participant(
                id="pyscf.cpu",
                engine="pyscf",
                backend="cpu",
                role="oracle",
                required=True,
                entrypoint="benchmarks.scf.dft:pyscf_adapter",
            ),
        ],
        checks=checks,
    )


def atv_adapter(row: Row, system: System, participant: Participant, threads: int):
    if not participant.available or participant.backend not in {"cpu", "cuda"}:
        raise CapabilityUnavailable(
            participant.unavailable_reason or "Gaussian CUDA KS is not implemented"
        )
    np = importlib.import_module("numpy")
    molpy = importlib.import_module("molpy")
    scf = importlib.import_module("atomiverse.scf")
    threadpoolctl = importlib.import_module("threadpoolctl")
    cuda = participant.backend == "cuda"
    cls = getattr(scf, ("Cuda" if cuda else "") + row.model["method"], None)
    if cls is None or not hasattr(cls, "grid"):
        raise BindingMissing(
            "Public KS method with an explicit integration-grid control is required"
        )
    if row.task == "double_hybrid" and not hasattr(cls, "b2plyp"):
        raise BindingMissing("The B2PLYP benchmark requires RKS.b2plyp(frame)")
    limits = threadpoolctl.threadpool_limits(limits=threads)
    backend = scf.cuda_backend_info() if cuda else scf.backend_info()
    meta = _metadata(
        "atomiverse",
        importlib.import_module(cls.__module__),
        threadpoolctl,
        threads,
        backend=participant.backend,
        backend_info=backend,
    )
    meta.update(
        requested_model=row.model,
        comparison_class="matched_accuracy",
        resource_mismatch=_thread_mismatch(meta["threadpools"], threads)
        or (not cuda and backend.get("openmp_threads") != threads),
    )

    def run():
        _ = limits
        xyz = np.asarray(system.positions_angstrom, dtype=np.float64)
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        for axis, name in enumerate(["x", "y", "z"]):
            atoms.insert(name, xyz[:, axis].copy())
        atoms.insert(
            "atomic_number", np.asarray(system.atomic_numbers, dtype=np.uint32)
        )
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(max(40.0, float(np.ptp(xyz, axis=0).max()) + 24.0))
        kwargs = {
            "basis": row.model["basis"],
            "xc": row.model["xc"],
            "charge": system.charge,
            "tol": row.model["conv_tol"],
            "max_iter": row.model["max_cycle"],
        }
        if row.model["method"] in {"UKS", "ROKS"}:
            electrons = sum(system.atomic_numbers) - system.charge
            kwargs.update(
                n_alpha=(electrons + system.spin) // 2,
                n_beta=(electrons - system.spin) // 2,
            )
        solver = cls(**kwargs)
        if row.model.get("nlc") == "":
            solver.vv10 = True
        try:
            if not cuda:
                solver.grid = row.model["grid"]
                solver.max_memory_mb = participant.options["max_memory_mb"]
            for field in [
                "init_guess",
                "damping",
                "conv_tol_grad",
                "diis_space",
                "diis_start_cycle",
            ]:
                if cuda and field != "conv_tol_grad":
                    if getattr(solver, field) != row.model[field]:
                        raise ScientificFailure(f"CUDA RKS has a different {field}")
                else:
                    setattr(solver, field, row.model[field])
            if solver.grid != row.model["grid"] or solver.xc != row.model["xc"]:
                raise ScientificFailure(
                    "Native KS grid or XC differs from the requested model"
                )
            forces = None
            observables = {}
            if row.task == "forces":
                forces = np.asarray(solver.forces(frame), dtype=np.float64).copy()
                columns = np.column_stack(
                    [np.asarray(frame["atoms"][key]) for key in ["fx", "fy", "fz"]]
                )
                if columns.shape != forces.shape or not np.allclose(
                    forces, columns, rtol=0, atol=1e-8
                ):
                    raise ScientificFailure(
                        "Frame forces disagree with the public KS force result"
                    )
            elif row.task == "hessian":
                hessian = scf.Hessian(solver).run(frame)
                size = xyz.size
                if (
                    hessian.shape != (size, size)
                    or not np.isfinite(hessian).all()
                    or np.max(np.abs(hessian - hessian.T)) > 1e-8
                ):
                    raise ScientificFailure("Invalid Cartesian KS Hessian")
            elif row.task == "double_hybrid":
                result = solver.b2plyp(frame)
                full = result.e_corr_os + result.e_corr_ss
                if not (
                    abs(result.e_corr - 0.27 * full) < 1e-12
                    and abs(result.e_tot - solver.energy() - result.e_corr) < 1e-12
                ):
                    raise ScientificFailure("Inconsistent B2PLYP energy decomposition")
                observables.update(
                    ks_hartree=solver.energy(), mp2_hartree=full, pt2_hartree=result.e_corr
                )
            else:
                solver.run(frame)
            energy = result.e_tot if row.task == "double_hybrid" else float(solver.energy())
            if not solver.converged() or not np.isfinite(energy):
                raise NotConverged("Native KS did not return a finite converged energy")
            frame_energy = float(frame.meta["energy"]) / HARTREE_IN_EV
            if not np.isfinite(frame_energy) or abs(frame_energy - energy) > 1e-10:
                raise ScientificFailure("Frame energy and KS Hartree total disagree")
            observables["energy_hartree"] = energy
            if row.model.get("nlc") == "":
                observables["nonlocal_hartree"] = solver.nonlocal_energy()
            if row.task == "tddft":
                roots = row.model["n_states"]
                result = scf.UKSTDDFT(solver).run(roots)
                if result.tda or result.energy_ev.shape != (roots,):
                    raise ScientificFailure("Incomplete UKS full-response spectrum")
                observables["excitation_ev"] = result.energy_ev.tolist()
            if row.id == "rks.lsda.sto3g.energy":
                observables.update(
                    grid_electrons=float(solver.grid_electrons()),
                    grid_xc_hartree=float(solver.grid_xc_energy()),
                )
            if row.task == "hessian":
                observables["hessian_ev_a2"] = hessian.tolist()
            if row.task == "tda":
                td = scf.TDA(solver)
                for channel in ("singlet", "triplet"):
                    roots = td.run(row.model["n_states"], scf.ExcitationChannel[channel])
                    observables[f"{channel}_energy_ev"] = roots.energy_ev.tolist()
            if forces is not None:
                forces *= BOHR_IN_ANGSTROM / HARTREE_IN_EV
                if (
                    forces.shape != (len(system.atomic_numbers), 3)
                    or not np.isfinite(forces).all()
                ):
                    raise ScientificFailure("Invalid native KS force array")
                if np.linalg.norm(forces) < 1e-8:
                    raise ScientificFailure(
                        "Nonstationary KS workload returned zero forces"
                    )
                if system.id == "water_asymmetric" and np.any(np.abs(forces) < 1e-8):
                    raise ScientificFailure(
                        "Asymmetric water requires nine nonzero force components"
                    )
                if (
                    row.model["xc"] == "WB97M"
                    and np.max(np.abs(forces.sum(axis=0))) > 1e-9
                ):
                    raise ScientificFailure("WB97M raw force sum exceeds 1e-9 Ha/Bohr")
                observables["forces_hartree_per_bohr"] = forces.tolist()
            resolved = {
                field: getattr(solver, field)
                for field in [
                    "basis",
                    "charge",
                    "xc",
                    "grid",
                    "tol",
                    "max_iter",
                    *([] if cuda else ["max_memory_mb"]),
                    "init_guess",
                    "damping",
                    "conv_tol_grad",
                    "diis_space",
                    "diis_start_cycle",
                ]
            }
            if row.model["method"] == "UKS" and row.task in {"energy", "forces"}:
                resolved.update(
                    n_alpha=kwargs["n_alpha"],
                    n_beta=kwargs["n_beta"],
                    spin_square=float(solver.spin_square()),
                )
            if row.model["method"] == "ROKS":
                spin_error = float(solver.spin_contamination())
                if not abs(spin_error) <= 1e-10:
                    raise ScientificFailure("ROKS determinant is not spin pure")
                resolved["spin_contamination"] = spin_error
                if forces is not None:
                    net = forces.sum(axis=0)
                    if np.abs(net).max() >= 1e-8:
                        raise ScientificFailure("ROKS net force exceeds 1e-8 Ha/Bohr")
                    resolved["net_force_hartree_per_bohr"] = net.tolist()
            resolved.update(
                converged=True,
                iterations=int(solver.iterations()),
                solver_type=type(solver).__name__,
                final_residuals="not_exposed",
            )
            return {
                "observables": observables,
                "metadata": {**meta, "resolved_settings": resolved},
            }
        finally:
            del solver, frame, atoms

    return run


def pyscf_adapter(row: Row, system: System, participant: Participant, threads: int):
    if participant.backend != "cpu":
        raise CapabilityUnavailable(
            "This molecular KS reference adapter requires PySCF CPU"
        )
    np = importlib.import_module("numpy")
    pyscf = importlib.import_module("pyscf")
    gto = importlib.import_module("pyscf.gto")
    dft = importlib.import_module("pyscf.dft")
    tdscf = importlib.import_module("pyscf.tdscf") if row.task == "tda" else None
    mp = importlib.import_module("pyscf.mp") if row.task == "double_hybrid" else None
    gen_grid = importlib.import_module("pyscf.dft.gen_grid")
    radi = importlib.import_module("pyscf.dft.radi")
    threadpoolctl = importlib.import_module("threadpoolctl")
    limits = threadpoolctl.threadpool_limits(limits=threads)
    pyscf.lib.num_threads(threads)
    meta = _metadata(
        "pyscf",
        dft,
        threadpoolctl,
        threads,
        backend="cpu",
        pyscf_version=pyscf.__version__,
        pyscf_num_threads=pyscf.lib.num_threads(),
    )
    for file in _shared_libraries(
        Path(pyscf.__file__).resolve().parent / "lib", recursive=True
    ):
        meta["binaries_sha256"][str(file)] = file_hash(file)
    primary = next(
        (path for path in meta["binaries_sha256"] if "libcgto" in path), None
    )
    meta.update(
        binary_path=primary,
        binary_sha256=meta["binaries_sha256"].get(primary),
        requested_model=row.model,
        comparison_class="matched_accuracy",
        resource_mismatch=_thread_mismatch(meta["threadpools"], threads)
        or pyscf.lib.num_threads() != threads,
    )

    def run():
        _ = limits
        mol = gto.M(
            atom=list(zip(system.atomic_numbers, system.positions_angstrom)),
            basis=row.model["basis"],
            charge=system.charge,
            spin=system.spin,
            unit="Angstrom",
            cart=row.model["cartesian"],
            verbose=0,
        )
        solver = getattr(dft, row.model["method"])(mol)
        try:
            solver.xc = row.model["pyscf_xc"]
            solver.grids.level = row.model["pyscf_grid_level"]
            solver.grids.prune = gen_grid.nwchem_prune
            solver.grids.radi_method = radi.treutler_ahlrichs
            solver.grids.radii_adjust = radi.treutler_atomic_radii_adjust
            solver.grids.becke_scheme = gen_grid.original_becke
            solver.small_rho_cutoff = row.model["small_rho_cutoff"]
            solver.conv_tol = row.model["conv_tol"]
            solver.conv_tol_grad = row.model["conv_tol_grad"]
            solver.max_cycle = row.model["max_cycle"]
            solver.diis_space = row.model["diis_space"]
            solver.diis_start_cycle = row.model["diis_start_cycle"]
            solver.damp = row.model["damping"]
            solver.init_guess = row.model["init_guess"]
            if row.model["xc"] == "WB97M":
                solver.nlc = row.model["nlc"]
                solver.disp = row.model["disp"]
                if bool(solver.do_nlc()) != (solver.nlc == ""):
                    raise ScientificFailure("Unexpected WB97M nonlocal setting")
                solver.grids.alignment = row.model["alignment"]
                solver.grids.build(sort_grids=row.model["sort_grids"])
                if solver.do_nlc():
                    solver.nlcgrids = solver.grids
            diagnostics = {}
            if row.model["method"] in {"RKS", "UKS"} and row.task in {
                "energy",
                "forces",
            }:
                # Observe the physical Fock before and after PySCF's extra cycle
                # without changing its convergence criterion or rebuilding J/XC.
                solver.callback = lambda env: diagnostics.update(
                    cycle_density_change=float(env["norm_ddm"]),
                    cycle_gradient_norm=float(env["norm_gorb"]),
                    cycle_energy_change=float(env["e_tot"] - env["last_hf_e"]),
                )
                solver.post_kernel = lambda env: diagnostics.update(
                    final_gradient_norm=float(env["norm_gorb"])
                )
            energy = float(solver.kernel())
            if not solver.converged or not np.isfinite(energy):
                raise NotConverged("Independent PySCF KS did not converge")
            if diagnostics and row.model["method"] == "UKS":
                diagnostics.update(
                    n_alpha=mol.nelec[0],
                    n_beta=mol.nelec[1],
                    spin_square=float(solver.spin_square()[0]),
                    occupations=solver.mo_occ.tolist(),
                    frontier_hartree=[
                        {
                            "homo": float(e[occ > 0].max()) if occ.any() else None,
                            "lumo": float(e[occ == 0].min()) if not occ.all() else None,
                        }
                        for e, occ in zip(solver.mo_energy, solver.mo_occ)
                    ],
                )
            observables = {"energy_hartree": energy}
            if row.model.get("nlc") == "":
                dm = solver.make_rdm1()
                if dm.ndim == 3:
                    dm = dm.sum(axis=0)
                _, enlc, _ = solver._numint.nr_nlc_vxc(mol, solver.grids, solver.xc, dm)
                observables["nonlocal_hartree"] = float(enlc)
            if row.task in {"forces", "hessian"}:
                gradient = solver.nuc_grad_method()
                gradient.grid_response = row.model["grid_response"]
            if row.task == "hessian":
                finite_diff = importlib.import_module("pyscf.tools.finite_diff")
                tensor = finite_diff.kernel(
                    gradient, displacement=row.model["step_bohr"]
                )
                size = 3 * mol.natm
                matrix = tensor.transpose(0, 2, 1, 3).reshape(size, size)
                observables["hessian_ev_a2"] = (
                    matrix * (HARTREE_IN_EV / 0.529177210903**2)
                ).tolist()
                # The scanner resets shared grids. Restore the reference as on ATV.
                solver.kernel()
                if not solver.converged or abs(solver.e_tot - energy) > 1e-8:
                    raise NotConverged("PySCF failed to restore the KS reference")
            if row.task == "double_hybrid":
                full = float(mp.MP2(solver).kernel(with_t2=False)[0])
                if not np.isfinite(full):
                    raise ScientificFailure("Nonfinite PySCF MP2 correlation energy")
                observables.update(
                    ks_hartree=energy,
                    mp2_hartree=full,
                    pt2_hartree=0.27 * full,
                    energy_hartree=energy + 0.27 * full,
                )
            if row.task == "tddft":
                td = importlib.import_module("pyscf.tdscf").TDDFT(solver)
                td.nstates = row.model["n_states"]
                td.conv_tol = row.model["td_conv_tol"]
                td.kernel()
                if len(td.e) != row.model["n_states"] or not np.all(td.converged):
                    raise NotConverged("PySCF UKS response roots did not converge")
                observables["excitation_ev"] = (td.e * HARTREE_IN_EV).tolist()
            if row.id == "rks.lsda.sto3g.energy":
                count, exc, _ = solver._numint.nr_rks(
                    mol, solver.grids, solver.xc, solver.make_rdm1()
                )
                observables.update(
                    grid_electrons=float(count), grid_xc_hartree=float(exc)
                )
            if tdscf is not None:
                count = row.model["n_states"]
                for channel in ("singlet", "triplet"):
                    td = tdscf.TDA(solver)
                    td.singlet = channel == "singlet"
                    td.nstates = count
                    td.conv_tol = row.model["td_conv_tol"]
                    td.max_cycle = row.model["td_max_cycle"]
                    td.lindep = row.model["td_lindep"]
                    td.kernel()
                    if len(td.converged) != count or not all(td.converged):
                        raise NotConverged(f"PySCF {channel} TDA roots did not converge")
                    observables[f"{channel}_energy_ev"] = (td.e * HARTREE_IN_EV).tolist()
            if row.task == "forces":
                forces = -np.asarray(gradient.kernel(), dtype=np.float64)
                del gradient
                if (
                    forces.shape != (len(system.atomic_numbers), 3)
                    or not np.isfinite(forces).all()
                ):
                    raise ScientificFailure("Invalid independent KS analytic forces")
                if np.linalg.norm(forces) < 1e-8:
                    raise ScientificFailure(
                        "Independent nonstationary KS workload returned zero forces"
                    )
                if system.id == "water_asymmetric" and np.any(np.abs(forces) < 1e-8):
                    raise ScientificFailure(
                        "Independent asymmetric water has a zero force component"
                    )
                observables["forces_hartree_per_bohr"] = forces.tolist()
            resolved = {
                **diagnostics,
                "xc": solver.xc,
                "grid_level": solver.grids.level,
                "alignment": solver.grids.alignment,
                "do_nlc": solver.do_nlc(),
                "disp": solver.disp,
                "grid_points": len(solver.grids.weights),
                "radial": "treutler_ahlrichs",
                "pruning": "nwchem_prune",
                "radii_adjust": "treutler_atomic_radii_adjust",
                "partition": "original_becke",
                "small_rho_cutoff": float(solver.small_rho_cutoff),
                "grid_response": row.model["grid_response"]
                if row.task in {"forces", "hessian"}
                else "not_requested",
                "cartesian": bool(mol.cart),
                "nao": int(mol.nao_nr()),
                "converged": True,
                "iterations": getattr(solver, "cycles", None),
                "init_guess": solver.init_guess,
                "conv_tol": float(solver.conv_tol),
                "conv_tol_grad": float(solver.conv_tol_grad),
                "max_cycle": int(solver.max_cycle),
                "damping": float(solver.damp),
                "diis_space": int(solver.diis_space),
                "diis_start_cycle": int(solver.diis_start_cycle),
                "solver_type": type(solver).__module__ + "." + type(solver).__name__,
            }
            return {
                "observables": observables,
                "metadata": {**meta, "resolved_settings": resolved},
            }
        finally:
            del solver, mol

    return run
