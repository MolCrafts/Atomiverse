"""HF declarations and public HF-reference adapters; each call owns fresh state.

No integral, molecule, density, solver or force oracle is prepared by an adapter
factory. Factories only import/configure runtimes and fingerprint their binaries.
The GHF Neel matrix is the declared input seed, assembled inside the timed call.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from benchmarks.framework.provenance import file_hash

if TYPE_CHECKING:
    from benchmarks.framework.specification import Participant, Row, System

HARTREE_IN_EV = 27.211386245988
BOHR_IN_ANGSTROM = 1.0 / 1.8897261245650618
_TZVPPD_COMMUTATOR_LIMIT = 1e-11


class BindingMissing(RuntimeError):
    benchmark_status = "binding_missing"


class CapabilityUnavailable(RuntimeError):
    benchmark_status = "not_implemented"


class NotConverged(RuntimeError):
    benchmark_status = "not_converged"


class ScientificFailure(RuntimeError):
    benchmark_status = "scientific_failure"


def systems(*names: str) -> list[System]:
    from benchmarks.framework.specification import System

    canonical = json.loads((Path(__file__).resolve().parents[1] / "systems/hf.json").read_text())
    return [System.model_validate(canonical[name]) for name in names]


def ethyl_water_chain(radical: System) -> System:
    from benchmarks.framework.specification import System

    chain = systems("water_chain16")[0]
    # Seven waters keep both spin transforms within the in-core benchmark.
    return System(id="ethyl_water7", label="Ethyl radical beside a seven-water chain",
                  tiers=["performance"], spin=radical.spin,
                  atomic_numbers=radical.atomic_numbers + chain.atomic_numbers[:21],
                  positions_angstrom=radical.positions_angstrom
                  + [[x + 6, y, z] for x, y, z in chain.positions_angstrom[:21]])


def eight_water_chain() -> System:
    from benchmarks.framework.specification import System

    chain = systems("water_chain16")[0]
    return System(id="water_chain8", label="Eight-water chain",
                  tiers=["acceptance", "performance"], atomic_numbers=chain.atomic_numbers[:24],
                  positions_angstrom=chain.positions_angstrom[:24])


def thirty_two_water_chain() -> System:
    from benchmarks.framework.specification import System

    chain = systems("water_chain16")[0]
    return System(id="water_chain32", label="32-water chain", tiers=["performance"],
                  atomic_numbers=chain.atomic_numbers * 2,
                  positions_angstrom=chain.positions_angstrom
                  + [[x + 64, y, z] for x, y, z in chain.positions_angstrom])


def participants(method: str, basis: str, task: str, guess: str) -> list[Participant]:
    from benchmarks.framework.specification import Participant

    common = dict(entrypoint="benchmarks.scf.hf:atv_adapter", engine="atomiverse", role="atv")
    cpu = Participant(id="atv.cpu", backend="cpu", required=True,
                      options={"max_memory_mb": 4000.0}, **common)
    reference = Participant(id="pyscf.cpu", engine="pyscf", backend="cpu", role="oracle", required=True,
                            entrypoint="benchmarks.scf.hf:pyscf_adapter")
    if task == "spin_square":
        return [cpu, reference]
    cuda_reason = None
    if method not in {"RHF", "UHF"}:
        cuda_reason = f"CUDA {method} is not implemented"
    elif method == "UHF" and (basis != "STO-3G" or guess != "minao"):
        cuda_reason = "CUDA UHF public envelope is STO-3G with its MINAO start"
    return [
        cpu,
        Participant(id="atv.cuda", backend="cuda", available=cuda_reason is None,
                    unavailable_reason=cuda_reason, **common),
        reference,
        Participant(id="gpu4pyscf.cuda", engine="gpu4pyscf", backend="cuda", role="oracle",
                    entrypoint="benchmarks.scf.hf:pyscf_adapter"),
    ]


def row(method: str, suffix: str, task: str, basis: str, names: list[str], *,
        guess: str = "hcore", energy_atol: float = 1e-8, neel: bool = False) -> Row:
    from benchmarks.framework.specification import Check, Row

    physical_basis = basis.removesuffix("-Cartesian")
    model = dict(method=method, comparison_class="matched_accuracy", basis=physical_basis,
                 cartesian=basis in {"STO-3G", "6-31G", "6-31G*", "def2-TZVPPD-Cartesian"},
                 init_guess=guess, conv_tol=1e-12, max_cycle=200,
                 conv_tol_grad=_TZVPPD_COMMUTATOR_LIMIT if physical_basis == "def2-TZVPPD" else 1e-8,
                 damping=0.7 if method == "GHF" else 0.0,
                 diis_space=6 if method == "GHF" else 8,
                 diis_start_cycle=5 if method == "GHF" else 1,
                 nonzero_force=task == "forces", neel=neel,
                 spin_rotation=2 * math.pi / 3 if neel else 0.0)
    checks = [Check(observable="energy_hartree", unit="Ha", atol=energy_atol,
                    justification="Live independent SCF reference; no archived golden replaces this call.")]
    if task == "forces":
        checks.append(Check(observable="forces_hartree_per_bohr", unit="Ha/Bohr", atol=1e-6,
                            justification="Analytic force components; sign and unit conversion are explicit."))
    if neel:
        checks.append(Check(observable="spin_mixing_norm", unit="dimensionless", atol=1e-4,
                            justification="Converged alpha/beta AO density block; both engines must also exceed 0.1."))
    if task == "spin_square":
        capability = "hf.spin_square"
        model["conv_tol_grad"] = 1e-10
        checks.append(Check(observable="spin_square", unit="dimensionless", atol=1e-9,
                            justification="Occupied spin overlap against PySCF UHF.spin_square()[0]."))
    else:
        capability = f"hf.{method.lower()}.{'gradient' if task == 'forces' else 'energy'}"
    selected_systems = systems(*names)
    if basis != "STO-3G":
        for selected in selected_systems:
            selected.tiers = [tier for tier in selected.tiers if tier != "smoke"]
    return Row(id=f"{method.lower()}.{suffix}", label=f"{method} {basis} {task} ({guess})",
               capability=capability, task=task, model=model, systems=selected_systems,
               participants=participants(method, basis, task, guess), reference="pyscf.cpu",
               checks=checks, cuda_only=True)


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version({"molpy": "molcrafts-molpy"}.get(name, name))
    except importlib.metadata.PackageNotFoundError:
        return None


def _metadata(engine, module, threadpoolctl, threads: int, **config) -> dict:
    paths = set()
    module_path = getattr(module, "__file__", None)
    if module_path:
        paths.add(str(Path(module_path).resolve()))
    pools = threadpoolctl.threadpool_info()
    paths.update(p["filepath"] for p in pools if p.get("filepath"))
    identities = {p: file_hash(p) for p in sorted(paths) if Path(p).is_file()}
    return dict(engine=engine, package_version=_version(engine), molpy_version=_version("molpy"),
                binary_path=module_path, binary_sha256=identities.get(str(Path(module_path).resolve())) if module_path else None,
                binaries_sha256=identities, requested_threads=threads, threadpools=pools,
                versions={name: _version(name) for name in [engine, "numpy", "scipy", "molpy", "threadpoolctl"]},
                actual_engine_config=config)


def _thread_mismatch(pools: list[dict], threads: int) -> bool:
    return any(p.get("num_threads") is not None and p["num_threads"] != threads for p in pools)


def _shared_libraries(root: Path, *, recursive: bool = False) -> list[Path]:
    discover = root.rglob if recursive else root.glob
    return sorted({file for pattern in ("*.so", "*.so.[0-9]*", "*.dylib")
                   for file in discover(pattern) if file.is_file()})


def _correlation_totals(hf, total, correlation, *, accounting_atol=1e-10):
    values = {
        "hf_energy_hartree": float(hf),
        "energy_hartree": float(total),
        "correlation_energy_hartree": float(correlation),
    }
    if (not all(math.isfinite(value) for value in values.values())
            or abs(values["energy_hartree"] - values["hf_energy_hartree"]
                   - values["correlation_energy_hartree"]) > accounting_atol):
        raise ScientificFailure("Post-HF energies are nonfinite or inconsistent")
    return values


def _correlation_observables(hf, total, correlation, **components):
    values = _correlation_totals(hf, total, correlation)
    if components.keys() not in ({"opposite_spin_energy_hartree", "same_spin_energy_hartree"},
                                 {"second_order_energy_hartree", "third_order_energy_hartree"},
                                 {"casscf_correlation_hartree", "pt2_hartree"}):
        raise ScientificFailure("Expected a complete MP2, MP3 or NEVPT2 decomposition")
    values.update({name: float(value) for name, value in components.items()})
    if (not all(math.isfinite(values[name]) for name in components)
            or abs(values["correlation_energy_hartree"]
                   - sum(values[name] for name in components)) > 1e-10):
        raise ScientificFailure("Post-HF energy components are nonfinite or inconsistent")
    return values


def _cis_observables(channel, count, energy, strength, moments):
    """Remove phase and degenerate-subspace rotations before componentwise comparison."""
    np = importlib.import_module("numpy")
    if (energy.shape != (count,) or strength.shape != (count,) or moments.shape != (count, 3)
            or not all(np.isfinite(x).all() for x in (energy, strength, moments))
            or np.any(energy <= 0) or np.any(np.diff(energy) < 0) or np.any(strength < 0)):
        raise ScientificFailure(f"Invalid {channel} CIS spectrum")
    if channel == "triplet" and (moments.any() or strength.any()):
        raise ScientificFailure("RHF triplets must be exactly dark")
    starts = np.r_[0, np.flatnonzero(np.diff(energy) > 1e-6) + 1]
    products = moments[:, :, None] * moments[:, None, :]
    return {f"{channel}_energy_ev": energy.tolist(),
            f"{channel}_strength": np.add.reduceat(strength, starts).tolist(),
            f"{channel}_gram": np.add.reduceat(products, starts).tolist()}


def _checked_forces(row: Row, system: System, forces, *, oracle: bool):
    """Validate analytic forces in Ha/Bohr after each adapter converts its result."""
    np = importlib.import_module("numpy")
    if forces.shape != (len(system.atomic_numbers), 3) or not np.isfinite(forces).all():
        raise ScientificFailure("Invalid independent analytic force" if oracle else "Invalid analytic force array")
    if row.model["nonzero_force"] and float(np.linalg.norm(forces)) < 1e-8:
        raise ScientificFailure("Independent nonzero-force workload returned all zeros" if oracle
                                else "Nonzero-force workload returned an all-zero force")
    if row.model["method"] == "GHF" and np.max(np.abs(forces.sum(axis=0))) > 1e-8:
        raise ScientificFailure("GHF net force exceeds 1e-8 Ha/Bohr")
    return forces.tolist()


def _checked_rhf_hessian(matrix, natoms):
    import numpy as np

    if matrix.shape != (3 * natoms, 3 * natoms) or not np.isfinite(matrix).all():
        raise ScientificFailure("Invalid RHF Cartesian Hessian")
    if np.max(np.abs(matrix - matrix.T)) > 1e-6:
        raise ScientificFailure("RHF Hessian violates permutation symmetry")
    for axis in range(3):
        if np.max(np.abs(matrix[:, axis::3].sum(axis=1))) > 1e-6:
            raise ScientificFailure(f"RHF Hessian violates translation along {'xyz'[axis]}")
    return matrix.tolist()


def _checked_spin_square(system: System, energy: float, s2: float) -> float:
    if not math.isfinite(s2):
        raise ScientificFailure("Nonfinite spin squared")
    if system.id == "h2_broken" and (s2 <= 0.0 or abs(energy + 0.9577067934055414) > 1e-8):
        raise ScientificFailure("H2 did not reach the pinned broken-symmetry solution")
    if system.id == "o2_triplet" and abs(energy + 147.6339467854502) > 1e-8:
        raise ScientificFailure("O2 did not reach the pinned MINAO triplet")
    return s2


def _selected_state(row, solver, total, coefficients, alpha, beta, *, converged, tol, residual=None):
    import numpy as np

    if not converged:
        raise NotConverged("Selected CI did not converge")
    if coefficients.shape != (len(alpha), len(beta)) or not math.isfinite(total):
        raise ScientificFailure("Invalid selected CI state")
    norm = float(np.linalg.norm(coefficients))
    if not abs(norm - 1) <= 1e-12:
        raise ScientificFailure("Selected CI state is not normalized")
    if residual is not None and not 0 <= residual <= 1e-6:
        raise ScientificFailure("Selected CI residual exceeds 1e-6 Ha")
    controls = {k: getattr(solver, k) for k in (
        "select_cutoff", "ci_coeff_cutoff", "start_tol", "tol_decay_rate", "level_shift",
        "max_space", "max_cycle")}
    controls["tol"] = tol
    if controls != row.model["ci"]:
        raise ScientificFailure("Selected CI controls differ from requested settings")
    observables = {"energy_hartree": float(total), "alpha": alpha.tolist(), "beta": beta.tolist()}
    settings = {"correlation": type(solver).__name__, "ci": controls,
                "dimensions": list(coefficients.shape), "norm": norm, "residual_hartree": residual}
    return observables, settings


def _seed_result(spins, overlap, metadata, basis):
    np = importlib.import_module("numpy")
    # Compare in unit-normalized Cartesian coordinates, preserving Tr(P S).
    scale = np.sqrt(np.diag(overlap))
    density = np.asarray(spins)
    normalized = density * np.outer(scale, scale)
    traces = np.einsum("sij,ji->s", density, overlap)
    if not np.isfinite(normalized).all() or not np.isfinite(traces).all():
        raise ScientificFailure("Nonfinite UHF seed")
    observed = dict(initial_guess="minao", iterations=0, basis=basis, nao=len(scale), breaksym=0)
    return {"observables": {"spin_density": normalized.tolist(), "spin_electrons": traces.tolist()},
            "metadata": {**metadata, "resolved_settings": observed}}


def atv_adapter(row: Row, system: System, participant: Participant, threads: int):
    if not participant.available:
        raise CapabilityUnavailable(participant.unavailable_reason or "Declared native capability unavailable")
    np = importlib.import_module("numpy")
    molpy = importlib.import_module("molpy")
    scf = importlib.import_module("atomiverse.scf")
    threadpoolctl = importlib.import_module("threadpoolctl")
    prefix = "Cuda" if participant.backend == "cuda" else ""
    name = prefix + ("CPCM" if row.task == "cpcm" else row.model["method"])
    cls = getattr(scf, name, None)
    if cls is None:
        raise BindingMissing(f"Public atomiverse.scf.{name} is absent from the loaded binary")
    correlation_method = row.model.get("correlation")
    post_hf_cls = getattr(scf, prefix + correlation_method, None) if correlation_method else None
    if correlation_method and post_hf_cls is None:
        raise BindingMissing(f"Public atomiverse.scf.{prefix}{correlation_method} is absent from the loaded binary")
    module = importlib.import_module(cls.__module__)
    limits = threadpoolctl.threadpool_limits(limits=threads)
    backend_info = scf.cuda_backend_info() if participant.backend == "cuda" else scf.backend_info()
    meta = _metadata("atomiverse", module, threadpoolctl, threads, backend=participant.backend,
                     backend_info=backend_info, integral_strategy="auto_s8" if participant.backend == "cpu" else "device_dense")
    if participant.backend == "cpu":
        meta.update(git_commit=getattr(module, "__git_commit__", None),
                    git_dirty=getattr(module, "__git_dirty__", None))
    if "ri" in row.model:
        meta["actual_engine_config"].update(integral_strategy="RI-" + row.model["ri"],
                                            aux_basis=row.model["aux_basis"])
    meta["requested_model"] = row.model
    meta["comparison_class"] = "matched_accuracy"
    meta["resource_mismatch"] = _thread_mismatch(meta["threadpools"], threads) or (
        participant.backend == "cpu" and backend_info.get("openmp_threads") != threads)
    if participant.backend == "cuda" and row.model["method"] == "GHF":
        raise BindingMissing("CUDA GHF is not a public implemented engine")

    def run():
        _ = limits  # Keep the configured runtime controller alive for every call.
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        xyz = np.asarray(system.positions_angstrom, dtype=np.float64)
        for index, key in enumerate(["x", "y", "z"]):
            atoms.insert(key, xyz[:, index].copy())
        atoms.insert("atomic_number", np.asarray(system.atomic_numbers, dtype=np.uint32))
        # Mass is input completeness only; it does not enter molecular HF.
        masses = {1: 1.008, 2: 4.003, 6: 12.011, 8: 15.999, 9: 18.998, 10: 20.180, 11: 22.990,
                  12: 24.305, 13: 26.982, 14: 28.085, 15: 30.974, 16: 32.06, 17: 35.45, 18: 39.948, 30: 65.38}
        atoms.insert("mass", np.asarray([masses[z] for z in system.atomic_numbers], dtype=np.float64))
        if row.task == "counterpoise":
            atoms.insert("group_mask", np.repeat(np.array([1, 2], dtype=np.uint64), len(xyz) // 2))
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(max(40.0, float(np.ptp(xyz, axis=0).max()) + 24.0))
        ne = sum(system.atomic_numbers) - system.charge
        kwargs = dict(basis=row.model["basis"], tol=row.model["conv_tol"], max_iter=row.model["max_cycle"])
        if kwargs["basis"] == "def2-TZVPPD" and row.model["cartesian"]:
            kwargs["basis"] = "def2-TZVPPD-Cartesian"
        method = row.model["method"]
        if method == "GHF":
            kwargs.update(n_electrons=ne, spin_rotation=row.model["spin_rotation"])
        else:
            kwargs["charge"] = system.charge
            if method in {"UHF", "ROHF"}:
                kwargs.update(n_alpha=(ne + system.spin) // 2, n_beta=(ne - system.spin) // 2)
        if row.model.get("x2c"):
            kwargs["x2c"] = True
        if row.task == "cpcm":
            kwargs.update(eps=row.model["eps"], radii_scale=row.model["radii_scale"])
        solver = cls(**kwargs)
        correlation = None
        try:
            if participant.backend == "cpu" and row.task != "cpcm":
                solver.max_memory_mb = participant.options["max_memory_mb"]
                solver.init_guess = row.model["init_guess"]
                if "level_shift" in row.model:
                    solver.level_shift = row.model["level_shift"]
                for field in ["damping", "conv_tol_grad", "diis_space", "diis_start_cycle"]:
                    setattr(solver, field, row.model[field])
            if row.task == "counterpoise":
                solver.set_threads(threads)
                solver.conv_tol_dm = row.model["conv_tol_dm"]
                result = scf.Counterpoise().run(frame, solver)
                observed = {key: getattr(solver, key) for key in (
                    "basis", "charge", "max_memory_mb", "init_guess", "conv_tol_grad", "conv_tol_dm",
                    "damping", "level_shift", "diis_space", "diis_start_cycle",
                )}
                observed.update(method=type(solver).__name__, conv_tol=solver.tol, max_cycle=solver.max_iter,
                                iterations=result.iterations, converged=solver.converged())
                return {"observables": {c.observable: getattr(result, c.observable) for c in row.checks},
                        "metadata": {**meta, "resolved_settings": observed}}
            if row.task == "initial_density":
                a, b, overlap = solver.initial_density(frame, with_overlap=True)
                return _seed_result((a, b), overlap, meta, solver.basis)
            if row.task == "hessian" and correlation_method == "MP2":
                correlation = post_hf_cls(solver)
                solver.set_threads(threads)
                h = np.asarray(scf.MP2Hessian(correlation).run(frame))
                if (h.shape != (xyz.size, xyz.size) or not np.isfinite(h).all()
                        or not np.array_equal(h, h.T)):
                    raise ScientificFailure("Invalid MP2 Hessian")
                for axis, key in enumerate("xyz"):
                    if not np.array_equal(frame["atoms"][key], xyz[:, axis]):
                        raise ScientificFailure("Hessian displaced the input geometry")
                observed = dict(row.model, iterations=int(solver.iterations()), converged=solver.converged())
                return {"observables": {"hessian": (h * BOHR_IN_ANGSTROM**2 / HARTREE_IN_EV).tolist()},
                        "metadata": {**meta, "resolved_settings": observed}}
            if correlation_method == "NEVPT2":
                correlation = post_hf_cls(solver)
                result = correlation.run(frame, row.model["ncas"], row.model["nelecas"])
                if not result.converged:
                    raise NotConverged("CASSCF orbital optimization failed")
            elif correlation_method == "CASSCF":
                ncas, nelecas = row.model["ncas"], row.model["nelecas"]
                options = {key: row.model[key] for key in ("orb_tol", "max_macro", "weights") if key in row.model}
                correlation = post_hf_cls(solver, ncas, nelecas, **options)
                if row.task == "forces":
                    values = np.asarray(correlation.forces(frame)) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
                    observed = dict(rhf_iterations=int(solver.iterations()), rhf_converged=solver.converged(),
                                    macroiterations="not_exposed")
                    return {"observables": {"energy_hartree": float(frame.meta["energy"]) / HARTREE_IN_EV,
                                            "forces_hartree_per_bohr": _checked_forces(row, system, values, oracle=False)},
                            "metadata": {**meta, "resolved_settings": observed}}
                result = correlation.run(frame)
                if not result.converged or not 1 <= result.iterations <= row.model["max_macro"]:
                    raise NotConverged("CASSCF did not converge within its macroiteration budget")
                if (result.ncas, result.nelecas, result.ncore) != (ncas, nelecas, (ne - nelecas) // 2):
                    raise ScientificFailure("CASSCF returned a different active space")
            elif correlation_method == "CCSD":
                correlation = post_hf_cls(solver, **row.model["ccsd"])
                result = correlation.ccsd_t(frame) if row.model.get("triples") else correlation.run(frame)
                if not result.converged or not correlation.converged():
                    raise NotConverged("CCSD amplitudes did not converge")
            elif correlation_method in ("FCI", "SelectedCI"):
                correlation = post_hf_cls(solver, **row.model.get("ci", {}))
                result = correlation.run(frame)
            elif correlation_method == "CC2":
                correlation = post_hf_cls(solver, **row.model["cc2"])
                result = correlation.run(frame)
            elif post_hf_cls is not None:
                if "ri" in row.model:
                    solver.ri = row.model["ri"]
                    solver.aux_basis = row.model["aux_basis"]
                    if solver.ri != row.model["ri"] or solver.aux_basis != row.model["aux_basis"]:
                        raise ScientificFailure("RHF fitting settings disagree with the requested model")
                correlation = post_hf_cls(solver, frozen=row.model["frozen"])
                result = correlation.run(frame)
                frozen = correlation.frozen if correlation_method == "UCCSD" else result.frozen
                if frozen != row.model["frozen"] or getattr(result, "ri", False) != ("ri" in row.model):
                    raise ScientificFailure(f"Native {correlation_method} returned unexpected frozen-core or RI settings")
            elif row.task == "hessian":
                solver.set_threads(threads)
                h = getattr(scf, prefix + "RHFHessian")(solver).run(frame)
            elif row.task == "polarizability":
                alpha = solver.polarizability(frame)
                if alpha.shape != (3, 3) or not np.isfinite(alpha).all() or np.max(np.abs(alpha-alpha.T)) > 1e-10:
                    raise ScientificFailure("Invalid static dipole tensor")
            elif row.task == "forces":
                force_ev_a = np.asarray(solver.forces(frame), dtype=np.float64).copy()
                from_frame = np.column_stack([np.asarray(frame["atoms"][k]) for k in ["fx", "fy", "fz"]])
                if not np.allclose(force_ev_a, from_frame, rtol=0, atol=1e-8):
                    raise ScientificFailure("Frame force columns disagree with the public forces() result")
            else:
                solver.run(frame)
            if participant.backend == "cuda":
                if not solver.last_scf_on_device():
                    raise ScientificFailure("CUDA HF reported a CPU SCF fallback")
                if row.task == "forces" and not solver.last_force_on_device():
                    raise ScientificFailure("CUDA force workload reported a CPU force fallback")
            hf_energy = float(solver.energy())
            if row.task == "initial_energy":
                if solver.iterations() != 1 or not np.isfinite(hf_energy):
                    raise ScientificFailure("Expected one finite UHF input-density energy")
            elif not solver.converged() or not np.isfinite(hf_energy):
                raise NotConverged(f"{name} did not return a finite converged SCF")
            # Full CI and NEVPT2 leave the reference energy on the Frame.
            if correlation_method == "CASSCF":
                energy = float(result.e_casscf)
            else:
                energy = hf_energy if correlation_method in (None, "FCI", "NEVPT2") else float(result.e_tot)
            frame_energy = float(frame.meta["energy"])
            if not np.isfinite(frame_energy) or abs(frame_energy / HARTREE_IN_EV - energy) > 1e-10:
                raise ScientificFailure("Frame energy does not match the solver Hartree total")
            observables = {"energy_hartree": energy}
            if row.task == "polarizability":
                directions = np.asarray(row.model["directions"])
                directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
                observables["dipole_response"] = (directions @ alpha.T).tolist()
            if row.task == "spin_square":
                observables["spin_square"] = _checked_spin_square(system, energy, solver.spin_square())
            if correlation_method == "CASSCF":
                observables = _correlation_totals(hf_energy, energy, result.e_corr, accounting_atol=1e-12)
                if "weights" in row.model:
                    observables["root_energies_hartree"] = result.root_energies
            elif correlation_method == "NEVPT2":
                observables = _correlation_observables(
                    hf_energy, result.e_nevpt2, result.e_nevpt2 - hf_energy,
                    casscf_correlation_hartree=result.e_casscf - hf_energy,
                    pt2_hartree=result.e_corr)
            elif correlation_method == "CCSD":
                observables = _correlation_totals(hf_energy, energy, result.e_corr)
                if row.model.get("triples"):
                    observables["triples_hartree"] = result.e_t
            elif correlation_method == "UCCSD":
                if not result.converged or not 0 <= correlation.residual_max <= correlation.residual_l2 < 1e-10:
                    raise NotConverged("Native UCCSD failed the returned-amplitude check")
                observables = _correlation_totals(hf_energy, result.e_tot, result.e_corr)
                observables.update(residual_l2=correlation.residual_l2, residual_max=correlation.residual_max)
            elif correlation_method == "CC2":
                if not result.converged or not correlation.converged():
                    raise NotConverged("Native CC2 amplitudes did not converge")
                observables = _correlation_totals(hf_energy, result.e_tot, result.e_corr)
            elif correlation_method == "FCI":
                observables = _correlation_totals(hf_energy, result.e_fci, result.e_corr)
            elif row.task == "cis":
                count = row.model["n_states"]
                tda = scf.TDA(solver)
                for channel in scf.ExcitationChannel:
                    spectrum = tda.run(count, channel)
                    observables.update(_cis_observables(
                        channel.name, count, spectrum.energy_ev, spectrum.oscillator_strength,
                        spectrum.transition_dipole_au))
            elif row.task == "stability":
                from benchmarks.scf.bench_rhf_stability import atomiverse_stability
                observables.update(atomiverse_stability(solver))
            elif correlation_method == "SelectedCI":
                _correlation_totals(hf_energy, energy, result.e_corr)
                observables, selected = _selected_state(
                    row, correlation, energy, result.coefficients, result.alpha, result.beta,
                    converged=result.converged, tol=correlation.tol, residual=result.residual)
                selected.update(macrocycles=result.macrocycles, matvecs=result.matvecs,
                                max_strings=correlation.max_strings)
            elif correlation_method == "MP2":
                observables = _correlation_observables(
                    hf_energy, result.e_tot, result.e_corr,
                    opposite_spin_energy_hartree=result.e_corr_os, same_spin_energy_hartree=result.e_corr_ss)
            elif correlation_method == "MP3":
                observables = _correlation_observables(
                    hf_energy, result.e_tot, result.e_corr,
                    second_order_energy_hartree=result.e_corr_mp2, third_order_energy_hartree=result.e_corr_mp3)
            if row.task == "hessian":
                observables["hessian"] = _checked_rhf_hessian(h * BOHR_IN_ANGSTROM**2 / HARTREE_IN_EV, len(xyz))
            if row.task == "forces":
                forces = force_ev_a * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
                observables["forces_hartree_per_bohr"] = _checked_forces(row, system, forces, oracle=False)
            if row.model["neel"]:
                if not hasattr(solver, "spin_density_block"):
                    raise BindingMissing("GHF spin_density_block is required to certify noncollinearity")
                norm = float(np.linalg.norm(np.asarray(solver.spin_density_block("alpha", "beta"))))
                if not np.isfinite(norm) or norm <= 0.1:
                    raise ScientificFailure("H3 GHF remained in the collinear saddle")
                observables["spin_mixing_norm"] = norm
            if row.task == "cpcm":
                dg = float(solver.e_solvent())
                if not np.isfinite(dg) or dg >= 0:
                    raise ScientificFailure("Expected stabilizing water solvation")
                observables.update(solvent_hartree=dg, solvent_hartree_per_water=dg / system.atomic_numbers.count(8))
                observed = dict(iterations=int(solver.iterations()), converged=True,
                                solver_type=type(solver).__name__, cavity="hard burial",
                                conv_tol_grad=math.sqrt(kwargs["tol"]), **kwargs)
                return {"observables": observables, "metadata": {**meta, "resolved_settings": observed}}
            observed = dict(iterations=int(solver.iterations()), converged=bool(solver.converged()),
                            initial_guess=row.model["init_guess"], spin_rotation=row.model["spin_rotation"],
                            solver_type=type(solver).__name__, energy_only=row.task == "energy",
                            tol=float(solver.tol), max_iter=int(solver.max_iter),
                            basis=solver.basis, charge=solver.charge, final_residuals="not_exposed")
            if row.model.get("x2c"):
                observed.update(x2c=solver.x2c, xuncontract=False)
            if correlation_method == "CASSCF":
                observed.update(correlation="CASSCF", ncore=result.ncore, ncas=result.ncas, nelecas=result.nelecas,
                                macroiterations=result.iterations, orb_tol=row.model["orb_tol"])
            elif correlation_method == "NEVPT2":
                observed.update(correlation="NEVPT2", ncas=result.ncas, nelecas=result.nelecas,
                                ncore=result.ncore, nvirt=result.nvirt, orbital_tol=max(solver.tol, 1e-8),
                                casscf_energy_tol=solver.tol, active_density_tol=3 * max(solver.tol, 1e-8))
            elif correlation_method == "CCSD":
                observed.update(correlation="CCSD", frozen=correlation.frozen, amplitude_iterations=result.iterations,
                                diis=correlation.diis, amplitude_max_iter=correlation.max_iter,
                                amplitude_max_abs_tol=correlation.tol)
            elif correlation_method == "FCI":
                observed.update(correlation="FCI", frozen=0)
            elif correlation_method == "CC2":
                observed.update(correlation="CC2", cc2_iterations=result.iterations,
                                cc2_diis=correlation.diis, cc2_tol=correlation.tol,
                                cc2_max_iter=correlation.max_iter)
            elif correlation_method == "SelectedCI":
                observed.update(selected)
            elif correlation is not None:
                observed.update(correlation=type(correlation).__name__, frozen=frozen,
                                ri=bool(getattr(result, "ri", False)))
            if participant.backend == "cpu":
                observed.update({key: getattr(solver, key) for key in ["max_memory_mb", "init_guess", "damping", "conv_tol_grad", "diis_space", "diis_start_cycle"]})
                if "level_shift" in row.model:
                    observed["level_shift"] = solver.level_shift
                observed["density_criterion"] = "not_exposed"
            else:
                tol = observed["tol"]
                orbital_limit = 1e-11 if row.task == "polarizability" else math.sqrt(tol)
                if method == "RHF" and row.model["basis"] == "def2-TZVPPD":
                    orbital_limit = min(orbital_limit, _TZVPPD_COMMUTATOR_LIMIT)
                observed.update(
                    initial_guess="hcore" if method == "RHF" else "minao",
                    initial_guess_observability="documented native policy for declared H/O systems; no public guess getter",
                    level_shift=float(solver.level_shift),
                    density_residual_tol=tol, abs_delta_energy_hartree_tol=tol, orbital_residual_tol=orbital_limit,
                    criterion_observability="native CUDA convergence contract; final residual values not exposed",
                    conv_tol_grad="not_exposed; requested CPU control not applied",
                    damping="not_exposed", diis_space="not_exposed", diis_start_cycle="not_exposed",
                    last_scf_on_device=bool(solver.last_scf_on_device()),
                    last_force_on_device=bool(solver.last_force_on_device()) if row.task == "forces" else "not_requested")
            return {"observables": observables, "metadata": {**meta, "resolved_settings": observed}}
        finally:
            del correlation, solver, frame
            if participant.backend == "cuda" and hasattr(scf, "cuda_synchronize"):
                scf.cuda_synchronize()
    return run


def field_derivatives(records, step):
    """Richardson response and step sensitivity for each independent direction."""
    import numpy as np

    mu = np.asarray([record["dipole"] for record in records]).reshape(-1, 4, 3)
    coarse = (mu[:, 0] - mu[:, 1]) / (2 * step)
    fine = (mu[:, 2] - mu[:, 3]) / step
    return (4 * fine - coarse) / 3, float(np.max(np.abs(fine - coarse)))


def pyscf_adapter(row: Row, system: System, participant: Participant, threads: int):
    if row.task == "counterpoise":
        n = len(system.positions_angstrom)
        if not n or n % 6 or system.atomic_numbers != [8, 1, 1] * (n // 3):
            raise ValueError("Counterpoise benchmark requires an even number of waters in OHH order")
    np = importlib.import_module("numpy")
    pyscf = importlib.import_module("pyscf")
    gto = importlib.import_module("pyscf.gto")
    threadpoolctl = importlib.import_module("threadpoolctl")
    gpu = participant.backend == "cuda"
    engine_scf = importlib.import_module("gpu4pyscf.scf" if gpu else "pyscf.scf")
    cls = getattr(engine_scf, row.model["method"], None)
    if cls is None:
        raise BindingMissing(f"{participant.engine} public {row.model['method']} is not implemented")
    correlation_method = row.model.get("correlation")
    ri = row.model.get("ri")
    open_shell = row.model["method"] in {"UHF", "ROHF"}
    mp2 = None
    if correlation_method == "MP2":
        if open_shell:
            mp2 = importlib.import_module("pyscf.mp")
        else:
            mp2 = importlib.import_module("pyscf.mp.dfmp2" if ri else "pyscf.mp.mp2")
    cc2 = importlib.import_module("pyscf.cc.rccsd") if correlation_method == "CC2" else None
    uccsd = importlib.import_module("pyscf.cc.uccsd") if correlation_method == "UCCSD" else None
    tdscf = importlib.import_module("pyscf.tdscf") if row.task == "cis" else None
    mp3 = importlib.import_module("tools.pyscf_oracle.mp3") if correlation_method == "MP3" else None
    cc = importlib.import_module("pyscf.cc") if correlation_method == "CCSD" else None
    spin1 = importlib.import_module("pyscf.fci.direct_spin1") if correlation_method == "CASSCF" and "weights" in row.model else None
    fci = importlib.import_module("pyscf.fci") if correlation_method == "FCI" else None
    mcscf = importlib.import_module("pyscf.mcscf") if correlation_method in ("CASSCF", "NEVPT2") else None
    sci = importlib.import_module("pyscf.fci.selected_ci") if correlation_method == "SelectedCI" else None
    if sci is not None:
        ao2mo = importlib.import_module("pyscf.ao2mo")
    if mp3 is not None and (gpu or row.model["frozen"] != 0):
        raise CapabilityUnavailable("The PySCF and NumPy MP3 oracle requires all-electron CPU RHF")
    if row.task == "cpcm":
        importlib.import_module("pyscf.solvent")
    cp = importlib.import_module("cupy") if gpu else None
    if cp is not None:
        cp.cuda.runtime.getDeviceCount()
        cp.cuda.Device().synchronize()
    limits = threadpoolctl.threadpool_limits(limits=threads)
    pyscf.lib.num_threads(threads)
    meta = _metadata(participant.engine, engine_scf, threadpoolctl, threads,
                     backend=participant.backend, pyscf_version=pyscf.__version__,
                     pyscf_num_threads=pyscf.lib.num_threads())
    meta["requested_model"] = row.model
    meta["comparison_class"] = "matched_accuracy"
    meta["entrypoint_path"] = getattr(engine_scf, "__file__", None)
    mrpt = importlib.import_module("pyscf.mrpt") if correlation_method == "NEVPT2" else None
    post_hf = mp2 or mp3 or cc or fci or cc2 or uccsd or sci or mrpt or mcscf
    if post_hf is not None:
        path = Path(post_hf.__file__).resolve()
        meta["binaries_sha256"][str(path)] = file_hash(path)
    # Include the integral/JK shared objects, not just the Python module path.
    for file in _shared_libraries(Path(pyscf.__file__).resolve().parent / "lib"):
        meta["binaries_sha256"][str(file)] = file_hash(file)
    if gpu:
        gpu_package = importlib.import_module("gpu4pyscf")
        for file in _shared_libraries(Path(gpu_package.__file__).resolve().parent, recursive=True):
            meta["binaries_sha256"][str(file)] = file_hash(file)
    primary = next((path for path in meta["binaries_sha256"] if ("libgvhf" if gpu else "libcgto") in path), None)
    meta["binary_path"] = primary
    meta["binary_sha256"] = meta["binaries_sha256"].get(primary)
    meta["resource_mismatch"] = _thread_mismatch(meta["threadpools"], threads) or pyscf.lib.num_threads() != threads
    if cp is not None:
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        device_name = properties["name"]
        if isinstance(device_name, bytes):
            device_name = device_name.decode()
        meta["actual_engine_config"]["cuda"] = dict(
            device=int(cp.cuda.runtime.getDevice()), name=device_name,
            runtime_version=int(cp.cuda.runtime.runtimeGetVersion()),
            driver_version=int(cp.cuda.runtime.driverGetVersion()),
            total_memory_bytes=int(properties["totalGlobalMem"]))

    def run():
        _ = limits
        if row.task == "counterpoise":
            from tools.pyscf_oracle.pin_counterpoise import calculate
            pin = calculate(system.positions_angstrom, row.model["conv_tol"],
                            row.model["conv_tol_grad"], row.model["max_cycle"])
            cycles = [leg["iterations"] for leg in pin["legs"].values()]
            observed = dict(pin["settings"], iterations=cycles,
                            converged=all(leg["converged"] for leg in pin["legs"].values()))
            return {"observables": pin["hartree"], "metadata": {**meta, "resolved_settings": observed}}
        if row.task == "hessian" and correlation_method == "MP2":
            from benchmarks.scf.bench_mp2_hessian import pyscf_hessian
            result = pyscf_hessian(system, row.model)
            observed = dict(row.model, iterations=result["iterations"], converged=result["converged"])
            return {"observables": {"hessian": result["hessian"]},
                    "metadata": {**meta, "resolved_settings": observed}}
        mol = gto.M(atom=list(zip(system.atomic_numbers, system.positions_angstrom)), basis=row.model["basis"],
                    charge=system.charge, spin=system.spin, unit="Angstrom", cart=row.model["cartesian"], verbose=0)
        mf = cls(mol)
        if row.model.get("x2c"):
            mf = mf.x2c1e()
            mf.with_x2c.xuncontract = False
            mf.chkfile = None
        if row.task == "cpcm":
            mf = mf.PCM()
            mf.with_solvent.method = "C-PCM"
            mf.with_solvent.eps = row.model["eps"]
            mf.with_solvent.vdw_scale = row.model["radii_scale"]
            mf.with_solvent.lebedev_order = row.model["lebedev_order"]
            mf.chkfile = None
        if ri:
            mf = mf.density_fit(auxbasis=row.model["aux_basis"], only_dfj=ri == "J")
        if gpu and not type(mf).__module__.startswith("gpu4pyscf"):
            raise ScientificFailure("GPU oracle returned a non-GPU solver")
        mf.conv_tol = row.model["conv_tol"]
        mf.conv_tol_grad = row.model["conv_tol_grad"]
        mf.max_cycle = row.model["max_cycle"]
        mf.diis_space = row.model["diis_space"]
        mf.diis_start_cycle = row.model["diis_start_cycle"]
        mf.damp = row.model["damping"]
        if "level_shift" in row.model:
            mf.level_shift = row.model["level_shift"]
            mf.chkfile = None
        mf.init_guess = "1e" if row.model["init_guess"] == "hcore" else "minao"
        oracle_controls = ("init_guess_breaksym", "direct_scf_tol", "max_memory")
        for field in oracle_controls:
            if field in row.model:
                setattr(mf, field, row.model[field])
        if system.id == "h2_broken":
            mf.init_guess_breaksym = "mix"
        correlation = None
        if correlation_method is not None or tdscf is not None or row.task in {"stability", "hessian"} or row.capability == "hf.damping":
            mf.chkfile = None
        try:
            dm0 = None
            if row.task in {"initial_energy", "initial_density"}:
                mf.max_cycle = 0
                mf.chkfile = None
                dm0 = (mf.init_guess_by_1e(breaksym=0) if mf.init_guess == "1e"
                       else mf.init_guess_by_minao(breaksym=0))
                if row.task == "initial_density":
                    return _seed_result(dm0, mf.get_ovlp(), meta, mol.basis)
            if row.model["neel"]:
                # Canonical localized Neel input, not an alternative GHF solver:
                # one up moment per H AO, rotated by theta_mu=2*pi*mu/3.
                n = mol.nao_nr()
                if n != 3 or sum(system.atomic_numbers) - system.charge != 3:
                    raise ScientificFailure("Localized H3 seed requires three STO-3G H AOs")
                dm0 = np.zeros((2*n, 2*n))
                for mu in range(n):
                    c = math.cos(row.model["spin_rotation"] * mu / 2)
                    s = math.sin(row.model["spin_rotation"] * mu / 2)
                    dm0[mu, mu], dm0[n+mu, n+mu] = c*c, s*s
                    dm0[mu, n+mu] = dm0[n+mu, mu] = c*s
                if cp is not None:
                    dm0 = cp.asarray(dm0)
            driver = row.model.get("pyscf_diis_driver")
            if driver:
                from functools import partial
                from types import SimpleNamespace

                import scipy.linalg
                from pyscf.lib import diis

                # Only DIIS.extrapolate uses this module binding. Leave orbital
                # and overlap diagonalization on SciPy's standard drivers.
                solver = SimpleNamespace(eigh=partial(scipy.linalg.eigh, driver=driver))
                with pyscf.lib.temporary_env(diis, scipy=SimpleNamespace(linalg=solver)):
                    energy = float(mf.kernel(dm0=dm0))
            else:
                energy = float(mf.kernel(dm0=dm0))
            if row.task == "initial_energy":
                if not np.isfinite(energy):
                    raise ScientificFailure("Nonfinite PySCF input-density energy")
            elif not mf.converged or not np.isfinite(energy):
                raise NotConverged(f"{participant.engine} {row.model['method']} failed to converge")
            observables = {"energy_hartree": energy}
            if row.task == "hessian":
                from pyscf import hessian
                mf.conv_tol_cpscf = row.model["conv_tol_cpscf"]
                raw = hessian.RHF(mf).kernel()
                h = raw.transpose(0, 2, 1, 3).reshape(3 * mol.natm, -1)
                observables["hessian"] = _checked_rhf_hessian(h, mol.natm)
            if row.task == "polarizability":
                from tools.pyscf_oracle.pin_rhf_polarizability import field_records

                step = row.model["step"]
                records = field_records(mf, row.model["directions"], step)
                response, sensitivity = field_derivatives(records, step)
                observables["dipole_response"] = response.tolist()
            if row.task == "spin_square":
                observables["spin_square"] = _checked_spin_square(system, energy, float(mf.spin_square()[0]))
            if mrpt is not None:
                mc = mcscf.CASSCF(mf, row.model["ncas"], row.model["nelecas"])
                mc.conv_tol = row.model["conv_tol"]
                mc.conv_tol_grad = max(mf.conv_tol, 1e-8)
                mc.fcisolver.conv_tol = 1e-14
                mc.max_cycle_macro = 50
                mc.chkfile = None
                macros = []
                mc.callback = lambda env: macros.append(env["imacro"])
                mc.kernel()
                if not mc.converged:
                    raise NotConverged("PySCF CASSCF orbital optimization failed")
                correlation = mrpt.NEVPT(mc)
                # Follow NEVPT.kernel's single-root canonicalization, fixing
                # the free orientation of degenerate core/virtual orbitals
                # before PySCF constructs its spatial projectors.
                mo, ci, eps = correlation.canonicalize(
                    correlation.mo_coeff, ci=correlation.load_ci(), cas_natorb=True)
                for start, stop in ((0, mc.ncore), (mc.ncore + mc.ncas, len(eps))):
                    while start < stop:
                        end = start + 1
                        while end < stop and eps[end] - eps[start] <= 1e-10:
                            end += 1
                        for k in range(start, end - 1):
                            block = mo[:, k:end]
                            norms = np.linalg.norm(block, axis=1)
                            pivot = np.argmax(norms >= 0.5 * norms.max())
                            rotation, _ = np.linalg.qr(block[pivot, :, None], mode="complete")
                            block[:] = block @ rotation
                        start = end
                correlation.mo_coeff, correlation.ci, correlation.mo_energy = mo, ci, eps
                correlation.canonicalized = True
                pt2 = correlation.kernel()
                if not correlation.converged:
                    raise NotConverged("PySCF NEVPT2 failed")
                total = mc.e_tot + pt2
                observables = _correlation_observables(
                    energy, total, total - energy,
                    casscf_correlation_hartree=mc.e_tot - energy, pt2_hartree=pt2)
            elif mcscf is not None:
                correlation = mcscf.CASSCF(mf, row.model["ncas"], row.model["nelecas"])
                correlation.conv_tol = row.model["conv_tol"]
                correlation.conv_tol_grad = row.model["orb_tol"]
                correlation.max_cycle_macro = row.model["max_macro"]
                if row.task == "forces":
                    correlation.max_cycle_micro = 1
                    correlation.ah_conv_tol = 1e-15
                    correlation.ah_lindep = 1e-24
                    correlation.ah_start_tol = 1e-10
                    correlation.fcisolver.conv_tol = 1e-16
                if spin1 is not None:
                    correlation.fcisolver = spin1.FCI(mol)
                    correlation.fcisolver.conv_tol = 1e-13
                    correlation.fcisolver.conv_tol_residual = 1e-11
                    correlation.fcisolver.lindep = 1e-24
                    correlation.ah_lindep = 1e-24
                    correlation.ah_conv_tol = 1e-22
                    correlation.state_average_(row.model["weights"])
                macroiterations = 0

                def record_macro(env):
                    nonlocal macroiterations
                    macroiterations = env["imacro"]

                correlation.callback = record_macro
                total = float(correlation.kernel()[0])
                if not correlation.converged:
                    raise NotConverged("PySCF CASSCF failed to converge")
                observables = _correlation_totals(energy, total, total - energy)
                if spin1 is not None:
                    if not np.all(correlation.fcisolver.converged):
                        raise NotConverged("PySCF state-averaged CI failed to converge")
                    observables["root_energies_hartree"] = list(correlation.e_states)
            elif cc is not None:
                controls = row.model["ccsd"]
                if mol.nao == mol.nelec[0]:
                    # No virtual orbitals means no excitation amplitudes.
                    observables = _correlation_totals(energy, energy, 0.0)
                else:
                    correlation = cc.CCSD(mf, frozen=controls.get("frozen", 0))
                    correlation.diis = controls["diis"]
                    correlation.max_cycle = controls["max_iter"]
                    correlation.conv_tol = correlation.conv_tol_normt = controls["tol"]
                    correlation.kernel()
                    if not correlation.converged:
                        raise NotConverged("PySCF CCSD amplitudes did not converge")
                    if row.model.get("triples"):
                        increment = float(correlation.ccsd_t())
                        observables = _correlation_totals(energy, correlation.e_tot + increment,
                                                          correlation.e_corr + increment)
                        observables["triples_hartree"] = increment
                    else:
                        observables = _correlation_totals(energy, correlation.e_tot, correlation.e_corr)
            elif uccsd is not None:
                correlation = uccsd.UCCSD(mf, frozen=row.model["frozen"])
                correlation.conv_tol = 1e-12
                correlation.conv_tol_normt = 1e-10
                correlation.max_cycle = 100
                eris = correlation.ao2mo()
                corr, t1, t2 = correlation.kernel(eris=eris)
                delta = correlation.amplitudes_to_vector(*correlation.update_amps(t1, t2, eris))
                delta -= correlation.amplitudes_to_vector(t1, t2)
                norm = float(np.linalg.norm(delta))
                if not correlation.converged or not norm < 1e-10:
                    raise NotConverged("PySCF UCCSD failed the returned-amplitude check")
                observables = _correlation_totals(energy, correlation.e_tot, corr)
                observables.update(residual_l2=norm, residual_max=float(np.max(np.abs(delta))))
            elif cc2 is not None:
                controls = row.model["cc2"]
                correlation = cc2.RCCSD(mf)
                correlation.cc2 = True
                correlation.diis = controls["diis"]
                correlation.diis_space = 8
                correlation.conv_tol = correlation.conv_tol_normt = controls["tol"]
                correlation.max_cycle = controls["max_iter"]
                corr, _, _ = correlation.kernel()
                if not correlation.converged:
                    raise NotConverged("PySCF CC2 amplitudes did not converge")
                observables = _correlation_totals(energy, correlation.e_tot, corr)
            elif fci is not None:
                # Without molecular symmetry, singlet=False selects direct_spin1.
                correlation = fci.FCI(mf, singlet=False)
                shape = tuple(math.comb(mol.nao, n) for n in mol.nelec)
                correlation.pspace_size = math.prod(shape)
                correlation.conv_tol = 1e-12
                correlation.conv_tol_residual = 1e-11
                total, ci = correlation.kernel()
                if not correlation.converged or ci.shape != shape:
                    raise ScientificFailure("PySCF FCI failed to converge in the complete sector")
                observables = _correlation_totals(energy, total, total - energy)
            elif tdscf is not None:
                count = row.model["n_states"]
                for channel in ("singlet", "triplet"):
                    td = tdscf.TDA(mf)
                    td.singlet = channel == "singlet"
                    td.nstates = count
                    td.conv_tol = row.model["td_conv_tol"]
                    td.max_cycle = row.model["td_max_cycle"]
                    td.kernel()
                    if len(td.converged) != count or not all(td.converged):
                        raise NotConverged(f"PySCF {channel} CIS roots did not converge")
                    observables.update(_cis_observables(
                        channel, count, td.e * HARTREE_IN_EV, td.oscillator_strength(),
                        td.transition_dipole()))
            elif sci is not None:
                c = mf.mo_coeff
                n = c.shape[1]
                h = c.T @ mf.get_hcore() @ c
                g = ao2mo.restore(1, ao2mo.kernel(mol, c), n)
                correlation = sci.SelectedCI(mol)
                for key, value in row.model["ci"].items():
                    setattr(correlation, "conv_tol" if key == "tol" else key, value)
                total, vector = correlation.kernel(h, g, n, mol.nelec, ecore=mol.energy_nuc(), nroots=1)
                # davidson1 checks sqrt(conv_tol) on the final residual.
                # The pin recomputes it independently outside the timed call.
                observables, selected = _selected_state(
                    row, correlation, total, vector, *vector._strs,
                    converged=correlation.converged, tol=correlation.conv_tol)
            elif mp2 is not None:
                if open_shell:
                    method = mp2.UMP2
                else:
                    method = mp2.DFRMP2 if ri else mp2.MP2
                correlation = method(mf, frozen=row.model["frozen"])
                if row.model["method"] == "ROHF" and hasattr(correlation, "exclude_t1"):
                    # PySCF 2.15 otherwise iterates noncanonical amplitudes.
                    correlation.exclude_t1 = True
                correlation.kernel(with_t2=False)
                observables = _correlation_observables(
                    energy, correlation.e_tot, correlation.e_corr,
                    opposite_spin_energy_hartree=correlation.e_corr_os,
                    same_spin_energy_hartree=correlation.e_corr_ss)
            elif mp3 is not None:
                e2, e3 = mp3.rmp3_corrections(mf)
                observables = _correlation_observables(
                    energy, energy + (e2 + e3), e2 + e3,
                    second_order_energy_hartree=e2, third_order_energy_hartree=e3)
            if row.task == "forces":
                gradient = (correlation if correlation_method == "CASSCF" else mf).nuc_grad_method()
                if gpu and not type(gradient).__module__.startswith("gpu4pyscf"):
                    raise ScientificFailure("GPU oracle gradient falls back to CPU")
                forces = -gradient.kernel()
                del gradient
                if cp is not None:
                    forces = cp.asnumpy(forces)
                forces = np.asarray(forces, dtype=float)
                observables["forces_hartree_per_bohr"] = _checked_forces(row, system, forces, oracle=True)
            if row.model["neel"]:
                dm = mf.make_rdm1()
                if cp is not None:
                    dm = cp.asnumpy(dm)
                norm = float(np.linalg.norm(dm[:mol.nao_nr(), mol.nao_nr():]))
                if norm <= 0.1 or not np.isfinite(norm):
                    raise ScientificFailure("Independent H3 GHF oracle remained collinear")
                observables["spin_mixing_norm"] = norm
            settings = dict(initial_guess=mf.init_guess, damping=float(mf.damp), diis_space=int(mf.diis_space),
                            diis_start_cycle=int(mf.diis_start_cycle), conv_tol=float(mf.conv_tol),
                            conv_tol_grad=float(mf.conv_tol_grad), cartesian=bool(mol.cart), nao=int(mol.nao_nr()),
                            converged=bool(mf.converged), max_cycle=mf.max_cycle, iterations=getattr(mf, "cycles", None),
                            direct_scf=bool(mf.direct_scf), max_memory_MiB=float(mf.max_memory),
                            level_shift=float(mf.level_shift), final_residuals="not_exposed_by_adapter",
                            solver_type=type(mf).__module__ + "." + type(mf).__name__)
            if driver:
                settings["pyscf_diis_driver"] = driver
            for field in oracle_controls:
                if field in row.model:
                    settings[field] = getattr(mf, field)
            if row.task == "polarizability":
                settings["max_step_difference"] = sensitivity
            if row.model.get("x2c"):
                settings.update(x2c=mf.with_x2c is not None, xuncontract=mf.with_x2c.xuncontract)
            if row.task == "cpcm":
                dg = float(mf.with_solvent.e)
                if not np.isfinite(dg) or dg >= 0:
                    raise ScientificFailure("Expected stabilizing PySCF water solvation")
                observables.update(solvent_hartree=dg, solvent_hartree_per_water=dg / system.atomic_numbers.count(8))
                settings.update(cavity="SWIG", tesserae=len(mf.with_solvent.surface["grid_coords"]))
            if mrpt is not None:
                settings.update(correlation="pyscf.mrpt.NEVPT", ncas=mc.ncas, nelecas=sum(mc.nelecas),
                                ncore=mc.ncore, nvirt=mol.nao - mc.ncore - mc.ncas,
                                orbital_tol=mc.conv_tol_grad, macrocycles=max(macros, default=0),
                                casscf_energy_tol=mc.conv_tol, active_density_tol=3 * mc.conv_tol_grad,
                                checkpoint=False)
            elif mcscf is not None:
                settings.update(correlation="pyscf.mcscf.CASSCF", ncore=correlation.ncore,
                                ncas=correlation.ncas, nelecas=sum(correlation.nelecas),
                                macroiterations=macroiterations, orb_tol=correlation.conv_tol_grad,
                                checkpoint=False)
            elif cc is not None:
                settings.update(correlation="pyscf.cc.CCSD", frozen=controls.get("frozen", 0), checkpoint=False)
                if correlation is None:
                    settings.update(amplitude_iterations=0, analytic_empty_virtual_space=True)
                else:
                    settings.update(amplitude_iterations=correlation.cycles, diis=correlation.diis,
                                    amplitude_max_iter=correlation.max_cycle,
                                    amplitude_norm_tol=correlation.conv_tol_normt,
                                    correlation_energy_tol=correlation.conv_tol)
            elif fci is not None:
                settings.update(correlation="pyscf.fci.direct_spin1", frozen=0, checkpoint=False,
                                pspace_size=correlation.pspace_size, sector=mol.nelec)
            elif row.task == "stability":
                from benchmarks.scf.bench_rhf_stability import pyscf_stability
                roots, diagnostics = pyscf_stability(mf, row.model, participant)
                observables.update(roots)
                settings.update(davidson=diagnostics, **participant.options)
            elif cc2 is not None:
                settings.update(correlation="pyscf.cc.rccsd.RCCSD", cc2=correlation.cc2,
                                cc2_iterations=correlation.cycles, cc2_diis=correlation.diis,
                                cc2_diis_space=correlation.diis_space, cc2_tol=correlation.conv_tol,
                                cc2_norm_tol=correlation.conv_tol_normt, cc2_max_iter=correlation.max_cycle,
                                checkpoint=False)
            elif sci is not None:
                settings.update(selected, checkpoint=False)
            elif correlation is not None:
                settings.update(correlation=type(correlation).__module__ + "." + type(correlation).__name__,
                                frozen=correlation.frozen, ri=bool(ri), with_t2=uccsd is not None, checkpoint=False)
                if ri:
                    settings.update(naux=mf.with_df.get_naoaux(), aux_basis=mf.with_df.auxbasis)
            elif mp3 is not None:
                settings.update(correlation=mp3.__name__ + ".rmp3_corrections",
                                frozen=0, ri=False, checkpoint=False)
            if cp is not None:
                cp.cuda.Device().synchronize()
            return {"observables": observables, "metadata": {**meta, "resolved_settings": settings}}
        finally:
            del correlation, mf, mol
            if cp is not None:
                cp.cuda.Device().synchronize()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                cp.cuda.Device().synchronize()
    return run
