"""HF declaration/input contracts. No SCF, subprocesses, network or GPU runtime."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.scf import hf
from benchmarks.scf.bench_ghf import SPEC as GHF
from benchmarks.scf.bench_guess import SPEC as GUESS
from benchmarks.scf.bench_open_shell_mp2 import SPEC as OPEN_SHELL_MP2
from benchmarks.scf.bench_polarizability import SPEC as POLARIZABILITY
from benchmarks.scf.bench_rhf import SPEC as RHF
from benchmarks.scf.bench_rhf_cis import SPEC as RHF_CIS
from benchmarks.scf.bench_ri_mp2 import SPEC as RI_MP2
from benchmarks.scf.bench_rmp2 import SPEC as RMP2
from benchmarks.scf.bench_rohf import SPEC as ROHF
from benchmarks.scf.bench_uhf import SPEC as UHF
from benchmarks.scf.bench_x2c import SPEC as X2C

METHODS = (RHF, UHF, ROHF, GHF)
ROWS = [row for method in METHODS for row in method.rows]
ROOT = Path(__file__).resolve().parents[2]


def participant(row, name):
    return next(p for p in row.participants if p.id == name)


def checks(row):
    return {c.observable: c for c in row.checks}


def test_ri_mp2_water_freezes_only_the_oxygen_core():
    full, frozen = RI_MP2.rows
    assert full.model["frozen"] == 0
    assert frozen.model == {**full.model, "frozen": 1}
    assert frozen.systems == [full.systems[0]]
    assert frozen.systems[0].atomic_numbers == [8, 1, 1]
    assert checks(frozen) == checks(full)
    assert all(c.atol == 1e-8 and c.rtol == 0 for c in frozen.checks)


def test_open_shell_mp2_tight_relative_gate_only_on_uhf_oxygen():
    for row in OPEN_SHELL_MP2.rows:
        absolute = {c.observable: c.atol for c in row.checks if c.rtol == 0}
        assert absolute == {
            "hf_energy_hartree": 1e-8, "energy_hartree": 1e-6, "correlation_energy_hartree": 1e-6,
            "opposite_spin_energy_hartree": 1e-6, "same_spin_energy_hartree": 1e-6,
        }
        relative = {c.observable for c in row.checks if c.atol == 0 and c.rtol == 1e-9}
        assert relative == (set(absolute) if row.id == "ump2.sto3g.energy" else set())


def test_correlation_totals_require_finite_consistent_energies():
    assert hf._correlation_totals(-1, -1.25, -0.25) == {
        "hf_energy_hartree": -1, "energy_hartree": -1.25, "correlation_energy_hartree": -0.25,
    }
    for total in (-1.25 + 2e-10, math.nan, math.inf):
        with pytest.raises(hf.ScientificFailure):
            hf._correlation_totals(-1, total, -0.25)


@pytest.mark.parametrize("components", [
    {"opposite_spin_energy_hartree": -0.2, "same_spin_energy_hartree": -0.05},
    {"second_order_energy_hartree": -0.3, "third_order_energy_hartree": 0.05},
    {"casscf_correlation_hartree": -0.15, "pt2_hartree": -0.10},
])
def test_correlation_observables_require_complete_consistent_components(components):
    values = hf._correlation_observables(-1, -1.25, -0.25, **components)
    assert components.items() <= values.items()
    for invalid in (
        {},
        {next(iter(components)): -0.25},
        dict.fromkeys(components, -0.2),
        dict.fromkeys(components, math.nan),
    ):
        with pytest.raises(hf.ScientificFailure):
            hf._correlation_observables(-1, -1.25, -0.25, **invalid)


def test_shared_library_discovery_covers_linux_and_macos_without_source_files(tmp_path):
    native = ["libcgto.so", "libcint.so.6", "libcgto.dylib"]
    for name in native + ["libcgto.c", "libcgto.so.a"]:
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / "directory.so").mkdir()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "libgvhf.dylib").write_bytes(b"gpu shared library")

    assert hf._shared_libraries(tmp_path) == sorted(tmp_path / name for name in native)
    assert hf._shared_libraries(tmp_path, recursive=True) == sorted(
        [tmp_path / name for name in native] + [nested / "libgvhf.dylib"])


def test_seed_result_preserves_metric_trace_in_normalized_coordinates():
    metric = np.array([[4., 1.], [1., 1.]])
    alpha = np.array([[0.25, 0.1], [0.1, 0.5]])
    result = hf._seed_result((alpha, 2 * alpha), metric, {}, "6-31G")
    assert result["metadata"]["resolved_settings"]["iterations"] == 0
    np.testing.assert_allclose(result["observables"]["spin_electrons"], [1.7, 3.4])
    np.testing.assert_allclose(result["observables"]["spin_density"][0], [[1., 0.2], [0.2, 0.5]])


def test_guess_rows_compare_seeds_and_initial_energies_without_converged_state():
    assert {r.task for r in GUESS.rows} == {"initial_density", "initial_energy"}
    assert {r.model["init_guess"] for r in GUESS.rows} == {"hcore", "minao"}
    for row in GUESS.rows:
        assert row.capability == "hf.guess"
        assert row.model["cartesian"] and row.model["max_cycle"] == 1
        assert row.model["damping"] == 0
        if row.task == "initial_density":
            assert row.model["init_guess"] == "minao"
            assert checks(row)["spin_density"].atol == 1e-9
            assert checks(row)["spin_electrons"].atol == 1e-9
        else:
            assert row.task == "initial_energy"
            assert checks(row)["energy_hartree"].atol == 1e-9
        assert row.reference == "pyscf.cpu"
        assert {p.id for p in row.participants} == {"atv.cpu", "pyscf.cpu"}
        if row.model["init_guess"] == "hcore":
            assert all(system.spin for system in row.systems)


def test_hf_matrix_has_distinct_scientific_rows():
    assert {m.id: len(m.rows) for m in METHODS} == {"rhf": 15, "uhf": 9, "rohf": 4, "ghf": 5}
    assert len({r.id for r in ROWS}) == len(ROWS)
    for method in METHODS:
        assert all(r.id.startswith(method.id + ".") for r in method.rows)
        assert {r.model["method"] for r in method.rows} == {method.id.upper()}
        assert all(r.model["comparison_class"] == "matched_accuracy" for r in method.rows)


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.id)
def test_each_row_names_required_independent_live_reference(row):
    reference = participant(row, row.reference)
    assert (reference.id, reference.engine, reference.backend, reference.role) == (
        "pyscf.cpu", "pyscf", "cpu", "oracle")
    assert reference.required and reference.available
    assert reference.entrypoint == "benchmarks.scf.hf:pyscf_adapter"
    assert all(p.engine != reference.engine for p in row.participants if p.role == "atv")
    assert row.checks and all(c.justification for c in row.checks)
    assert row.cuda_only == (row.capability != "hf.damping")


def test_rhf_damping_controls_allow_fock_mixing_before_diis():
    rows = [r for r in RHF.rows if r.capability == "hf.damping"]
    assert {r.id: r.model["damping"] for r in rows} == {
        "rhf.sto3g.damping.zero": 0.0,
        "rhf.sto3g.damping.nonzero": 0.4,
        "rhf.sto3g.damping.forces.zero": 0.0,
        "rhf.sto3g.damping.forces.nonzero": 0.1,
    }
    for row in rows:
        assert [p.id for p in row.participants] == ["atv.cpu", "pyscf.cpu"]
        assert [s.id for s in row.systems] == ["water", "water_chain16"]
        assert row.model["diis_start_cycle"] == 5
        if ".forces." in row.id:
            assert row.task == "forces"
            assert checks(row)["forces_hartree_per_bohr"].atol <= 1e-6
        assert checks(row)["energy_hartree"].atol <= 1e-8


def test_cpu_hf_has_one_automatic_exact_strategy():
    for method in (RHF, UHF, ROHF, GHF):
        for row in method.rows:
            cpu = [p for p in row.participants if p.engine == "atomiverse" and p.backend == "cpu"]
            assert len(cpu) == 1
            assert cpu[0].id == "atv.cpu" and cpu[0].required and cpu[0].available
            assert cpu[0].options == {"max_memory_mb": 4000.0}
    assert all(not participant(row, "atv.cuda").available for row in GHF.rows)
    forces = [r for r in GHF.rows if r.task == "forces"]
    assert {s.id for r in forces for s in r.systems} == {"h3_triangle", "h2_stretched"}
    assert all(r.capability == "hf.ghf.gradient" for r in forces)


def test_spin_square_checks_broken_branch_and_absolute_error():
    rows = [r for r in UHF.rows if r.task == "spin_square"]
    assert {s.id for r in rows for s in r.systems} == {"h2", "h2_plus", "oh", "o2_triplet", "h2_broken", "oh16"}
    for row in rows:
        assert row.capability == "hf.spin_square"
        assert {p.backend for p in row.participants} == {"cpu"}
        gate = checks(row)["spin_square"]
        assert gate.atol == 1e-9 and gate.rtol == 0
    broken = next(s for r in rows for s in r.systems if s.id == "h2_broken")
    with pytest.raises(hf.ScientificFailure, match="broken-symmetry"):
        hf._checked_spin_square(broken, -0.9108735546, 0.0)


@pytest.mark.parametrize("capability", ["hf.rohf.energy", "hf.rohf.gradient"])
def test_rohf_acceptance_covers_open_shell_cases(capability):
    cases = {
        (row.model["basis"], row.model["cartesian"], system.id)
        for row in ROHF.rows if row.capability == capability
        for system in row.systems if "acceptance" in system.tiers
    }
    assert cases == {
        ("STO-3G", True, "h2_plus"),
        ("STO-3G", True, "o2_triplet"),
        ("def2-SVP", False, "o2_triplet"),
    }


def test_triplet_o2_minao_and_hcore_remain_distinct_rows():
    branches = [r for r in UHF.rows if r.model["basis"] == "STO-3G" and r.task != "spin_square"]
    assert {(r.task, r.model["init_guess"]) for r in branches} == {
        ("energy", "minao"), ("forces", "minao"), ("energy", "hcore"), ("forces", "hcore")}
    for row in branches:
        oxygen = next(s for s in row.systems if s.id == "o2_triplet")
        assert oxygen.atomic_numbers == [8, 8] and (oxygen.charge, oxygen.spin) == (0, 2)
        assert oxygen.positions_angstrom == [[0, 0, 0], [0, 0, 1.2075]]
        assert participant(row, "atv.cuda").available == (row.model["init_guess"] == "minao")
    assert all(not participant(r, "atv.cuda").available for r in UHF.rows
               if r.model["basis"] == "def2-SVP" and r.task != "spin_square")


def test_oh16_matches_archived_high_spin_determinant_controls():
    row = next(r for r in UHF.rows if r.id == "uhf.def2svp.minao.spin_square")
    (system,) = row.systems
    assert system.id == "oh16" and system.tiers == ["performance"]
    assert system.atomic_numbers == [8, 1] * 16 and (system.charge, system.spin) == (0, 16)
    assert system.positions_angstrom == [[3.5 * i, 0, z] for i in range(16) for z in (0, 0.96966)]
    assert (row.model["basis"], row.model["cartesian"]) == ("def2-SVP", False)
    assert row.model.items() >= dict(init_guess="minao", init_guess_breaksym=0, max_cycle=400,
                                     conv_tol=1e-12, conv_tol_grad=1e-10, direct_scf_tol=1e-16,
                                     diis_start_cycle=1, diis_space=8, damping=0.0, max_memory=4000).items()
    assert participant(row, "atv.cpu").options["max_memory_mb"] == row.model["max_memory"]


def test_device_rhf_includes_cartesian_and_spherical_g_energy_and_forces():
    assert all(participant(row, "atv.cuda").available for row in RHF.rows if row.cuda_only)
    zinc = [row for row in RHF.rows if row.model["basis"] == "def2-TZVPPD"]
    assert len(zinc) == 4
    assert {(r.task, r.model["cartesian"]) for r in zinc} == {
        (task, cart) for task in ("energy", "forces") for cart in (False, True)
    }
    for row in zinc:
        expected = [([30, 1, 1], 0)] if row.model["cartesian"] else [([30, 1], 1), ([30, 1, 1], 0)]
        assert [(s.atomic_numbers, s.charge) for s in row.systems] == expected
        assert row.model["conv_tol_grad"] == 1e-11
    assert all(not participant(row, "atv.cuda").available for row in ROHF.rows)


def test_force_workloads_have_separate_rows_nonzero_inputs_and_physical_units():
    force_rows = [r for r in ROWS if r.task == "forces"]
    assert {r.model["method"] for r in force_rows} == {"RHF", "UHF", "ROHF", "GHF"}
    for row in force_rows:
        assert row.model["nonzero_force"] is True
        force = checks(row)["forces_hartree_per_bohr"]
        assert force.unit == "Ha/Bohr" and 0 < force.atol <= 1e-6 and force.rtol == 0
        assert all(len(s.atomic_numbers) >= 2 for s in row.systems)
        assert all(len({tuple(p) for p in s.positions_angstrom}) > 1 for s in row.systems)
    stretched = next(s for r in force_rows for s in r.systems if s.id == "h2_stretched")
    assert stretched.positions_angstrom == [[0, 0, 0], [0, 0, 0.90]]
    assert all("forces_hartree_per_bohr" not in checks(r) for r in ROWS if r.task == "energy")


def test_basis_conventions_and_accuracy_gates_are_declared():
    for row in ROWS:
        basis = row.model["basis"]
        assert row.model["cartesian"] is (basis in {"STO-3G", "6-31G*"} or ".cartesian." in row.id)
        energy = checks(row)["energy_hartree"]
        assert energy.unit == "Ha" and energy.rtol == 0
        assert energy.atol <= (1e-6 if any(s.id == "water_chain16" for s in row.systems) else 1e-8)
        if basis != "STO-3G":
            assert all("smoke" not in s.tiers for s in row.systems)
    assert {r.model["basis"] for r in RHF.rows} == {"STO-3G", "6-31G*", "def2-SVP", "def2-TZVPPD"}
    assert all("def2-SVP" in {r.model["basis"] for r in m.rows} for m in METHODS)


def test_water_chain_matches_canonical_atoms_coordinates_and_112_ao_count():
    row = next(r for r in RHF.rows if r.id == "rhf.sto3g.water_chain16.energy")
    system = row.systems[0]
    assert system.tiers == ["performance"] and system.atomic_numbers == [8, 1, 1] * 16
    expected = [[4.0*w, y, z] for w in range(16) for y, z in (
        (0.0, 0.1173), (0.7572, -0.4692), (-0.7572, -0.4692))]
    np.testing.assert_array_equal(np.asarray(system.positions_angstrom), expected)
    assert len(expected) == 48
    assert sum({1: 1, 8: 5}[z] for z in system.atomic_numbers) == 112
    assert row.model["conv_tol"] == 1e-10
    assert checks(row)["energy_hartree"].atol == 1e-6


@pytest.mark.parametrize("task", ["energy", "forces"])
def test_noncollinear_h3_is_a_separate_seed_and_density_gate(task):
    row = next(r for r in GHF.rows if r.model["neel"] and r.task == task)
    system = row.systems[0]
    assert system.id == "h3_triangle" and system.atomic_numbers == [1, 1, 1]
    assert system.spin == 1 and "smoke" not in system.tiers
    assert row.model["spin_rotation"] == pytest.approx(2 * math.pi / 3)
    assert system.positions_angstrom == [[0, 0, 0], [1, 0, 0], [.5, .8660254037844386, 0]]
    assert checks(row)["spin_mixing_norm"].atol <= 1e-4


def test_published_molpy_distribution_version_is_used(monkeypatch):
    requested = []
    def version(name):
        requested.append(name)
        return "0.20.0"
    monkeypatch.setattr(hf.importlib.metadata, "version", version)
    assert hf._version("molpy") == "0.20.0"
    assert requested == ["molcrafts-molpy"]


@pytest.fixture
def lightweight_public_engines(monkeypatch, tmp_path):
    """Contract doubles only: no molecule, density, integrals or SCF algorithm."""
    binary = tmp_path / "fake_hf_extension.so"
    binary.write_bytes(b"unit-test binary identity")
    events = []
    serial = iter(range(100))

    class Block(dict):
        def insert(self, key, value):
            self[key] = value

    class Frame(dict):
        def __init__(self):
            self.meta = {}
            events.append("frame")

    class PublicSolver:
        __module__ = "fake_hf_extension"
        def __init__(self, **settings):
            self.token = next(serial)
            self.__dict__.update(settings)
            self.level_shift = 0.0
            events.append(("solver", self.token))
        def run(self, frame):
            assert frame["atoms"]["atomic_number"].dtype == np.uint32
            assert all(frame["atoms"][key].dtype == np.float64 for key in ["x", "y", "z", "mass"])
            frame.meta["energy"] = -hf.HARTREE_IN_EV
            events.append(("run", self.token))
        def energy(self):
            return -1.0
        def converged(self):
            return True
        def iterations(self):
            return 3
        def last_scf_on_device(self):
            return True
        def last_force_on_device(self):
            return False

    native = SimpleNamespace(RHF=PublicSolver, CudaRHF=PublicSolver,
        backend_info=lambda: {"openmp_threads": 1},
        cuda_backend_info=lambda: {"synchronized": True},
        cuda_synchronize=lambda: events.append("sync"))
    fake_molpy = SimpleNamespace(Frame=Frame, Block=Block,
                                Box=SimpleNamespace(cube=lambda length: length))
    pools = SimpleNamespace(threadpool_limits=lambda **kwargs: object(),
                            threadpool_info=lambda: [{"num_threads": 1}])
    modules = {"numpy": np, "molpy": fake_molpy, "atomiverse.scf": native,
               "threadpoolctl": pools, "fake_hf_extension": SimpleNamespace(__file__=str(binary))}
    real_import = hf.importlib.import_module
    monkeypatch.setattr(hf.importlib, "import_module", lambda name: modules[name] if name in modules else real_import(name))
    monkeypatch.setattr(hf, "_version", lambda name: "0.20.0" if name == "molpy" else "unit")
    return events, binary


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_public_adapter_fresh_state_and_actual_settings_metadata(lightweight_public_engines, backend):
    events, binary = lightweight_public_engines
    row = RHF.rows[0]
    p = participant(row, "atv.cpu" if backend == "cpu" else "atv.cuda")
    run = hf.atv_adapter(row, row.systems[0], p, threads=1)
    assert events == []  # Factory may prepare runtime/metadata, never scientific state.
    outputs = [run(), run()]
    constructors = [e for e in events if isinstance(e, tuple) and e[0] == "solver"]
    executions = [e for e in events if isinstance(e, tuple) and e[0] == "run"]
    assert constructors == [("solver", 0), ("solver", 1)]
    assert executions == [("run", 0), ("run", 1)]
    assert events.count("frame") == 2
    meta = outputs[0]["metadata"]
    assert meta["binary_path"] == str(binary)
    assert meta["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    assert meta["molpy_version"] == "0.20.0" and isinstance(meta["package_version"], str)
    assert meta["comparison_class"] == "matched_accuracy" and not meta["resource_mismatch"]
    assert "declared" not in meta["actual_engine_config"]
    actual = meta["resolved_settings"]
    assert actual["converged"] is True and isinstance(actual["iterations"], int)
    assert isinstance(actual["tol"], float) and isinstance(actual["max_iter"], int)
    if backend == "cpu":
        assert actual["max_memory_mb"] == 4000.0
        assert isinstance(actual["conv_tol_grad"], float)
        assert isinstance(actual["diis_space"], int)
    else:
        assert isinstance(actual["density_residual_tol"], float)
        assert isinstance(actual["orbital_residual_tol"], float)
        assert actual["orbital_residual_tol"] == math.sqrt(actual["tol"])
        assert actual["orbital_residual_tol"] != row.model["conv_tol_grad"]
        assert isinstance(actual["conv_tol_grad"], str) and "not_exposed" in actual["conv_tol_grad"]
        assert actual["diis_space"] == "not_exposed"
        assert events.count("sync") == 2


@pytest.mark.parametrize("cartesian", [False, True])
@pytest.mark.parametrize("tol, expected", [(1e-12, 1e-11), (1e-24, 1e-12)])
def test_cuda_rhf_reports_through_g_commutator_limit(lightweight_public_engines, monkeypatch,
                                                    cartesian, tol, expected):
    row = next(r for r in RHF.rows if r.task == "energy" and r.model["basis"] == "def2-TZVPPD"
               and r.model["cartesian"] == cartesian)
    monkeypatch.setitem(row.model, "conv_tol", tol)
    run = hf.atv_adapter(row, row.systems[0], participant(row, "atv.cuda"), threads=1)
    assert run()["metadata"]["resolved_settings"]["orbital_residual_tol"] == expected


def test_cuda_rmp2_requires_device_correlation_binding(lightweight_public_engines, monkeypatch):
    native = hf.importlib.import_module("atomiverse.scf")
    row = RMP2.rows[0]
    cuda = participant(row, "atv.cuda")
    monkeypatch.setattr(native, "MP2", object, raising=False)
    with pytest.raises(hf.BindingMissing, match="CudaMP2"):
        hf.atv_adapter(row, row.systems[0], cuda, threads=1)

    class CudaMP2:
        def __init__(self, solver, frozen):
            assert isinstance(solver, native.CudaRHF) and frozen == 0

        def run(self, frame):
            frame.meta["energy"] = -1.25 * hf.HARTREE_IN_EV
            return SimpleNamespace(frozen=0, ri=False, e_tot=-1.25, e_corr=-0.25,
                                   e_corr_os=-0.2, e_corr_ss=-0.05)

    monkeypatch.setattr(native, "CudaMP2", CudaMP2, raising=False)
    output = hf.atv_adapter(row, row.systems[0], cuda, threads=1)()
    assert output["metadata"]["resolved_settings"]["correlation"] == "CudaMP2"
    assert output["observables"]["same_spin_energy_hartree"] == -0.05


def test_cuda_adapter_does_not_accept_reported_cpu_fallback(lightweight_public_engines, monkeypatch):
    native = hf.importlib.import_module("atomiverse.scf")
    monkeypatch.setattr(native.CudaRHF, "last_scf_on_device", lambda self: False)
    row = RHF.rows[0]
    run = hf.atv_adapter(row, row.systems[0], participant(row, "atv.cuda"), threads=1)
    with pytest.raises(hf.ScientificFailure, match="CPU SCF fallback"):
        run()


def test_declared_unavailable_ghf_cuda_has_explicit_status_before_engine_import():
    row = GHF.rows[0]
    with pytest.raises(hf.CapabilityUnavailable) as failure:
        hf.atv_adapter(row, row.systems[0], participant(row, "atv.cuda"), threads=1)
    assert failure.value.benchmark_status == "not_implemented"


def test_x2c_rows_only_request_contracted_cpu_rhf(lightweight_public_engines):
    assert {(r.model["basis"], r.task) for r in X2C.rows} == {
        ("STO-3G", "energy"), ("STO-3G", "forces"), ("6-31G", "energy"),
        ("6-31G", "forces"), ("def2-TZVP", "energy")}
    for row in X2C.rows:
        assert row.capability == "hf.x2c" and row.model["x2c"] is True
        assert not row.cuda_only and [p.id for p in row.participants] == ["atv.cpu", "pyscf.cpu"]
        assert checks(row)["energy_hartree"].atol == 1e-8
        if row.task == "forces":
            assert checks(row)["forces_hartree_per_bohr"].atol == 1e-6
        else:
            for system in row.systems:
                run = hf.atv_adapter(row, system, participant(row, "atv.cpu"), threads=1)
                actual = run()["metadata"]["resolved_settings"]
                assert actual["x2c"] is True and actual["xuncontract"] is False


def test_cis_tiers_keep_only_methane_in_smoke():
    methane, *larger = RHF_CIS.rows
    assert [row.model["n_states"] for row in RHF_CIS.rows] == [20, 208, 640, 8, 8]
    assert [row.systems[0].id for row in larger[-2:]] == ["water_chain8", "water_chain16"]
    assert methane.systems[0].tiers == ["smoke", "acceptance", "performance"]
    assert all(row.systems[0].tiers == ["acceptance", "performance"] for row in larger)


def test_cis_observables_group_degenerate_roots_and_preserve_cartesian_products():
    energy = np.array([2.0, 2.0000005, 2.1])
    strength = np.array([0.2, 0.3, 0.4])
    moments = np.array([[1., 0., 0.], [0., 2., 0.], [1., -1., 0.]])
    result = hf._cis_observables("singlet", 3, energy, strength, moments)
    assert result["singlet_energy_ev"] == energy.tolist()
    assert result["singlet_strength"] == [0.5, 0.4]
    np.testing.assert_array_equal(result["singlet_gram"], [
        np.diag([1., 4., 0.]), [[1., -1., 0.], [-1., 1., 0.], [0., 0., 0.]]])


def test_cis_observables_reject_even_a_faint_triplet():
    with pytest.raises(hf.ScientificFailure, match="exactly dark"):
        hf._cis_observables("triplet", 1, np.ones(1), np.zeros(1), np.full((1, 3), 1e-16))


def test_selected_ci_adapter_constructs_fresh_reference_and_spin_product(lightweight_public_engines, monkeypatch):
    from benchmarks.scf.bench_selected_ci import SPEC

    events, _ = lightweight_public_engines
    row = SPEC.rows[0]

    class SelectedCI:
        def __init__(self, rhf, **controls):
            self.rhf = rhf
            self.max_strings = 512
            self.__dict__.update(controls)
            events.append(("ci", rhf.token))

        def run(self, frame):
            self.rhf.run(frame)
            return SimpleNamespace(e_tot=-1, e_corr=0, converged=True, residual=0,
                                   alpha=np.array([1]), beta=np.array([1]), coefficients=np.ones((1, 1)),
                                   macrocycles=1, matvecs=2)

    monkeypatch.setattr(hf.importlib.import_module("atomiverse.scf"), "SelectedCI", SelectedCI, raising=False)
    run = hf.atv_adapter(row, row.systems[0], participant(row, "atv.cpu"), 1)
    assert events == []
    for token in range(2):
        result = run()
        assert events[-2:] == [("ci", token), ("run", token)]
        resolved = result["metadata"]["resolved_settings"]
        assert resolved["ci"] == row.model["ci"]
        assert resolved["dimensions"] == [1, 1]
        assert "frozen" not in resolved


def test_rhf_hessian_chain_matches_cartesian_response_contract():
    from benchmarks.scf.bench_rhf_hessian import SPEC

    row, = [r for r in SPEC.rows if hf.eight_water_chain() in r.systems]
    assert row.model["basis"] == "6-31G*" and row.model["cartesian"]
    assert row.model["conv_tol_grad"] == 1e-10
    assert checks(row)["hessian"].atol == 1e-6
    assert [p.id for p in row.participants] == ["atv.cpu", "pyscf.cpu"]


def test_polarizability_rows_preserve_scf_thresholds():
    for row in POLARIZABILITY.rows:
        assert row.model["conv_tol"] == 1e-14
        assert row.model["conv_tol_grad"] == 1e-11
