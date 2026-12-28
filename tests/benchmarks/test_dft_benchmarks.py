"""KS benchmark contracts; no electronic-structure solves in unit tests."""

import importlib

import pytest

from benchmarks.__main__ import capabilities
from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_roks import SPEC as ROKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC, atv_adapter, row, systems
from benchmarks.scf.hf import CapabilityUnavailable


def test_dft_declarations_require_live_oracle_and_full_force_vectors():
    rows = RKS.rows + UKS.rows + ROKS.rows
    assert PYSCF_XC["OptB88VdW"] == "GGA_X_OPTB88_VDW,LDA_C_PW"
    assert len({item.id for item in rows}) == len(rows)
    assert {item.model["xc"] for item in rows} == {
        "LSDA",
        "PBE",
        "PBEsol",
        "RevPBE",
        "RPBE",
        "OptB88VdW",
        "PW86PBE",
        "PW92",
        "PBE0",
        "BLYP",
        "B3LYP",
        "CAMB3LYP",
        "WB97M",
    }
    assert {
        item.id: [system.id for system in item.systems]
        for item in rows
        if any(system.id == "water_chain16" for system in item.systems)
    } == {
        "rks.pbe0.def2svp.energy": ["water", "water_chain16"],
        "rks.pbesol.def2svp.energy": ["water", "water_chain12", "water_chain16"],
        "rks.pbesol.def2svp.forces": [
            "water",
            "water_asymmetric",
            "water_chain12",
            "water_chain16",
        ],
        "rks.pw92.def2svp.energy": ["water", "water_chain16"],
    }
    for item in rows:
        reference = next(p for p in item.participants if p.id == item.reference)
        assert reference.required and reference.role == "oracle"
        assert reference.entrypoint == "benchmarks.scf.dft:pyscf_adapter"
        assert item.model["grid"] == "MatchPySCF"
        assert item.model["pyscf_grid_level"] == 3
        assert item.model["pyscf_xc"] == PYSCF_XC[item.model["xc"]]
        assert item.checks[0].atol == 1e-8
        cuda = next(p for p in item.participants if p.backend == "cuda")
        assert cuda.available == (item.id == "rks.lsda.sto3g.energy")
        if item.id == "rks.lsda.sto3g.energy":
            assert {c.observable: c.atol for c in item.checks} == {
                "energy_hartree": 1e-8,
                "grid_electrons": 1e-8,
                "grid_xc_hartree": 1e-8,
            }
        if item.task == "hessian":
            assert item.model["step_bohr"] == 1e-4
            assert item.model["grid_response"]
            assert item.checks[1].observable == "hessian_ev_a2"
            assert item.checks[1].atol == 0.02
        if item.task == "forces":
            assert item.model["grid_response"]
            assert any(
                c.observable == "forces_hartree_per_bohr" and c.atol == 1e-6
                for c in item.checks
            )


@pytest.mark.parametrize("spec,charge", [(RKS, 0), (UKS, 1)])
def test_wb97m_excludes_nonlocal_correlation_and_dispersion(spec, charge):
    rows = [item for item in spec.rows if item.model["xc"] == "WB97M"]
    assert {item.task for item in rows} == {"energy", "forces"}
    for item in rows:
        model = item.model
        assert model["basis"] == "def2-TZVPPD" and not model["cartesian"]
        assert model["pyscf_xc"] == "wb97m-v"
        assert model["nlc"] == 0 and model["disp"] is None
        assert model["alignment"] == 1 and not model["sort_grids"]
        assert all(s.charge == s.spin == charge for s in item.systems)


def test_gaussian_cuda_ks_cannot_fall_back_before_importing_native_runtime(monkeypatch):
    item = next(item for item in RKS.rows if item.id == "rks.pbe.sto3g.energy")
    cuda = next(p for p in item.participants if p.backend == "cuda")
    assert not cuda.available and not cuda.required
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: pytest.fail(f"Unexpected import {name}"),
    )
    with pytest.raises(CapabilityUnavailable, match="not implemented"):
        atv_adapter(item, item.systems[0], cuda, 1)


def test_functionals_distinguish_vwn5_and_vwn_rpa_without_double_hybrid_aliases():
    assert PYSCF_XC["PW92"] == "LDA_C_PW"
    assert PYSCF_XC["LSDA"] == "LDA_X,LDA_C_VWN"
    assert PYSCF_XC["PW86PBE"] == "GGA_X_PW86,GGA_C_PBE"
    assert "LDA_C_VWN_RPA" in PYSCF_XC["B3LYP"]
    assert PYSCF_XC["PBE0"] == "0.25*HF + 0.75*GGA_X_PBE,GGA_C_PBE"
    with pytest.raises(ValueError, match="unsupported"):
        row("RKS", "B2PLYP", "energy", ["water"])


def test_spherical_gga_hybrid_forces_cover_asymmetric_water():
    for xc in ["PBE", "PBE0"]:
        item = next(
            row
            for row in RKS.rows
            if row.model["xc"] == xc
            and row.model["basis"] == "def2-SVP"
            and row.task == "forces"
        )
        assert not item.model["cartesian"]
        assert {system.id for system in item.systems} == {"water", "water_asymmetric"}
    asymmetric, shared = systems("water_asymmetric", "h2_plus")
    assert asymmetric.atomic_numbers == [8, 1, 1]
    assert all(
        len({point[axis] for point in asymmetric.positions_angstrom}) == 3
        for axis in range(3)
    )
    assert shared.charge == 1 and shared.spin == 1
    # Removing smoke eligibility for one row must not mutate another load.
    asymmetric.tiers.clear()
    assert systems("water_asymmetric")[0].tiers


def test_standard_cam_uses_the_independent_full_functional():
    assert PYSCF_XC["CAMB3LYP"] == "HYB_GGA_XC_CAM_B3LYP"
    for method in [RKS, UKS]:
        cam = [item for item in method.rows if item.model["xc"] == "CAMB3LYP"]
        assert {item.model["basis"] for item in cam} == {"STO-3G", "def2-SVP"}
        assert {item.task for item in cam} == {"energy", "forces"}
        assert all(item.model["pyscf_xc"] == "HYB_GGA_XC_CAM_B3LYP" for item in cam)


@pytest.mark.parametrize(
    "xc,ingredients",
    [
        ("PBEsol", "GGA_X_PBE_SOL,GGA_C_PBE_SOL"),
        ("RevPBE", "GGA_X_PBE_R,GGA_C_PBE"),
        ("RPBE", "GGA_X_RPBE,GGA_C_PBE"),
    ],
)
@pytest.mark.parametrize("spec", [RKS, UKS], ids=["rks", "uks"])
@pytest.mark.parametrize("task", ["energy", "forces"])
def test_spherical_gga_family(spec, task, xc, ingredients):
    rows = {item.id: item for item in spec.rows}
    item = rows[f"{spec.id}.{xc.lower()}.def2svp.{task}"]
    assert item.task == task
    assert (
        item.model.items()
        >= {
            "method": spec.id.upper(),
            "xc": xc,
            "pyscf_xc": ingredients,
            "basis": "def2-SVP",
            "cartesian": False,
            "small_rho_cutoff": 0.0,
            "init_guess": "minao",
            "conv_tol": 1e-12,
            "conv_tol_grad": 1e-8,
            "max_cycle": 200,
            "damping": 0.0,
            "diis_space": 8,
            "diis_start_cycle": 1,
        }.items()
    )
    expected = [("water", 0, 0)]
    if spec is UKS:
        expected = [("h2_plus", 1, 1), ("o2_triplet", 0, 2)]
        if xc == "PBEsol":
            expected.append(("water7_oh", 0, 1))
            chain = item.systems[-1]
            assert chain.atomic_numbers == [8, 1, 1] * 7 + [8, 1]
            parent = systems("water_chain16")[0]
            assert chain.positions_angstrom == parent.positions_angstrom[:23]
    elif task == "forces":
        expected.append(("water_asymmetric", 0, 0))
    if spec is RKS and xc == "PBEsol":
        assert item.systems[-2:] == systems("water_chain12", "water_chain16")
        parent = systems("water_chain16")[0]
        for waters, chain in zip((12, 16), item.systems[-2:], strict=True):
            expected.append((f"water_chain{waters}", 0, 0))
            assert chain.atomic_numbers == [8, 1, 1] * waters
            assert chain.positions_angstrom == parent.positions_angstrom[: 3 * waters]
            assert chain.tiers == ["performance"]
    assert [(s.id, s.charge, s.spin) for s in item.systems] == expected
    for system in item.systems:
        if not system.id.startswith("water_chain"):
            assert "acceptance" in system.tiers and "smoke" not in system.tiers
    assert all(check.rtol == 0 for check in item.checks)
    cpu = next(p for p in item.participants if p.id == "atv.cpu")
    assert cpu.required and cpu.available and cpu.backend == "cpu"
    assert cpu.entrypoint == "benchmarks.scf.dft:atv_adapter"


def test_pbe0_covers_both_spins_bases_and_full_force_arrays():
    rows = [item for item in RKS.rows + UKS.rows if item.model["xc"] == "PBE0"]
    assert {item.id for item in rows} == {
        f"{method}.pbe0.{basis}.{task}"
        for method in ("rks", "uks")
        for basis in ("sto3g", "def2svp")
        for task in ("energy", "forces")
    }
    for item in rows:
        expected = ["h2_plus", "o2_triplet"]
        checks = {"energy_hartree": (1e-8, 0)}
        if item.model["method"] == "RKS":
            expected = ["water"]
            if item.task == "forces":
                expected += [
                    "h2_stretched" if item.model["cartesian"] else "water_asymmetric"
                ]
            elif item.id == "rks.pbe0.def2svp.energy":
                expected.append("water_chain16")
        if item.task == "forces":
            checks["forces_hartree_per_bohr"] = (1e-6, 0)
        assert sorted(system.id for system in item.systems) == sorted(expected)
        assert {c.observable: (c.atol, c.rtol) for c in item.checks} == checks


@pytest.mark.parametrize("spec", [RKS, UKS])
@pytest.mark.parametrize("task, suffix", [("energy", "energy"), ("forces", "gradient")])
def test_ks_acceptance_system_coverage(spec, task, suffix):
    capability = f"dft.{spec.id}.{suffix}"
    entry = next(c for c in capabilities() if c["id"] == capability)
    selected = [row for row in spec.rows if row.task == task]
    assert sorted(row.id for row in selected) == sorted(entry["cpu_rows"])
    for item in selected:
        assert item.capability == capability
        if item.model["xc"] == "WB97M":
            expected = {"wb97m_water" if spec is RKS else "wb97m_water_cation"}
        elif spec is UKS:
            expected = {"h2_plus", "o2_triplet"}
            if item.model["xc"] == "PBEsol" and item.model["basis"] == "def2-SVP":
                expected.add("water7_oh")
        elif item.model["xc"] == "PW92" and item.model["cartesian"]:
            expected = {"water", "water_asymmetric"}
        elif task == "energy":
            expected = {"water"}
        elif item.model["basis"] == "def2-SVP":
            expected = {"water", "water_asymmetric"}
        elif item.model["xc"] in {"PBE", "PBE0", "CAMB3LYP"}:
            expected = {"h2_stretched", "water"}
        else:
            expected = {"water_asymmetric"}
        assert {s.id for s in item.systems if "acceptance" in s.tiers} == expected, item.id


def test_uks_tddft_matches_spin_conserving_response_dimensions():
    from benchmarks.scf.bench_uks_tddft import SPEC

    oxygen, cluster = SPEC.rows
    assert oxygen.model["n_states"] == 5
    assert cluster.model["n_states"] == 24 * (31 - 24) + 22 * (31 - 22)
    for item in SPEC.rows:
        assert item.task == "tddft" and item.systems[0].spin == 2
        assert item.model["method"] == "UKS" and item.model["xc"] == "LSDA"
        assert {c.observable: c.atol for c in item.checks} == {
            "energy_hartree": 1e-8,
            "excitation_ev": 1e-4,
        }


def test_uks_tddft_standalone_report_uses_its_catalog_entry(monkeypatch, tmp_path):
    import runpy
    from unittest.mock import Mock

    from benchmarks.scf import bench_uks_tddft

    campaign = Mock()
    campaign.return_value.summary = {"complete": True}
    monkeypatch.setattr("benchmarks.framework.execution.run_campaign", campaign)
    monkeypatch.setattr("benchmarks.framework.reporting.report", Mock())
    monkeypatch.setattr("sys.argv", ["bench_uks_tddft", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(bench_uks_tddft.__file__, run_name="__main__")
    assert exit_info.value.code == 0
    entry, = campaign.call_args.kwargs["catalog"]["capabilities"]
    assert entry["id"] == "excited-states.uks-tddft"
    assert entry["chapter"] == "excited-states.md" and entry["scope"]
    assert entry["cpu"] == "implemented" and entry["cuda"] == "not_implemented"


def test_b2plyp_requires_both_energy_stages():
    from benchmarks.scf.bench_b2plyp import SPEC

    (item,) = SPEC.rows
    assert item.capability == "dft.b2plyp.energy"
    assert item.model["pyscf_xc"] == "0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP"
    assert [len(s.atomic_numbers) for s in item.systems] == [3, 24, 48]
    assert {check.observable: check.atol for check in item.checks} == {
        "energy_hartree": 1e-6,
        "ks_hartree": 1e-6,
        "mp2_hartree": 1e-6,
        "pt2_hartree": 1e-6,
    }
    assert {p.id for p in item.participants if p.required} == {"atv.cpu", "pyscf.cpu"}
    with pytest.raises(ValueError, match="unsupported"):
        row("UKS", "B2PLYP", "double_hybrid", ["water"])


def test_b2plyp_adapter_rejects_inconsistent_spin_scaling(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    from benchmarks.scf.bench_b2plyp import SPEC
    from benchmarks.scf.hf import ScientificFailure

    (item,) = SPEC.rows
    cpu = next(p for p in item.participants if p.id == "atv.cpu")
    native = MagicMock()
    solver = native.RKS.return_value
    solver.xc = "B2PLYP"
    solver.energy.return_value = -10.0
    result = solver.b2plyp.return_value
    result.e_corr_os, result.e_corr_ss = -0.8, -0.2
    result.e_corr, result.e_tot = -1.0, -11.0
    monkeypatch.setitem(sys.modules, "atomiverse.scf", native)
    monkeypatch.setitem(sys.modules, "molpy", MagicMock())
    monkeypatch.setitem(sys.modules, "threadpoolctl", MagicMock())
    with pytest.raises(ScientificFailure, match="decomposition"):
        atv_adapter(item, item.systems[0], cpu, 1)()
    solver.b2plyp.assert_called_once()
    solver.run.assert_not_called()
