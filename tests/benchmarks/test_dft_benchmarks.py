"""KS benchmark contracts; no electronic-structure solves in unit tests."""

import importlib

import pytest

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC, atv_adapter, row, systems
from benchmarks.scf.hf import CapabilityUnavailable


def test_dft_declarations_require_live_oracle_and_full_force_vectors():
    rows = RKS.rows + UKS.rows
    assert len({item.id for item in rows}) == len(rows)
    assert {item.model["xc"] for item in rows} == {
        "LSDA",
        "PBE",
        "PBEsol",
        "RevPBE",
        "RPBE",
        "PBE0",
        "BLYP",
        "B3LYP",
        "CAMB3LYP",
        "WB97M",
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
    assert PYSCF_XC["LSDA"] == "LDA_X,LDA_C_VWN"
    assert "LDA_C_VWN_RPA" in PYSCF_XC["B3LYP"]
    assert "0.25*HF" in PYSCF_XC["PBE0"]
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
    elif task == "forces":
        expected.append(("water_asymmetric", 0, 0))
    assert [(s.id, s.charge, s.spin) for s in item.systems] == expected
    assert all("acceptance" in s.tiers and "smoke" not in s.tiers for s in item.systems)
    assert all(check.rtol == 0 for check in item.checks)
    cpu = next(p for p in item.participants if p.id == "atv.cpu")
    assert cpu.required and cpu.available and cpu.backend == "cpu"
    assert cpu.entrypoint == "benchmarks.scf.dft:atv_adapter"
