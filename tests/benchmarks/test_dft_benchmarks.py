"""KS benchmark contracts; no electronic-structure solves in unit tests."""

import importlib

import pytest

from benchmarks.__main__ import capabilities
from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_roks import SPEC as ROKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC, atv_adapter, row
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
def test_wb97m_selects_nonlocal_correlation_without_dispersion(spec, charge):
    rows = [item for item in spec.rows if item.model["xc"] == "WB97M"]
    assert {item.task for item in rows} == {"energy", "forces"}
    for item in rows:
        model = item.model
        assert model["basis"] == "def2-TZVPPD" and not model["cartesian"]
        assert model["pyscf_xc"] == "wb97m-v"
        assert model["disp"] is None
        if ".wb97mv." in item.id:
            assert model["nlc"] == "" and item.task == "energy"
            assert item.checks[1].observable == "nonlocal_hartree"
        else:
            assert model["nlc"] == 0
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


def test_standard_cam_uses_the_independent_full_functional():
    assert PYSCF_XC["CAMB3LYP"] == "HYB_GGA_XC_CAM_B3LYP"
    for method in [RKS, UKS]:
        cam = [item for item in method.rows if item.model["xc"] == "CAMB3LYP"]
        assert {item.model["basis"] for item in cam} == {"STO-3G", "def2-SVP"}
        assert {item.task for item in cam} == {"energy", "forces"}
        assert all(item.model["pyscf_xc"] == "HYB_GGA_XC_CAM_B3LYP" for item in cam)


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
