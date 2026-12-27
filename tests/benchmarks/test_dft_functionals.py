import pytest

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC, row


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
