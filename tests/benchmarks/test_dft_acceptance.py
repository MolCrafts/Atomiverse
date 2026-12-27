import pytest

from benchmarks.__main__ import capabilities
from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS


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
