import pytest

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import systems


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
