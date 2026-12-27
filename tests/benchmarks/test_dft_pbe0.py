from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS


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
