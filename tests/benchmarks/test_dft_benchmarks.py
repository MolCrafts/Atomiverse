"""KS benchmark contracts; no electronic-structure solves in unit tests."""

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_roks import SPEC as ROKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC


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
