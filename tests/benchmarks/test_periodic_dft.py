"""Parser checks using synthetic output, never scientific acceptance pins."""

import sys
from contextlib import redirect_stderr
from pathlib import Path

import pytest

from benchmarks.periodic import adapters

from benchmarks.periodic.adapters import atv_observables, check_cp2k_grid_levels, cp2k_observables
from benchmarks.periodic.bench_gpw import SPEC
from benchmarks.scf.hf import BindingMissing, ScientificFailure


@pytest.mark.parametrize(("cuda", "exit_code", "error"), [
    (True, 69, BindingMissing),
    (True, 1, ScientificFailure),
    (False, 69, ScientificFailure),
])
def test_periodic_process_classifies_cuda_build_absence(tmp_path, cuda, exit_code, error):
    with pytest.raises(error):
        adapters._run(Path(sys.executable), cwd=tmp_path,
                      args=("-c", f"raise SystemExit({exit_code})"), cuda=cuda)


def test_periodic_engine_log_is_visible_before_exit(tmp_path):
    command = """
import sys
import time
from pathlib import Path

print("iteration " + sys.stdin.read().strip(), flush=True)
deadline = time.monotonic() + 3
while "iteration 7" not in Path("worker.log").read_text():
    if time.monotonic() > deadline:
        sys.exit(1)
    time.sleep(0.01)
print("energy", file=sys.stderr, flush=True)
"""
    log_path = tmp_path / "worker.log"
    with log_path.open("w") as log, redirect_stderr(log):
        output = adapters._run(Path(sys.executable), cwd=tmp_path,
                               args=("-c", command), stdin="7\n")
    assert output == log_path.read_text() == "iteration 7\nenergy\n"


def test_cp2k_grid_controls_check_every_report_in_printed_units():
    header = """ QS| Number of grid levels:                   3
 QS| Density cutoff [a.u.]:                 192.0
 QS| Relative density cutoff [a.u.]:         48.0
"""
    report = """ count for grid        1:    7    cutoff [a.u.]    192.00
 count for grid        2:    0    cutoff [a.u.]     64.00
 count for grid        3:    4    cutoff [a.u.]     21.33
"""
    expected = [384, 128, 384 / 9]
    check_cp2k_grid_levels(header + 2 * report, expected, 96)
    for incorrect in (
        header.replace("levels:                   3", "levels:                   1") + report,
        header.replace("192.0", "191.5") + report,
        header.replace("48.0", "96.0") + report,
        header + report + report.replace("21.33", "21.34"),
        header + report + report.splitlines()[0],
        header + report.replace("grid        2", "grid        3"),
        header + report.replace("3:    4", "3:    0"),
    ):
        with pytest.raises(ScientificFailure):
            check_cp2k_grid_levels(incorrect, expected, 96)


@pytest.mark.parametrize(("tag", "rel"), [("zero", 0), ("negative", -1), ("small", 1e-6)])
def test_coarse_product_fixtures_check_every_grid(tag, rel):
    row = next(r for r in SPEC.rows if r.id == f"gpw.h2-rks-{tag}-relative-multigrid.pbesol")
    assert row.model["rel_cutoff"] == rel
    output = f""" QS| Number of grid levels: 3
 QS| Density cutoff [a.u.]: 192.0
 QS| Relative density cutoff [a.u.]: {rel / 2}
 count for grid 1: 0 cutoff [a.u.] 192.00
 count for grid 2: 0 cutoff [a.u.] 96.00
 count for grid 3: 557 cutoff [a.u.] 48.00
"""
    coarse = row.model.get("coarsest_products_only", False)
    check_cp2k_grid_levels(output, [384, 192, 96], rel, coarsest_products_only=coarse)
    for wrong in [output.replace("1: 0", "1: 1"), output.replace("3: 557", "3: 0")]:
        with pytest.raises(ScientificFailure, match="coarsest"):
            check_cp2k_grid_levels(wrong, [384, 192, 96], rel, coarsest_products_only=coarse)


def test_cp2k_single_grid_checks_the_density_grid_without_assignment_counts():
    output = """ QS| Number of grid levels:       1
 QS| Density cutoff [a.u.]:       40.0
 QS| Relative density cutoff [a.u.]: 20.0
"""
    check_cp2k_grid_levels(output, [80], 40)
    with pytest.raises(ScientificFailure, match="density cutoff"):
        check_cp2k_grid_levels(output, [60], 40)


def test_cp2k_uses_unstrained_energy_and_every_force_row():
    system = SPEC.rows[3].systems[0]
    output = """
 CP2K| version string: CP2K version 2026.2
 Number of electrons: 2
 Number of electrons: 1
 *** SCF run converged in 12 steps ***
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -1.0
 ******************* NUMERICAL STRESS END *******************
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2.0
 FORCES| Atomic forces [hartree/bohr]
 FORCES|      1  1.0  2.0  3.0  3.74
 FORCES|      2  4.0  5.0  6.0  8.77
 FORCES|      3  7.0  8.0  9.0 13.93
 FORCES| Sum 12.0 15.0 18.0
 STRESS| Numerical stress tensor [bar]
 STRESS|      x  1.0 10.0 20.0
 STRESS|      y 10.0  2.0 30.0
 STRESS|      z 20.0 30.0  3.0
 STRESS| 1/3 Trace 2.0
 PROGRAM ENDED AT
"""
    version, data = cp2k_observables(output, system, stress_kind="Numerical")
    assert version == "2026.2"
    restricted = system.model_copy(update={"spin": 0})
    _, forces_only = cp2k_observables(output, restricted, stress_kind=None)
    assert forces_only["forces_hartree_per_bohr"] == data["forces_hartree_per_bohr"]
    assert data["energy_hartree"] == -2
    assert data["forces_hartree_per_bohr"] == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    xx, yy, zz = data["stress"]
    assert xx > 0
    assert [yy / xx, zz / xx] == pytest.approx([2, 3])
    analytical = output[output.index(" CP2K|"):].replace(
        "NUMERICAL STRESS END", "analytical calculation"
    ).replace("Numerical stress tensor", "Analytical stress tensor")
    analytical = analytical.replace(
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -1.0", ""
    )
    assert cp2k_observables(analytical, system, stress_kind="Analytical")[1] == data
    with pytest.raises(ScientificFailure, match="all ordered atoms"):
        cp2k_observables(output.replace("FORCES|      2", "FORCES|      3"), system,
                         stress_kind="Numerical")


@pytest.mark.parametrize("geometry", ["boundary", "moved"])
def test_fixed_grid_geometry_limits(geometry):
    row = next(r for r in SPEC.rows if r.id == f"gpw.h2-rks-{geometry}.pbesol")
    limits = {"energy_hartree": 1e-6, "forces_hartree_per_bohr": 1e-5, "stress": 5e-5}
    for check in row.checks:
        assert check.atol == limits[check.observable.removeprefix("translated_")]


def test_boundary_h2_has_cuda_and_reference_checks_for_both_images():
    row = next(row for row in SPEC.rows if row.id == "gpw.h2-rks-boundary.pbesol")
    assert {p.id for p in row.participants} == {"atv.cpu", "atv.cuda", "cp2k.cpu"}
    assert row.model["first_atom_image"] == [-1, -1, -1]
    assert {c.observable for c in row.checks} == {
        "energy_hartree", "forces_hartree_per_bohr", "stress",
        "translated_energy_hartree", "translated_forces_hartree_per_bohr",
        "translated_stress",
    }
    record = "-1.2 .2 .1 .3 -.2 -.1 -.3 .004 -.005 .006"
    data = atv_observables(
        f"ATV_PERIODIC_RESULT {record}\nATV_PERIODIC_TRANSLATED {record}\n",
        row, row.systems[0],
    )
    assert data["translated_forces_hartree_per_bohr"] == [[.2, .1, .3], [-.2, -.1, -.3]]
    assert data["translated_stress"] == [.004, -.005, .006]


@pytest.mark.parametrize("index, observable", [(0, "energy_hartree"),
                                                (6, "forces_hartree_per_bohr"),
                                                (9, "stress")])
def test_boundary_h2_rejects_disagreement_between_images(index, observable):
    row = next(row for row in SPEC.rows if row.id == "gpw.h2-rks-boundary.pbesol")
    record = "-1.2 .2 .1 .3 -.2 -.1 -.3 .004 -.005 .006"
    shifted = record.split()
    shifted[index] = str(float(shifted[index]) + .001)
    with pytest.raises(ScientificFailure, match=f"translation changed {observable}"):
        atv_observables(
            f"ATV_PERIODIC_RESULT {record}\n"
            f"ATV_PERIODIC_TRANSLATED {' '.join(shifted)}\n",
            row, row.systems[0],
        )


def test_same_grid_displacement_rejects_stale_observables():
    row = next(row for row in SPEC.rows if row.id == "gpw.h2-rks-moved.pbesol")
    assert row.model["first_atom_seed_shift_bohr"] == -0.4
    initial = "-1.2 .2 .1 .3 -.2 -.1 -.3 .004 -.005 .006"
    changed = "-1.3 .25 .1 .3 -.25 -.1 -.3 .003 -.005 .006"
    output = f"ATV_PERIODIC_INITIAL {initial}\nATV_PERIODIC_RESULT {changed}\n"
    assert atv_observables(output, row, row.systems[0])["energy_hartree"] == -1.3
    with pytest.raises(ScientificFailure, match="Displaced geometry did not change"):
        atv_observables(output.replace(changed, initial), row, row.systems[0])


def test_multigrid_h2_reads_controls_from_cp2k_input():
    row = next(row for row in SPEC.rows if row.id == "gpw.h2-rks-multigrid.pbesol")
    assert row.model["ngrids"] == 3
    assert next(p for p in row.participants if p.backend == "cuda").cpu_reference == "atv.cpu"
    default = next(row for row in SPEC.rows if row.id == "gpw.h2-rks-default-multigrid.pbesol")
    assert default.systems == row.systems
    assert default.model["progression_factor"] == 3
    assert row.model["progression_factor"] == 2
    assert row.model["rel_cutoff"] == 96
    assert row.model["cutoff_ry"] == 384
    assert row.model["stress_components"] == ["xx", "yy", "zz"]
    assert {p.id for p in row.participants} == {"atv.cpu", "atv.cuda", "cp2k.cpu"}


def test_manual_multigrid_uses_listed_cutoffs_for_h2():
    rows = {row.id: row for row in SPEC.rows}
    manual = rows["gpw.h2-rks-manual-multigrid.pbesol"]
    automatic = rows["gpw.h2-rks-default-multigrid.pbesol"]
    assert manual.systems == automatic.systems
    assert manual.checks == automatic.checks
    assert manual.model["cutoff_ry"] == 384
    assert manual.model["subgrid_cutoffs_ry"] == [144, 72]
    assert manual.model["ngrids"] == 3


def test_commensurate_h2_row_uses_its_own_cell_and_standard_observables():
    rows = {row.id: row for row in SPEC.rows}
    nested = rows["gpw.h2-rks-commensurate-multigrid.pbesol"]
    automatic = rows["gpw.h2-rks-default-multigrid.pbesol"]
    assert nested.model["commensurate"]
    assert not automatic.model["commensurate"]
    assert nested.model["cell_vectors_angstrom"][2][2] == pytest.approx(
        0.94 * automatic.model["cell_vectors_angstrom"][2][2]
    )
    assert nested.systems[0].id != automatic.systems[0].id
    assert nested.checks == automatic.checks
    assert nested.participants == automatic.participants


def test_empty_cp2k_mgrid_uses_its_release_defaults():
    row = next(r for r in SPEC.rows if r.id == "gpw.h2-rks-implicit-multigrid.pbesol")
    assert set(row.model["default_grid_controls"]) == {"CUTOFF", "NGRIDS", "REL_CUTOFF", "PROGRESSION_FACTOR"}
    assert row.model["cutoff_ry"] == 280
    assert row.model["ngrids"] == 4
    assert row.model["rel_cutoff"] == 40
    assert row.model["progression_factor"] == 3
    assert row.systems[0].id == "h2-rks-multigrid"


@pytest.mark.parametrize(("fixture", "controls"), [
    ("implicit", ["default", "default"]),
    ("default", ["3", "96.0", "default"]),
    ("explicit", ["3", "96.0", "2.0"]),
])
def test_native_gpw_input_preserves_omitted_controls(monkeypatch, fixture, controls):
    tag = "" if fixture == "explicit" else f"{fixture}-"
    row = next(r for r in SPEC.rows if r.id == f"gpw.h2-rks-{tag}multigrid.pbesol")
    monkeypatch.setattr(adapters, "_binary", lambda *_: Path(__file__))

    def capture(binary, *, cwd, stdin, cuda):
        tokens = stdin.split()
        assert cuda == tokens[0].endswith(".cuda")
        start = tokens.index(row.model["pseudopotential"]) + 5
        assert tokens[2] == ("default" if fixture == "implicit" else "384.0")
        assert tokens[start:start + len(controls)] == controls
        return "ATV_PERIODIC_RESULT -1 0 0 0 0 0 0 0 0 0"

    monkeypatch.setattr(adapters, "_run", capture)
    for participant in row.participants:
        if participant.role == "atv":
            adapters.atv_adapter(row, row.systems[0], participant, 1)()


@pytest.mark.parametrize(("prefix", "first", "second"), [
    ("", "1.0", "3.0"), ("zero-", "0.0", "1.0"), ("signed-", "-1.0", "3.0"),
])
def test_general_kpoints_pass_relative_weights_to_both_backends(monkeypatch, prefix, first, second):
    row = next(r for r in SPEC.rows if r.id == f"gpw.h3-uks-{prefix}weighted-kpoints.pbe")
    assert row.systems[0].id == "h3-uks-weighted-kpoints"
    monkeypatch.setattr(adapters, "_binary", lambda *_: Path(__file__))

    def capture(binary, *, cwd, stdin, cuda):
        assert stdin.split()[-10:] == [
            "general", "2", "0.0", "0.0", "0.0", first, "0.0", "0.0", "0.5", second
        ]
        raise InterruptedError

    monkeypatch.setattr(adapters, "_run", capture)
    for participant in row.participants:
        if participant.role == "atv":
            with pytest.raises(InterruptedError):
                adapters.atv_adapter(row, row.systems[0], participant, 1)()


@pytest.mark.parametrize("fixture", ["si4-rks", "h3-uks"])
def test_gamma_centered_cases_pass_the_mesh_option_to_both_backends(monkeypatch, fixture):
    rows = {r.id: r for r in SPEC.rows}
    row = rows[f"gpw.{fixture}-centered-kpoints.pbe"]
    assert row.model["k_gamma_centered"]
    assert not rows[f"gpw.{fixture}-kpoints.pbe"].model["k_gamma_centered"]
    monkeypatch.setattr(adapters, "_binary", lambda *_: Path(__file__))

    def capture(binary, *, cwd, stdin, cuda):
        assert stdin.split()[-1] == "gamma_centered"
        assert cuda == stdin.split()[0].endswith(".cuda")
        raise InterruptedError

    monkeypatch.setattr(adapters, "_run", capture)
    for participant in row.participants:
        if participant.role == "atv":
            with pytest.raises(InterruptedError):
                adapters.atv_adapter(row, row.systems[0], participant, 1)()


def test_si_bloch_row_declares_full_mesh_and_analytical_reference_stress():
    row = next(row for row in SPEC.rows if row.id == "gpw.si4-rks-kpoints.pbe")
    assert row.model["k_mesh"] == [1, 1, 2]
    assert row.model["ngrids"] == 1
    assert row.model["expected_electrons"] == 16
    assert row.model["basis_set_file"] == "BASIS_MOLOPT"
    assert row.model["stress_kind"] == "Analytical"


def test_si_bloch_multigrid_row_runs_on_both_backends_and_keeps_the_full_mesh():
    row = next(row for row in SPEC.rows if row.id == "gpw.si4-rks-kpoints-multigrid.pbe")
    assert row.model["k_mesh"] == [1, 1, 2]
    assert row.model["ngrids"] == 3
    assert 0 < row.model["rel_cutoff"] < row.model["cutoff_ry"]
    assert {p.id for p in row.participants} == {"atv.cpu", "atv.cuda", "cp2k.cpu"}


def test_h3_bloch_uks_row_uses_a_full_mesh_on_cpu_and_cuda():
    row = next(row for row in SPEC.rows if row.id == "gpw.h3-uks-kpoints.pbe")
    assert row.systems[0].spin == 1
    assert row.model["expected_electrons"] == 3
    assert row.model["k_mesh"] == [1, 1, 2]
    assert row.model["ngrids"] == 1
    assert row.model["stress_kind"] == "Analytical"
    assert {p.id for p in row.participants} == {"atv.cpu", "atv.cuda", "cp2k.cpu"}


def test_h3_bloch_uks_multigrid_keeps_the_single_grid_model():
    rows = {row.id: row for row in SPEC.rows}
    single = rows["gpw.h3-uks-kpoints.pbe"]
    multi = rows["gpw.h3-uks-kpoints-multigrid.pbe"]
    assert multi.systems[0].positions_angstrom == single.systems[0].positions_angstrom
    assert multi.systems[0].spin == single.systems[0].spin
    for key in ("cell_vectors_angstrom", "k_mesh", "cutoff_ry", "xc",
                "basis", "pseudopotential", "stress_kind", "expected_electrons"):
        assert multi.model[key] == single.model[key]
    assert multi.model["ngrids"] == 3
    assert multi.model["rel_cutoff"] == 96
    assert multi.checks == single.checks
    assert {p.id for p in multi.participants} == {"atv.cpu", "cp2k.cpu"}


def test_inversion_quadrature_checks_representatives_and_weights():
    row = next(r for r in SPEC.rows if r.id == "gpw.h3-uks-inversion-kpoints.pbe")
    expected = row.model["reference_quadrature"]
    output = """ BRILLOUIN| K-Point point group symmetrization ON
 BRILLOUIN| Restrict symmetry to inversion ON
 BRILLOUIN|     1   0.50000   0.00000   0.00000  -0.25000
 BRILLOUIN|     2   0.25000   0.00000   0.00000   0.00000
 BRILLOUIN|     3   0.25000   0.00000   0.00000   0.50000
"""
    adapters._check_cp2k_quadrature(output, expected, True)
    for wrong in (
        output.replace("1   0.50000", "1   0.25000"),
        output.replace("-0.25000", "-0.50000"),
        output.replace("to inversion ON", "to inversion OFF"),
    ):
        with pytest.raises(ScientificFailure):
            adapters._check_cp2k_quadrature(wrong, expected, True)


@pytest.mark.parametrize(("system", "mode", "count"), [
    ("h3-uks-full-four-kpoints", "full", 4),
    ("h3-uks-inversion-kpoints", "inversion", 3),
])
def test_native_generated_mesh_passes_reference_quadrature(monkeypatch, system, mode, count):
    row = next(r for r in SPEC.rows if r.id == f"gpw.{system}.pbe")
    assert row.model["k_mesh"] == [1, 1, 4]
    monkeypatch.setattr(adapters, "_binary", lambda *_: Path(__file__))

    def capture(binary, *, cwd, stdin, cuda):
        tokens = stdin.split()
        assert cuda == tokens[0].endswith(".cuda")
        start = tokens.index("gamma_centered") + 1
        assert tokens[start:start + 2] == [mode, str(count)]
        assert list(map(float, tokens[start + 2:])) == [
            v for point in row.model["reference_quadrature"] for v in point
        ]
        raise InterruptedError

    monkeypatch.setattr(adapters, "_run", capture)
    for participant in row.participants:
        if participant.role == "atv":
            with pytest.raises(InterruptedError):
                adapters.atv_adapter(row, row.systems[0], participant, 1)()


def test_check_qe_xc_requires_final_original_pw86_exchange():
    report = "Exchange-correlation= PW86PBE\n    ( 1 4 21 4 0 0 0)"
    adapters.check_qe_xc(report, "PW86PBE")
    for invalid in (
        report.splitlines()[0], report.replace("21", "13"), report + "\nExchange-correlation= PBE"
    ):
        with pytest.raises(ScientificFailure):
            adapters.check_qe_xc(invalid, "PW86PBE")


def test_pw_rows_take_the_deck_grid_only_where_declared():
    from benchmarks.periodic.bench_pw import SPEC as PW_SPEC

    rows = {row.id: row for row in PW_SPEC.rows}
    kb = rows["pw.nc-upf-kb-force.pbe"]
    assert kb.model["fft_grid"] == [60, 60, 60]
    assert kb.model["cutoff_ry"] == 48.0
    assert kb.model["nc_potentials"] == [(14, "upf", "tests/data/pw/Si_lda_nc.upf")]
    for row_id, row in rows.items():
        if row.capability == "dft.pw.blyp":
            assert [p.id for p in row.participants] == ["atv.cpu", "qe.cpu"]
            assert row.model["fft_grid"] == ([72] * 3 if row.systems[0].spin else [40] * 3)
            continue
        if row.capability == "dft.pw.pz81":
            assert row.model["fft_grid"] == [72, 72, 72]
            assert [p.id for p in row.participants] == ["atv.cpu", "atv.cuda", "qe.cpu"]
        cuda = next(p for p in row.participants if p.id == "atv.cuda")
        assert cuda.cpu_reference == "atv.cpu"
        if row_id != kb.id and row.capability != "dft.pw.pz81":
            assert row.model["fft_grid"] == [0, 0, 0]

@pytest.mark.parametrize("suffix", ["", " 0"])
def test_qe_local_functionals_require_matching_names_and_ids(suffix):
    pz = f"Exchange-correlation= PZ (1 1 0 0 0 0{suffix})"
    vwn = f"Exchange-correlation= SLA+VWN+NOGX+NOGC (1 2 0 0 0 0{suffix})"
    for name, valid, swapped in [("PZ81", pz, vwn), ("LSDA", vwn, pz)]:
        assert adapters.check_qe_xc(valid, name)
        for invalid in (swapped, valid.split("(")[0], valid.replace("(1 ", "(2 "),
                        valid.split("(")[0] + "(" + swapped.split("(")[1]):
            with pytest.raises(ScientificFailure):
                adapters.check_qe_xc(invalid, name)


def test_blyp_controls_match_inputs_and_select_distinct_xc():
    from benchmarks.periodic.pw_python import catalogue, deck_settings

    pairs = list(catalogue(blyp=True))
    assert [r.id for r, _ in pairs[::2]] == ["pw.si2-rks.blyp", "pw.h3-uks.blyp"]
    for (row, system), (pbe, control) in zip(pairs[::2], pairs[1::2], strict=True):
        assert system == control
        assert row.model["xc"] == "BLYP" and pbe.model["xc"] == "PBE"
        assert row.model["oracle_assets"] == pbe.model["oracle_assets"]
        assert deck_settings(row, system) == deck_settings(pbe, control)


@pytest.mark.parametrize("suffix", ["", " 0"])
def test_check_qe_xc_requires_final_blyp_ids(suffix):
    report = f"Exchange-correlation= BLYP (1 3 1 3 0 0{suffix})"
    assert adapters.check_qe_xc(report, "BLYP")
    for invalid in (
        report.split("(")[0], report.replace("3 1 3", "4 3 4"),
        report.replace("3", "3x"), report + "\nExchange-correlation= PBE",
    ):
        with pytest.raises(ScientificFailure):
            adapters.check_qe_xc(invalid, "BLYP")


def test_pw_pz81_controls_match_geometry_and_occupations():
    from benchmarks.periodic.bench_pw import SPEC as PW_SPEC

    rows = {r.id: r for r in PW_SPEC.rows}
    for system, z, electrons in [("al2-rks-local", 13, 6), ("h3-uks-local", 1, 3)]:
        pz = rows[f"pw.{system}.pz81"]
        vwn = rows[f"pw.{system}.lsda"]
        assert pz.systems == vwn.systems
        assert set(pz.systems[0].atomic_numbers) == {z}
        assert pz.model["expected_electrons"] == electrons
        for key in ("cell_vectors_angstrom", "oracle_assets", "cutoff_ry", "tol", "extra_bands",
                    "fermi_dirac", "degauss_ry", "mix_beta"):
            assert pz.model[key] == vwn.model[key]
    empty = rows["pw.h2-empty.pz81"]
    assert empty.systems[0].spin == 2
    assert not empty.model["fermi_dirac"]


def test_atv_observables_preserves_measured_population_and_checks_fixed_entropy():
    from benchmarks.periodic.bench_pw import SPEC as PW_SPEC

    row = next(r for r in PW_SPEC.rows if r.id == "pw.h2-empty.pz81")
    output = "ATV_PERIODIC_RESULT -1 " + " ".join(["0.2"] * 12) + "\n"
    output += "ATV_PW_OCCUPATIONS 1.999999999 0 2\n"
    assert atv_observables(output, row, row.systems[0])["electrons"] == 1.999999999
    for invalid in (output.replace("1.999999999", "1"), output.replace(" 0 2", " -0.1 2")):
        with pytest.raises(ScientificFailure):
            atv_observables(invalid, row, row.systems[0])


def test_cp2k_uks_levels_selects_signed_final_hartree_rows():
    output = """MO| ALPHA EIGENVALUES AND OCCUPATION NUMBERS AFTER SCF STEP 1
MO| 2 1 27 1
SCF run converged
MO| ALPHA EIGENVALUES AND OCCUPATION NUMBERS
MO| Index Eigenvalue [a.u.] Eigenvalue [eV] Occupation
MO| 1 -0.5 -13.6 1
MO| 2 -0.2 -5.4 1
MO| 3 0.1 2.7 0
MO| Sum: 2
MO| BETA EIGENVALUES AND OCCUPATION NUMBERS
MO| Index Eigenvalue [a.u.] Eigenvalue [eV] Occupation
MO| 1 -0.4 -10.9 1
MO| 2 -0.1 -2.7 0
MO| Sum: 1
"""
    data = adapters.cp2k_uks_levels(output)
    assert data["levels_hartree"] == [-0.2, -0.4, -0.1]
    assert data["mo_lines"][-1] == "MO| 2 -0.1 -2.7 0"
    for invalid in (
        output.replace("SCF run converged", "SCF run NOT converged"),
        output.replace("BETA", "ALPHA"),
        output + output[output.index("MO| BETA"):],
        output.replace("2 -0.1", "3 -0.1"),
        output.replace("-2.7 0", "-2.7 1"),
        output.replace("-0.4", "-1e999"),
        output.replace("MO| 2 -0.1 -2.7 0", ""),
    ):
        with pytest.raises(ScientificFailure):
            adapters.cp2k_uks_levels(invalid)


def test_atv_observables_reads_both_uks_spectra_before_stress():
    row = next(r for r in SPEC.rows if r.id == "gpw.h3-uks.pbe").model_copy(deep=True)
    row.model["uks_levels"] = True
    output = """ATV_UKS_RUN -1 -0.5 -0.2 0.1 -0.4 -0.1 0.2
ATV_UKS_FORCES -1 -0.5 -0.21 0.1 -0.41 -0.11 0.2
ATV_PERIODIC_RESULT -1 0 0 0 0 0 0 0 0 0 0 0 0
"""
    data = atv_observables(output, row, row.systems[0])
    assert data["run_levels_hartree"] == [-0.2, -0.4, -0.1]
    assert data["levels_hartree"] == [-0.21, -0.41, -0.11]
    for invalid in (
        output.replace("ATV_UKS_RUN", "ATV_UKS_FORCES"),
        output.replace("0.1 -0.4 ", "0.1 "),
        output.replace("-0.21", "nan"),
        output.replace("FORCES -1", "FORCES -2"),
    ):
        with pytest.raises(ScientificFailure):
            atv_observables(invalid, row, row.systems[0])


def test_cp2k_h3_plus_u_requires_complete_restored_spin_tables():
    output = """ DFT+U| Method MULLIKEN
 Angular quantum momentum number L: 0
 U(eff) = (U - J) value in [eV]: 1.000
 Orbital Basis Set SZV-GTH-PADE
 SCF run converged
 DFT+U energy: 9.99
 SCF run converged
 DFT+U energy: -0.123
"""
    for spin in (1, 2):
        output += f" DFT+U occupations of spin {spin} for the atoms of atomic kind 1: H\n"
        for atom in (1, 2, 3):
            output += f" {atom} 1 0.123 0.123\n Total 0.123 0.123\n"
    output += " ENERGY| -1.0\n NUMERICAL STRESS END\n ENERGY| -1.0\n"
    assert adapters.cp2k_h3_plus_u(output, "SZV-GTH-PADE") == {
        "eu_ha": -0.123, "occupations": [0.123] * 12,
    }
    for invalid in (output.replace(" 2 1 ", " 1 1 "), output.replace(" Total", " Missing"),
                    output.replace("spin 2", "spin 1"), output.replace("-1.0", "-1.1", 1)):
        with pytest.raises(ScientificFailure):
            adapters.cp2k_h3_plus_u(invalid, "SZV-GTH-PADE")


def test_gpw_mt_acceptance_covers_isolated_water_decks():
    rows = {
        Path(row.model["oracle_input"]).stem: row
        for row in SPEC.rows
        if row.systems[0].id == "gpw-mt-product-boundary"
    }
    assert set(rows) == {"h2o_forces_mt", "lower", "upper", "corner", "padded", "cluster"}
    for name, row in rows.items():
        system = row.systems[0]
        assert "acceptance" in system.tiers and "smoke" not in system.tiers
        assert system.atomic_numbers == [8, 1, 1] * (4 if name == "cluster" else 1)
        assert row.model["cell_vectors_angstrom"][0][0] == (12 if name in {"cluster", "padded"} else 10)
        assert row.model["nonperiodic"] and row.model["stress_kind"] is None
        assert {p.id for p in row.participants if p.required} == {"atv.cpu", "cp2k.cpu"}
        assert {c.observable: c.atol for c in row.checks} == {
            "energy_hartree": 1e-3, "forces_hartree_per_bohr": 1e-3,
        }
    assert rows["corner"].systems[0].positions_angstrom[0] == [2.5] * 3


def test_periodic_water_uses_displaced_cp2k_geometry_after_build():
    row, = (r for r in SPEC.rows if r.id == "gpw.water.pbesol")
    system, = row.systems
    assert system.id == "water" and system.tiers == ["performance"]
    assert system.atomic_numbers == [8, 1, 1] * 8
    assert {p.id for p in row.participants} == {"atv.cpu", "cp2k.cpu"}
    assert row.model["stress_kind"] == "Numerical"
    assert row.model["ngrids"] == 1 and row.model["cutoff_ry"] == 80
    cell_x = row.model["cell_vectors_angstrom"][0][0]
    target = system.positions_angstrom[0][0]
    seed = target + row.model["first_atom_seed_shift_bohr"] * adapters.BOHR_IN_ANGSTROM
    assert seed == pytest.approx(2 * adapters.BOHR_IN_ANGSTROM)
    assert target + cell_x == pytest.approx(1.95 * adapters.BOHR_IN_ANGSTROM)
