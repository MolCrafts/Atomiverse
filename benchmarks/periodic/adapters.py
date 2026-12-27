"""Run a fresh public ATV solve or live independent oracle in each sample."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING

from benchmarks.framework.provenance import file_hash
from benchmarks.periodic.cases import QE_LOCAL_XC
from benchmarks.scf.hf import (
    BOHR_IN_ANGSTROM,
    HARTREE_IN_EV,
    BindingMissing,
    NotConverged,
    ScientificFailure,
)

if TYPE_CHECKING:
    from benchmarks.framework.specification import Participant, Row, System

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
TRIPLE = rf"({NUMBER})\s+({NUMBER})\s+({NUMBER})"
STRESS_AU_IN_EV_ANG3 = HARTREE_IN_EV / BOHR_IN_ANGSTROM**3


def _number(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def _required(pattern: str, output: str, label: str) -> re.Match:
    match = re.search(pattern, output, re.MULTILINE)
    if match is None:
        raise ScientificFailure(f"Missing {label} in engine output")
    return match


def _observables(energy: float, forces: list, stress: list, n: int, lanes: int) -> dict:
    if (
        len(forces) != n
        or any(len(f) != 3 for f in forces)
        or len(stress) != lanes
        or not all(
            math.isfinite(x) for x in [energy, *stress, *(x for f in forces for x in f)]
        )
    ):
        raise ScientificFailure(
            "Incomplete or nonfinite energy/full-force/stress output"
        )
    return {
        "energy_hartree": energy,
        "forces_hartree_per_bohr": forces,
        "stress": stress,
    }


def check_qe_xc(output: str, xc: str) -> str:
    """Validate the final XC report, including numeric IDs for local XC and PW86PBE."""
    xc = QE_LOCAL_XC.get(xc.upper(), xc.upper())
    reports = re.findall(r"Exchange-correlation\s*=\s*(\S+(?:\s*\([^)]*\))?)", output, re.IGNORECASE)
    if not reports or reports[-1].split()[0].upper() != xc:
        raise ScientificFailure(f"Expected final QE functional {xc}, got {reports[-1:]}")
    report = reports[-1].strip()
    # QE 7.6 XClib/qe_dft_list.f90 (iexch, icorr, igcx, igcc, imeta, imetac).
    ids = {
        "BLYP": [1, 3, 1, 3, 0, 0],
        "PW86PBE": [1, 4, 21, 4, 0, 0],
        "PBE": [1, 4, 3, 4, 0, 0],
        "PZ": [1, 1, 0, 0, 0, 0],
        "SLA+VWN+NOGX+NOGC": [1, 2, 0, 0, 0, 0],
    }
    if xc in ids and (xc != "PBE" or "(" in report):
        actual = report.partition("(")[2].removesuffix(")").split()
        if not all(i.isdecimal() for i in actual):
            raise ScientificFailure(f"Malformed QE functional IDs in {report}")
        actual = list(map(int, actual))
        if actual not in (ids[xc], [*ids[xc], 0]):
            raise ScientificFailure(f"Unexpected QE functional IDs in {report}")
    return " ".join(report.split())


def qe_observables(
    output: str, system: System, *, fermi_dirac: bool, mp1: bool = False,
    metadata: dict | None = None,
    population: bool = False,
) -> tuple[str, dict]:
    version = _required(r"Program PWSCF\s+v\.\s*(\S+)", output, "QE version")[1]
    if "convergence has been achieved" not in output or "JOB DONE." not in output:
        raise NotConverged("QE did not finish a converged SCF")
    # The smearing kind is printed once in the setup summary, before the SCF.
    mp_header = "Methfessel-Paxton smearing" in output
    if population:
        counts = re.findall(rf"number of electrons\s*=\s*({NUMBER})(?=\s|$)", output, re.MULTILINE)
        if len(counts) != 1:
            raise ScientificFailure("Expected one QE electron count")
    # Earlier SCF iterations can have a different moment and entropy.
    output = output[output.rfind("\n!") + 1:]
    energy = _number(
        _required(
            rf"^!\s+total energy\s*=\s*({NUMBER})\s+Ry", output, "QE total energy"
        )[1]
    )
    if mp1 and (fermi_dirac or version != "7.6"):
        raise ScientificFailure("MP1 requires QE 7.6 and excludes FD")
    if mp1 and not mp_header:
        raise ScientificFailure("Expected a QE MP1 occupation table")
    if fermi_dirac or mp1:
        entropy = _number(
            _required(
                rf"smearing contrib\.\s*\(-TS\)\s*=\s*({NUMBER})",
                output,
                "QE entropy term",
            )[1]
        )
        if not math.isfinite(entropy) or (fermi_dirac and entropy >= -1e-5):
            raise ScientificFailure("QE reference has no nontrivial smearing energy")
    if system.spin:
        moment = _number(
            _required(
                rf"total magnetization\s*=\s*({NUMBER})", output, "QE magnetization"
            )[1]
        )
        if abs(moment) <= 0.1:
            raise ScientificFailure("QE reference collapsed to a different spin state")
    if metadata is not None:
        metadata.update(entropy_ry=entropy if fermi_dirac or mp1 else 0.0,
                        magnetization=moment if system.spin else 0.0)
    force_header = _required(
        r"Forces acting on atoms \(cartesian axes, Ry/au\):",
        output,
        "QE Ry/Bohr forces",
    )
    force_table = re.split(
        r"\n[ \t]*(?:\n|The |Total force|Computing stress)",
        output[force_header.end() :].lstrip(),
        maxsplit=1,
    )[0]
    rows = re.findall(
        rf"^[ \t]*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*{TRIPLE}\s*$",
        force_table,
        re.MULTILINE,
    )
    n = len(system.atomic_numbers)
    if [int(row[0]) for row in rows] != list(range(1, n + 1)):
        raise ScientificFailure("QE force rows do not match all ordered atoms")
    forces = [[_number(v) / 2 for v in row[1:]] for row in rows]
    if max(abs(v) for row in forces for v in row) <= 1e-3:
        raise ScientificFailure("QE force reference is trivial")
    stress_header = _required(
        r"total\s+stress\s+\(Ry/bohr\*\*3\)[^\n]*\n", output, "QE stress tensor"
    )
    tensor = [
        [_number(value) / 2 for value in line.split()[:3]]
        for line in output[stress_header.end() :].splitlines()[:3]
    ]
    if len(tensor) != 3 or any(len(row) != 3 for row in tensor):
        raise ScientificFailure("QE did not print all three stress rows")
    stress = [
        tensor[i][j] * STRESS_AU_IN_EV_ANG3
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    ]
    observed = _observables(energy / 2, forces, stress, n, 6)
    if population:
        observed["electrons"] = _number(counts[0])
    if system.spin:
        observed["magnetization"] = moment
    if mp1 or fermi_dirac:
        observed["entropy_energy_ry"] = entropy
    return version, observed


def check_cp2k_grid_levels(
    output: str, cutoffs_ry: list[float], rel_cutoff_ry: float, *, coarsest_products_only: bool = False
) -> None:
    """Check the grid energies and Gaussian assignment cutoff printed in Hartree."""
    levels = len(cutoffs_ry)
    count = _required(r"QS\| Number of grid levels:[ \t]+(\d+)", output, "CP2K grid count")
    if levels < 1 or int(count[1]) != levels:
        raise ScientificFailure("CP2K grid count differs from the input")
    density = _required(
        rf"QS\| Density cutoff \[a\.u\.\]:[ \t]+({NUMBER})", output, "CP2K density cutoff"
    )
    relative = _required(
        rf"QS\| Relative density cutoff \[a\.u\.\]:[ \t]+({NUMBER})",
        output, "CP2K relative density cutoff",
    )
    # CP2K prints the two QS cutoffs to one decimal place in Hartree.
    if abs(_number(density[1]) - cutoffs_ry[0] / 2) > 0.050000001:
        raise ScientificFailure("CP2K density cutoff differs from the expected grid")
    if abs(_number(relative[1]) - rel_cutoff_ry / 2) > 0.050000001:
        raise ScientificFailure("CP2K relative density cutoff differs from the input")
    if levels == 1:
        return  # CP2K only reports Gaussian assignment counts for multigrids.
    reports = re.findall(
        rf"^[ \t]*count for grid[ \t]+(\d+):[ \t]+(\d+)[ \t]+cutoff \[a\.u\.\][ \t]+({NUMBER})",
        output, re.MULTILINE,
    )
    if not reports or len(reports) % levels:
        raise ScientificFailure("Missing or incomplete CP2K grid levels")
    coarsest_products_only = coarsest_products_only or rel_cutoff_ry <= 0
    occupied = set()
    for index, (level, count, energy) in enumerate(reports):
        expected_index = index % levels
        if int(level) != expected_index + 1:
            raise ScientificFailure("CP2K grid levels are missing or out of order")
        if abs(_number(energy) - cutoffs_ry[expected_index] / 2) > 0.005000001:
            raise ScientificFailure(f"CP2K cutoff differs on grid {level}")
        if int(count) > 0:
            occupied.add(int(level))
        if coarsest_products_only and (int(count) > 0) != (int(level) == levels):
            raise ScientificFailure("Expected CP2K products only on the coarsest grid")
    if not coarsest_products_only and len(occupied) < 2:
        raise ScientificFailure("CP2K multigrid used fewer than two levels")


def _check_cp2k_quadrature(output: str, expected: list, inversion_only: bool) -> None:
    from benchmarks.framework.comparison import compare_values

    symmetry = "ON" if inversion_only else "OFF"
    _required(rf"BRILLOUIN\| K-Point point group symmetrization[ \t]+{symmetry}",
              output, "CP2K symmetry setting")
    if inversion_only:
        _required(r"BRILLOUIN\| Restrict symmetry to inversion[ \t]+ON",
                  output, "CP2K inversion-only reduction")
    table = re.findall(rf"^ BRILLOUIN\|[ \t]+\d+[ \t]+({NUMBER})[ \t]+{TRIPLE}[ \t]*$",
                       output, re.MULTILINE)
    actual = [[_number(value) for value in point] for point in table]
    if not compare_values(actual, expected, 5e-6, 0)["pass"]:
        raise ScientificFailure("CP2K fractional k points or weights differ from the reference")


def cp2k_uks_levels(output: str) -> dict:
    """Read final H3 alpha 2, beta 1 and beta 2 in Ha, excluding SCF iterations."""
    if output.count("SCF run converged") != 1 or "NUMERICAL STRESS" in output:
        raise ScientificFailure("Expected one unstrained UKS SCF")
    final = output.split("SCF run converged")[1]
    blocks = re.split(
        r"^[ \t]*MO\| (ALPHA|BETA) EIGENVALUES AND OCCUPATION NUMBERS[ \t]*$",
        final, flags=re.MULTILINE,
    )
    if blocks[1::2] != ["ALPHA", "BETA"]:
        raise ScientificFailure("Missing or ambiguous final UKS spin blocks")
    lines = []
    levels = []
    for block, occupied in zip(blocks[2::2], (2, 1), strict=True):
        table, end, _ = block.partition("MO| Sum:")
        rows = [line for line in table.splitlines() if re.match(r"\s*MO\|\s+\d", line)]
        if not end or len(rows) != occupied + 1 or "Eigenvalue [a.u.]" not in table:
            raise ScientificFailure("Incomplete CP2K orbital table")
        for index, line in enumerate(rows, 1):
            row = re.fullmatch(rf"\s*MO\|\s+{index}\s+{TRIPLE}\s*", line)
            if not row:
                raise ScientificFailure("Invalid CP2K orbital index or value")
            ha, ev, occupation = map(_number, row.groups())
            if not math.isfinite(ha) or not math.isfinite(ev) or occupation != (index <= occupied):
                raise ScientificFailure("Invalid CP2K orbital energy or occupation")
            if index == occupied or (occupied == 1 and index == 2):
                levels.append(ha)
            lines.append(line)
    return {"levels_hartree": levels, "mo_lines": lines}


def cp2k_h3_plus_u(output: str, basis: str) -> dict:
    """Read unscaled s diagonals and totals in spin, atom, shell order."""
    for pattern in (
        r"DFT\+U\| Method\s+MULLIKEN",
        r"Angular quantum momentum number L:\s+0",
        r"U\(eff\).*\[eV\]:\s+1\.000",
        rf"Orbital Basis Set\s+{basis}",
    ):
        if not re.search(pattern + "$", output, re.MULTILINE):
            raise ScientificFailure(pattern)
    # The last SCF inside numerical stress restores the original cell.
    before, marker, after = output.partition("NUMERICAL STRESS END")
    _, converged, final = before.rpartition("SCF run converged")
    if not marker or not converged or "SCF run NOT converged" in output:
        raise ScientificFailure("Missing converged restored cell")
    totals = re.findall(r"^ +ENERGY\|(.+)$", final + after, re.MULTILINE)
    if len(totals) != 2 or totals[0] != totals[1]:
        raise ScientificFailure("Restored cell energy mismatch")
    eu = re.findall(rf"DFT\+U energy:[ \t]+({NUMBER})$", final, re.MULTILINE)
    if len(eu) != 1:
        raise ScientificFailure("Expected one restored DFT+U energy")
    tables = re.split(
        r"DFT\+U occupations of spin (\d+) for the atoms of atomic kind 1: H", final
    )
    if tables[1::2] != ["1", "2"]:
        raise ScientificFailure("Expected two spin blocks")
    shells = {"SZV-GTH-PADE": 1, "DZV-GTH-PADE": 2}[basis]
    occupations = []
    for table in tables[2::2]:
        rows = re.findall(
            r"^ +([1-9]\d* +\d+|Total) +([-\d.]+) +([-\d.]+)$", table, re.MULTILINE
        )
        keys = [key.split() for key, _, _ in rows]
        expected = []
        for atom in range(1, 4):
            expected.extend([[str(atom), str(i)] for i in range(1, shells + 1)])
            expected.append(["Total"])
        if keys != expected or any(float(q) != float(t) for _, q, t in rows):
            raise ScientificFailure("Incomplete or inconsistent s occupations")
        occupations.extend(float(q) for _, q, _ in rows)
    return {"eu_ha": _number(eu[0]), "occupations": occupations}


def cp2k_observables(
    output: str, system: System, *, stress_kind: str | None
) -> tuple[str, dict]:
    version = _required(
        r"CP2K\| version string:\s+CP2K version\s+(\S+)", output, "CP2K version"
    )[1]
    if (
        "SCF run converged" not in output
        or "SCF run NOT converged" in output
        or "PROGRAM ENDED AT" not in output
    ):
        raise NotConverged("CP2K did not finish all reference SCFs")
    # CP2K prints energies for the strained cells before the final reference.
    final = output
    if stress_kind == "Numerical":
        end = _required(r"NUMERICAL STRESS END", output, "end of CP2K strain work")
        final = output[end.end() :]
    energy = _number(
        _required(
            rf"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+({NUMBER})",
            final,
            "CP2K unstrained total energy",
        )[1]
    )
    if system.spin:
        counts = re.findall(
            r"Number of electrons:[ \t]+(\d+)[ \t]*$", output, re.MULTILINE
        )
        if not counts or counts != ["2", "1"] * (len(counts) // 2):
            raise ScientificFailure(
                "CP2K UKS reference did not retain 2 alpha / 1 beta"
            )
    force_header = _required(
        r"FORCES\| Atomic forces \[hartree/bohr\]", final, "CP2K Ha/Bohr forces"
    )
    force_table = final[force_header.end() :].split("FORCES| Sum", 1)[0]
    rows = re.findall(
        rf"^[ \t]*FORCES\|[ \t]+(\d+)[ \t]+{TRIPLE}[ \t]+{NUMBER}[ \t]*$",
        force_table,
        re.MULTILINE,
    )
    n = len(system.atomic_numbers)
    if [int(row[0]) for row in rows] != list(range(1, n + 1)):
        raise ScientificFailure("CP2K force rows do not match all ordered atoms")
    forces = [[_number(v) for v in row[1:]] for row in rows]
    if stress_kind is None:
        # Unstrained companion deck for the H3 UKS orbital pins.
        data = _observables(energy, forces, [], n, 0)
        del data["stress"]
        if system.spin:
            data.update(cp2k_uks_levels(output))
        return version, data
    stress_header = _required(
        rf"STRESS\|\s+{stress_kind} stress tensor \[bar\]", final, "CP2K stress"
    )
    stress_table = final[stress_header.end() :].split("STRESS| 1/3 Trace", 1)[0]
    rows = re.findall(
        rf"^[ \t]*STRESS\|\s+([xyz])\s+{TRIPLE}\s*$", stress_table, re.MULTILINE
    )
    if [row[0] for row in rows] != list("xyz"):
        raise ScientificFailure(
            "CP2K did not print the ordered stress tensor"
        )
    stress = [
        _number(row[i + 1]) * 1e-4 / 160.2176634 / STRESS_AU_IN_EV_ANG3
        for i, row in enumerate(rows)
    ]
    return version, _observables(energy, forces, stress, n, 3)


def _binary(variable: str, default: str) -> Path:
    requested = os.environ.get(variable, default)
    resolved = shutil.which(requested)
    if resolved is None:
        raise BindingMissing(
            f"Set {variable} to the executable (could not find {requested})"
        )
    return Path(resolved).resolve()


def _run(
    binary: Path, *, cwd: Path, args: tuple[str, ...] = (), stdin: str | None = None,
    cuda: bool = False,
) -> str:
    # Stage input so writing a deck cannot block the reader of engine output.
    with (TemporaryFile(mode="w+", dir=cwd) if stdin is not None else nullcontext()) as source:
        if source is not None:
            source.write(stdin)
            source.seek(0)
        lines = []
        with subprocess.Popen(
            [str(binary), *args], cwd=cwd, stdin=source, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        ) as run:
            assert run.stdout is not None
            for line in run.stdout:
                sys.stderr.write(line)
                sys.stderr.flush()
                lines.append(line)
    if cuda and run.returncode == 69:
        raise BindingMissing(f"{binary.name} was built without CUDA support")
    if run.returncode:
        raise ScientificFailure(
            f"{binary.name} exited {run.returncode}; see engine log"
        )
    return "".join(lines)


def atv_observables(output: str, row: Row, system: System) -> dict:
    from benchmarks.framework.comparison import compare_values

    n = len(system.atomic_numbers)
    lanes = len(row.model["stress_components"])

    def parse(record: str) -> dict:
        values = [_number(x) for x in _required(
            rf"^{record} ([^\n]+)$", output, record
        )[1].split()]
        if shells := row.model.get("plus_u_shells"):
            eu = values.pop(1)
            blocks = values[1 + 3 * n:]
            if len(blocks) != 2 * n * shells**2 or not all(map(math.isfinite, [eu, *blocks])):
                raise ScientificFailure("Invalid net Mulliken blocks")
            occupations = []
            for spin in range(2):
                for atom in range(n):
                    start = (2 * atom + spin) * shells**2
                    diag = [blocks[start + i * (shells + 1)] for i in range(shells)]
                    occupations.extend([*diag, sum(diag)])
            forces = [values[1 + 3 * i : 4 + 3 * i] for i in range(n)]
            obs = _observables(values[0], forces, [], n, 0)
            del obs["stress"]
            return dict(obs, eu_ha=eu, occupations=occupations)
        if len(values) != 1 + 3 * n + lanes:
            raise ScientificFailure("ATV result has the wrong number of observables")
        forces = [values[1 + 3 * i : 4 + 3 * i] for i in range(n)]
        return _observables(values[0], forces, values[1 + 3 * n :], n, lanes)

    observables = parse("ATV_PERIODIC_RESULT")
    if row.model.get("xc") in QE_LOCAL_XC:
        match = _required(rf"^ATV_PW_OCCUPATIONS {TRIPLE}$", output, "PW occupations")
        count, entropy, moment = map(_number, match.groups())
        observables["electrons"] = count
        if not math.isfinite(count) or abs(count - row.model["expected_electrons"]) > 1e-8:
            raise ScientificFailure("Incorrect PW electron count")
        if row.model["fermi_dirac"]:
            observables["entropy_energy_ry"] = entropy
        elif entropy != 0:
            raise ScientificFailure("Nonzero entropy for fixed occupations")
        if system.spin:
            observables["magnetization"] = moment
    if row.model.get("uks_levels"):
        for source in ("RUN", "FORCES"):
            records = re.findall(rf"^ATV_UKS_{source} (.+)$", output, re.MULTILINE)
            if len(records) != 1:
                raise ScientificFailure(f"Expected one UKS {source} spectrum")
            values = [_number(v) for v in records[0].split()]
            bands = (len(values) - 1) // 2
            if bands < 2 or len(values) != 1 + 2 * bands or not all(map(math.isfinite, values)):
                raise ScientificFailure("Invalid UKS spectrum")
            if not compare_values(values[0], observables["energy_hartree"], 1e-10, 0)["pass"]:
                raise ScientificFailure("UKS spectrum and force energies disagree")
            key = "run_levels_hartree" if source == "RUN" else "levels_hartree"
            observables[key] = [values[2], values[bands + 1], values[bands + 2]]
    if any(row.model.get("first_atom_image", ())):
        translated = parse("ATV_PERIODIC_TRANSLATED")
        for check in row.checks:
            key = check.observable
            if key in translated and not compare_values(
                translated[key], observables[key], check.atol, check.rtol
            )["pass"]:
                raise ScientificFailure(f"Periodic translation changed {key}")
        observables.update({f"translated_{key}": value for key, value in translated.items()})
    if row.model.get("first_atom_seed_shift_bohr"):
        initial = parse("ATV_PERIODIC_INITIAL")
        for check in row.checks:
            key = check.observable
            if compare_values(
                observables[key], initial[key], check.atol, check.rtol
            )["pass"]:
                raise ScientificFailure(f"Displaced geometry did not change {key}")
    return observables


def atv_adapter(row: Row, system: System, participant: Participant, threads: int):
    from benchmarks.periodic.cases import ROOT

    cuda = participant.backend == "cuda"
    binary = (
        _binary("ATV_BENCH_PERIODIC_CUDA", "atv_periodic_dft_cuda")
        if cuda
        else _binary("ATV_BENCH_PERIODIC", str(ROOT / "build/bin/atv_periodic_dft"))
    )
    identity = file_hash(binary)
    model = row.model
    pw = model["method"] == "pw"

    def run():
        n = len(system.atomic_numbers)
        header = [
            model[key]
            for key in (
                "method",
                "xc",
                "cutoff_ry",
                "tol",
                "max_iter",
            )
        ]
        defaults = model.get("default_grid_controls", ())
        default_grid = ("CUTOFF" in defaults and "NGRIDS" in defaults
                        and not model["subgrid_cutoffs_ry"])
        if default_grid:
            header[2] = "default"
        if cuda:
            header[0] += ".cuda"
        controls = (
            ("expected_electrons", "degauss_ry", "extra_bands", "mix_beta")
            if pw
            else (
                "pseudopotential",
                "basis",
                "eps_default",
                "diis_depth",
                "strain_step",
            )
        )
        tokens = [
            *header,
            system.spin,
            n,
            *(x for vector in model["cell_vectors_angstrom"] for x in vector),
            *(
                value
                for z, mass, r in zip(
                    system.atomic_numbers,
                    model["atomic_masses_amu"],
                    system.positions_angstrom,
                    strict=True,
                )
                for value in (z, mass, *r)
            ),
            *(model[key] for key in controls),
        ]
        with TemporaryDirectory(prefix="atv-periodic-") as directory:
            scratch = Path(directory)
            if pw:
                potentials = model["nc_potentials"]
                tokens.extend((int(model["fermi_dirac"]), len(potentials)))
                for z, kind, source in potentials:
                    name = source
                    if kind == "upf":
                        name = Path(source).name
                        staged = scratch / name
                        shutil.copyfile(ROOT / source, staged)
                        if file_hash(staged) != model["oracle_assets"][source]:
                            raise ScientificFailure(f"NC asset changed: {name}")
                    tokens.extend((z, kind, name))
                tokens.extend(model["fft_grid"])
            else:
                if not default_grid:
                    tokens.append(model["ngrids"])
                tokens.extend((
                    "default" if "REL_CUTOFF" in defaults else model["rel_cutoff"],
                    "default" if "PROGRESSION_FACTOR" in defaults else model["progression_factor"],
                ))
                subgrids = model["subgrid_cutoffs_ry"]
                tokens.extend((int(model["commensurate"]), len(subgrids), *subgrids))
                tokens.extend(model["k_mesh"])
                tokens.append(model["expected_electrons"])
                tokens.extend(model["first_atom_image"])
                tokens.append(model["first_atom_seed_shift_bohr"])
                if model.get("uks_levels"):
                    tokens.append("levels")
                if "plus_u_shells" in model:
                    tokens.extend(("plus_u", "net", model["u_minus_j_ev"]))
                if points := model.get("explicit_kpoints"):
                    tokens.extend(("general", len(points)))
                    tokens.extend(value for point in points for value in point)
                elif model.get("k_gamma_centered", False):
                    tokens.append("gamma_centered")
                if quadrature := model.get("reference_quadrature"):
                    tokens.extend(("inversion" if model["inversion_only"] else "full", len(quadrature)))
                    tokens.extend(value for point in quadrature for value in point)
            text = " ".join(map(str, tokens)) + "\n"
            output = _run(binary, cwd=scratch, stdin=text, cuda=cuda)
        return {
            "observables": atv_observables(output, row, system),
            "metadata": {
                "binary_path": str(binary),
                "binary_sha256": identity,
                "requested_threads": threads,
                "engine": participant.engine,
                "native_input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            },
        }

    return run


def oracle_adapter(
    row: Row, system: System, participant: Participant, threads: int, *, population=False
):
    from benchmarks.periodic.cases import ROOT

    qe = participant.engine == "qe"
    if qe:
        binary = _binary("ATV_BENCH_PW_X", "pw.x")
    else:
        default = shutil.which("cp2k.psmp") or "cp2k"
        binary = _binary("ATV_BENCH_CP2K", default)
    identity = file_hash(binary)
    model = row.model
    source = ROOT / model["oracle_input"]
    if file_hash(source) != model["oracle_input_sha256"]:
        raise ScientificFailure("Archived oracle input changed after declaration")
    deck = source.read_text()
    assets = {ROOT / name: sha for name, sha in model["oracle_assets"].items()}
    if not qe:
        data = Path(
            os.environ.get("CP2K_DATA_DIR", binary.parent.parent / "share/cp2k/data")
        )
        for key, name in (
            ("BASIS_SET_FILE_NAME", model["basis_set_file"]),
            ("POTENTIAL_FILE_NAME", "GTH_POTENTIALS"),
        ):
            path = data / name
            if not path.is_file():
                raise BindingMissing(
                    f"Set CP2K_DATA_DIR to the directory containing {name}"
                )
            deck, count = re.subn(
                rf"^([ \t]*{key})[ \t]+\S+[ \t]*$",
                rf"\1 {name}",
                deck,
                flags=re.MULTILINE,
            )
            if count != 1:
                raise ScientificFailure(f"Expected exactly one CP2K {key} directive")
            assets[path] = file_hash(path)

    def run():
        with TemporaryDirectory(prefix=f"atv-{participant.engine}-") as directory:
            scratch = Path(directory)
            for path, expected in assets.items():
                staged = scratch / path.name
                shutil.copyfile(path, staged)
                if file_hash(staged) != expected:
                    raise ScientificFailure(
                        f"Oracle asset changed during execution: {path.name}"
                    )
            (scratch / source.name).write_text(deck)
            output = _run(
                binary, cwd=scratch, args=("-in" if qe else "-i", source.name)
            )
        details = {}
        if qe:
            details["xc"] = check_qe_xc(output, model["xc"])
            version, observables = qe_observables(
                output, system, fermi_dirac=model["fermi_dirac"],
                population=model["xc"] in QE_LOCAL_XC or population,
                metadata=details,
            )
            details["iterations"] = int(_required(
                r"convergence has been achieved in\s+(\d+)", output, "QE iterations"
            )[1])
            details["bands"] = int(_required(
                r"number of Kohn-Sham states=\s*(\d+)", output, "QE bands"
            )[1])
            details["fft_grid"] = list(map(int, _required(
                r"Dense\s+grid:.*FFT dimensions:\s*\(\s*(\d+),\s*(\d+),\s*(\d+)\s*\)",
                output, "QE FFT grid"
            ).groups()))
        else:
            version, observables = cp2k_observables(
                output, system, stress_kind=model["stress_kind"]
            )
            if model.get("nonperiodic") is False:
                details["iterations"] = [
                    int(n) for n in re.findall(r"SCF run converged in\s+(\d+)", output)
                ]
            if "plus_u_shells" in model:
                observables.update(cp2k_h3_plus_u(output, model["basis"]))
                del observables["stress"]
            nx, ny, nz = model["k_mesh"]
            points = model.get("explicit_kpoints", [])
            expected_count = len(points) if points else nx * ny * nz
            if points or expected_count > 1:
                count = _required(
                    r"BRILLOUIN\| List of Kpoints \[2 Pi/Bohr\][ \t]+(\d+)",
                    output, "CP2K k-point count"
                )
                quadrature = model.get("reference_quadrature")
                if int(count[1]) != (len(quadrature) if quadrature else expected_count):
                    raise ScientificFailure("CP2K k-point count differs from the requested mesh")
                if quadrature:
                    _check_cp2k_quadrature(output, quadrature, model["inversion_only"])
                if points:
                    _required(r"BRILLOUIN\| K-point scheme[ \t]+General", output,
                              "CP2K explicit k-point scheme")
                    rows = re.findall(rf"BRILLOUIN\|[ \t]+\d+[ \t]+({NUMBER})[ \t]+{TRIPLE}",
                                      output)[:expected_count]
                    total = sum(point[3] for point in points)
                    expected = [[w / total, x, y, z] for x, y, z, w in points]
                    if len(rows) != expected_count or any(
                        abs(_number(actual) - target) > 5.1e-6
                        for row, values in zip(rows, expected)
                        for actual, target in zip(row, values)
                    ):
                        raise ScientificFailure("CP2K explicit k points or weights differ")
                if model.get("k_gamma_centered", False):
                    _required(r"BRILLOUIN\| Gamma-centered k-point mesh[ \t]+ON",
                              output, "CP2K Gamma-centered mesh")
            if model["commensurate"] and model["ngrids"] > 1:
                # Read the initial cell, before numerical stress applies strains.
                points = re.findall(
                    r"PW_GRID\|\s+Bounds\s+(\d+)\s+-?\d+\s+-?\d+\s+Points:\s+(\d+)",
                    output,
                )[:3 * model["ngrids"]]
                axes = [int(axis) for axis, _ in points]
                sizes = [int(n) for _, n in points]
                if axes != [1, 2, 3] * model["ngrids"] or any(
                    fine != 2 * coarse for fine, coarse in zip(sizes, sizes[3:])
                ):
                    raise ScientificFailure("CP2K did not use nested commensurate grids")
            if model["subgrid_cutoffs_ry"]:
                cutoffs_ry = [model["cutoff_ry"], *model["subgrid_cutoffs_ry"]]
            else:
                ratio = 4 if model["commensurate"] else model["progression_factor"]
                cutoffs_ry = [
                    model["cutoff_ry"] / ratio ** level
                    for level in range(model["ngrids"])
                ]
            check_cp2k_grid_levels(
                output, cutoffs_ry, model["rel_cutoff"],
                coarsest_products_only=model.get("coarsest_products_only", False),
            )
            if any(model["first_atom_image"]):
                # Both native coordinate representations describe this CP2K cell.
                observables |= {
                    f"translated_{key}": value for key, value in observables.items()
                }
        if version != model["oracle_version"]:
            raise ScientificFailure(
                f"Expected {participant.engine} {model['oracle_version']}, got {version}"
            )
        return {
            "observables": observables,
            "metadata": {
                "binary_path": str(binary),
                "binary_sha256": identity,
                "engine": participant.engine,
                "engine_version": version,
                "requested_threads": threads,
                **details,
                "archived_input_sha256": model["oracle_input_sha256"],
                "executed_input_sha256": hashlib.sha256(deck.encode()).hexdigest(),
                "asset_sha256": {path.name: sha for path, sha in assets.items()},
            },
        }

    return run


def water_adapter(row: Row, system: System, participant: Participant, threads: int):
    """Run a fresh mixed-species GPW calculation through the public binding."""
    import molpy
    import numpy as np
    from atomiverse import gpw

    model = row.model
    binary = Path(sys.modules[gpw.GpwDft.__module__].__file__)
    identity = file_hash(binary)

    def run():
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box.ortho(np.diag(model["cell_vectors_angstrom"]).tolist())
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array(system.atomic_numbers, dtype=np.uint32))
        atoms.insert("mass", np.array(model["atomic_masses_amu"]))
        for axis, values in zip("xyz", zip(*system.positions_angstrom), strict=True):
            atoms.insert(axis, np.array(values))
        frame["atoms"] = atoms
        method = gpw.GpwDft(
            [gpw.Kind(z, model["basis"], pp) for z, pp in model["potentials"]],
            model["cutoff_ry"], model["xc"], nonperiodic=model["nonperiodic"],
            ngrids=model["ngrids"], rel_cutoff=model["rel_cutoff"],
            eps_default=model["eps_default"], tol=model["tol"], residual_tol=model["tol"],
            max_iter=model["max_iter"], mix=model["mix"],
        )
        if not model["nonperiodic"]:
            # Build at the seed, then use the exact CP2K coordinates for all three calls.
            target = system.positions_angstrom[0][0]
            frame["atoms"]["x"][0] = target + model["first_atom_seed_shift_bohr"] * BOHR_IN_ANGSTROM
            method.build(frame)
            frame["atoms"]["x"][0] = target
            energy = method.run(frame)
            if not energy.converged:
                raise NotConverged("Periodic water GPW SCF did not converge")
            iterations = [energy.iters]
            total = energy.e_total
            forces = method.forces(frame) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
            iterations.append(method.last_result.iters)
            stress = method.stress(frame)[:3] / STRESS_AU_IN_EV_ANG3
            iterations.append(method.last_result.iters)
            return {
                "observables": _observables(total, forces.tolist(), stress.tolist(), len(system.atomic_numbers), 3),
                "metadata": {
                    "binary_path": str(binary), "binary_sha256": identity,
                    "engine": participant.engine, "requested_threads": threads,
                    "iterations": iterations,
                },
            }
        method.build(frame)
        forces = method.forces(frame) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
        result = method.last_result
        if not result.converged:
            raise NotConverged("Isolated water GPW SCF did not converge")
        if "centered_energy" in model and abs(result.e_total - model["centered_energy"]) > 1e-3:
            raise ScientificFailure("Isolated water energy differs from the original centered CP2K pin")
        net = forces.sum(axis=0)
        error = math.dist(net, model["reference_net"])
        if error > 5e-4 or (model["bound_net"] and math.hypot(*net) > 5e-4):
            raise ScientificFailure(f"Isolated water net force {net} differs from CP2K by {error} Ha/Bohr")
        return {
            "observables": {"energy_hartree": result.e_total, "forces_hartree_per_bohr": forces.tolist()},
            "metadata": {
                "binary_path": str(binary), "binary_sha256": identity,
                "engine": participant.engine, "requested_threads": threads,
                "iterations": result.iters, "net_force_error": error,
            },
        }

    return run
