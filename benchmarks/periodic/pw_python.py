"""Qualify public PW against the explicit grids in the periodic QE catalogue."""

import json
import os
import re
import subprocess
import sys
import time
import tomllib

import numpy as np

from benchmarks.framework.comparison import compare_values
from benchmarks.periodic.adapters import oracle_adapter
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV, ScientificFailure
from benchmarks.periodic.bench_pw import SPEC
from benchmarks.periodic.cases import QE_LOCAL_XC, ROOT, _deck_fft_grid, _fixture


def catalogue(blyp=False):
    family = "blyp" if blyp else "periodic"
    feature = tomllib.loads((ROOT / f"benchmarks/roadmap/dft.pw.{family}.toml").read_text())
    rows = feature["rows"]
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("Expected distinct periodic PW cases")
    if blyp:
        rows = [case for name in rows for case in (name, name.replace(".blyp", ".pbe"))]
    for name in rows:
        (row,) = (r for r in SPEC.rows if r.id == name)
        (system,) = row.systems
        yield row, system


def bulk_silicon(size=16, xc="pbesol"):
    """Use the functional's accuracy gates on a displaced diamond supercell."""
    local = xc == "pw92"
    source = "al2-rks-local" if local else "si2-rks"
    (base,) = (row for row in SPEC.rows if row.id == f"pw.{source}.{xc}")
    if local:
        path = ROOT / f"regressions/pw/pw92/qe-inputs/si{size}-rks-pw92/input.in"
    else:
        path = (ROOT / base.model["oracle_input"]).with_name(f"si{size}.in")
    system, geometry = _fixture("pw", f"si{size}-rks", path, 0)
    model = dict(
        base.model, **geometry, expected_electrons=4 * size, extra_bands=size // 2
    )
    if local:
        model.update(extra_bands=size, max_iter=250)
    row = base.model_copy(
        update=dict(
            id=f"pw.{system.id}.{xc}",
            label=system.label,
            systems=[system],
            model=model,
        )
    )
    return row, system


def deck_settings(row, system):
    """Cross-check the archived QE namelist subset against the native row."""
    model = row.model
    path = ROOT / model["oracle_input"]
    deck = path.read_text()
    grid = _deck_fft_grid(deck, path)
    fields = dict(re.findall(r"([\w()]+)\s*=\s*'?([^',\s]+)", deck))
    bands = (model["expected_electrons"] + 1) // 2
    settings = dict(
        ecutwfc=model["cutoff_ry"],
        ecutrho=4 * model["cutoff_ry"],
        electron_maxstep=model["max_iter"],
        mixing_beta=model["mix_beta"],
        diago_thr_init=1e-12,
        conv_thr=1e-11 if set(system.atomic_numbers) == {14} and model["xc"] not in QE_LOCAL_XC else 1e-12,
    )
    if model["fermi_dirac"]:
        bands += model["extra_bands"]
        settings.update(
            nbnd=bands, degauss=model["degauss_ry"], nspin=2 if system.spin else 1
        )
        if fields["smearing"] != "fermi-dirac":
            raise ValueError("Expected Fermi-Dirac smearing")
    if system.spin:
        settings["starting_magnetization(1)"] = (
            system.spin / model["expected_electrons"]
        )
    for key, value in settings.items():
        if float(fields[key].replace("d", "e")) != value:
            raise ValueError(f"{path}: inconsistent {key}")
    if (
        model["fft_grid"] not in ([0, 0, 0], grid)
        or grid != [int(fields[f"nr{i}s"]) for i in range(1, 4)]
        or fields["input_dft"].lower() != QE_LOCAL_XC.get(model["xc"], model["xc"]).lower()
        or fields["occupations"] != ("smearing" if model["fermi_dirac"] else "fixed")
    ):
        raise ValueError(f"{path}: inconsistent grids, XC or occupations")
    return dict(fft_grid=grid, bands=bands, **settings)


def require_close(label, actual, expected, atol=0):
    check = compare_values(actual, expected, atol, 0)
    if not check["pass"]:
        raise ScientificFailure(f"{label}: {check}, got {actual}, expected {expected}")
    return check["max_abs_error"]


def solve(row, system, *, energy_only=False):
    import molpy
    from atomiverse.pw import GthPseudopotential, PW, UpfPseudopotential

    settings = deck_settings(row, system)
    model = row.model
    cell = np.asarray(model["cell_vectors_angstrom"]).T
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip(
        "xyz", np.asarray(system.positions_angstrom).T, strict=True
    ):
        atoms.insert(axis, column.copy())
    atoms.insert("mass", np.asarray(model["atomic_masses_amu"]))
    atoms.insert("atomic_number", np.asarray(system.atomic_numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    volume = frame.box.volume()
    require_close("volume", volume, np.linalg.det(cell), 1e-12)
    potentials = [
        GthPseudopotential(z, name)
        if kind == "gth"
        else UpfPseudopotential(str(ROOT / name))
        for z, kind, name in model["nc_potentials"]
    ]
    qe_pw92 = model["xc"] not in (*QE_LOCAL_XC, "BLYP")
    pw = PW(
        potentials=potentials, ecut_ry=model["cutoff_ry"], k_mesh=1,
        xc=model["xc"], qe_pw92=qe_pw92,
    )
    pw.fft_grid = settings["fft_grid"]
    pw.tol = model["tol"]
    pw.max_iter = model["max_iter"]
    pw.mix_beta = model["mix_beta"]
    pw.spin_polarized = bool(system.spin)
    pw.multiplicity = system.spin + 1
    if model["fermi_dirac"]:
        pw.smearing = "fermi_dirac"
        pw.degauss = model["degauss_ry"]
        pw.extra_bands = model["extra_bands"]
        require_close(
            "bands",
            (model["expected_electrons"] + 1) // 2 + pw.extra_bands,
            settings["bands"],
        )
    if system.spin:
        require_close(
            "initial spin",
            (pw.multiplicity - 1) / model["expected_electrons"],
            settings["starting_magnetization(1)"],
        )

    def validate(result):
        if (
            not result.converged
            or result.n_kpts != 1
            or pw.qe_pw92 != qe_pw92
            or pw.xc.lower() != model["xc"].lower()
        ):
            raise ScientificFailure(f"{row.id}: unexpected PW state {result}")
        require_close("grid", pw.fft_grid, settings["fft_grid"])
        require_close("cutoff", pw.ecut_ry, settings["ecutwfc"])
        require_close("electrons", result.n_elec_occ, model["expected_electrons"], 1e-8)
        require_close("energy", frame.meta["energy"], result.energy * 13.605693, 1e-9)
        require_close("cell", frame.box.matrix, cell)
        require_close("species", frame["atoms"]["atomic_number"], system.atomic_numbers)
        for i, axis in enumerate("xyz"):
            require_close(
                axis, frame["atoms"][axis], np.asarray(system.positions_angstrom)[:, i]
            )
        entropy = result.e_entropy
        if not np.isfinite(entropy) or (
            entropy >= -1e-5 if model["fermi_dirac"] else entropy != 0
        ):
            raise ScientificFailure(f"Unexpected entropy {entropy}")
        if not np.isfinite(result.magnetization) or (
            system.spin and abs(result.magnetization) <= 0.1
        ):
            raise ScientificFailure("Invalid magnetic state")

    if energy_only:
        result = pw.run(frame)
        validate(result)
        return result.energy_ha

    forces = pw.forces(frame)
    result = pw.last_result
    validate(result)
    require_close(
        "forces", forces, np.column_stack([frame["atoms"]["f" + a] for a in "xyz"])
    )
    stress = pw.stress(frame)
    validate(pw.last_result)
    require_close("virial", frame.meta["stress"], stress * volume, 1e-10)
    require_close(
        "derivative energies", result.energy_ha, pw.last_result.energy_ha, 1e-8
    )
    return dict(
        observables=dict(
            energy_hartree=result.energy_ha,
            forces_hartree_per_bohr=(
                forces * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
            ).tolist(),
            stress=stress.tolist(),
        ),
        iterations=result.iterations,
        electrons=result.n_elec_occ,
        entropy_ry=result.e_entropy,
        magnetization=result.magnetization,
    )


def compare(row, actual, reference):
    return {
        c.observable: require_close(
            c.observable, actual[c.observable], reference[c.observable], c.atol
        )
        for c in row.checks
    }


def fresh_solve(case_id, *args):
    """Include interpreter and extension startup, keeping native logs out of JSONL."""
    output = subprocess.check_output(
        [sys.executable, "-m", "benchmarks.periodic.pw_python", case_id, *args],
        text=True,
    )
    return json.loads(output.splitlines()[-1])


def main(bulk=None, blyp=False):
    threads = int(os.environ["OMP_NUM_THREADS"])
    filename = f"qe-si{bulk}.jsonl" if bulk else "qe-periodic-python.jsonl"
    if blyp:
        records = (ROOT / "regressions/pw/blyp/qe-7.6.jsonl").read_text().splitlines()
        pins = [line for line in records if json.loads(line)["case"].startswith("pw.si32-") == bool(bulk)]
    else:
        pins = (ROOT / "regressions/pw/pbe-family" / filename).read_text().splitlines()
    cases = [bulk_silicon(bulk, "blyp" if blyp else "pbesol")] if bulk else catalogue(blyp)
    for (row, system), line in zip(cases, pins, strict=True):
        pin = json.loads(line)
        settings = deck_settings(row, system)
        if pin["case"] != row.id or settings != pin["settings"]:
            raise ValueError(f"{row.id}: stale pin")
        run_energy = fresh_solve(row.id, "--energy")
        (energy_check,) = (c for c in row.checks if c.observable == "energy_hartree")
        require_close(
            "run", run_energy, pin["observables"]["energy_hartree"], energy_check.atol
        )
        (participant,) = (p for p in row.participants if p.id == "qe.cpu")
        oracle = oracle_adapter(row, system, participant, threads)
        for repeat in range(5):
            load = os.getloadavg()
            start = time.perf_counter()
            actual = fresh_solve(row.id)
            cpu = time.perf_counter() - start
            require_close(
                "run versus derivatives",
                run_energy,
                actual["observables"]["energy_hartree"],
                1e-8,
            )
            start = time.perf_counter()
            reference = oracle()
            qe = time.perf_counter() - start
            meta = reference["metadata"]
            for key in (
                "asset_sha256",
                "executed_input_sha256",
                "bands",
                "fft_grid",
                "engine_version",
            ):
                if meta[key] != pin["metadata"][key]:
                    raise ValueError(f"{row.id}: QE {key} differs from pin")
            compare(row, actual["observables"], pin["observables"])
            errors = compare(row, actual["observables"], reference["observables"])
            print(
                json.dumps(
                    dict(
                        case=row.id,
                        repeat=repeat,
                        run_energy_ha=run_energy,
                        threads=threads,
                        settings=settings,
                        tol=row.model["tol"],
                        load=[load, os.getloadavg()],
                        t_s=cpu,
                        t_oracle_s=qe,
                        qe=meta["engine_version"],
                        qe_iterations=meta["iterations"],
                        errors=errors,
                        **actual,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", nargs="?", const=16, type=int, choices=(16, 32))
    parser.add_argument("--blyp", action="store_true")
    parser.add_argument("case", nargs="?")
    parser.add_argument("--energy", action="store_true")
    args = parser.parse_args()
    if args.case is None:
        if args.blyp and args.bulk == 16:
            parser.error("The BLYP bulk deck uses --bulk 32")
        main(args.bulk, args.blyp)
    else:
        match = re.fullmatch(r"pw\.si(16|32)-rks\.(pbesol|blyp)", args.case)
        cases = [bulk_silicon(int(match[1]), match[2])] if match else catalogue(args.case.endswith(".blyp"))
        (case,) = ((r, s) for r, s in cases if r.id == args.case)
        result = solve(*case, energy_only=args.energy)
        print(json.dumps(result, allow_nan=False), flush=True)
