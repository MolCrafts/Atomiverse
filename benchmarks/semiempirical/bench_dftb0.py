"""One non-SCC solve for energy, Mulliken charges and analytic forces."""

from contextlib import chdir
from importlib import import_module
from pathlib import Path
import os
import tempfile
import weakref

import numpy as np

from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row, System
from tools.tb_oracle.dftb0 import ARCHIVE, INPUTS, archived, checked_release

GEN_BOHR = 0.529177249
ATV_BOHR = 1 / 1.8897261245650618
HARTREE = 27.211386245988
FORCE = 51.42206747467393


def geometry(case):
    header, symbols, *records = (INPUTS / case / "geo.gen").read_text().splitlines()
    if header.split() != [str(len(records)), "C"]:
        raise ValueError("expected a molecular GEN deck")
    numbers = [{"H": 1, "C": 6, "N": 7, "O": 8}[s] for s in symbols.split()]
    atoms, xyz = [], []
    for record in records:
        index, kind, x, y, z = record.split()
        if int(index) != len(atoms) + 1 or not 1 <= int(kind) <= len(numbers):
            raise ValueError("invalid GEN index or species")
        atoms.append(numbers[int(kind) - 1])
        xyz.append([float(x), float(y), float(z)])
    return System(id=case, label=case, atomic_numbers=atoms, positions_angstrom=xyz)


SYSTEMS = [geometry(name) for name in ("h2_074", "h2_090", "h2o", "co", "chno128")]
PARTICIPANTS = [
    Participant(
        id="atv.cpu",
        engine="atomiverse",
        role="atv",
        backend="cpu",
        entrypoint=f"{__name__}:atv_adapter",
        required=True,
    ),
    Participant(
        id="atv.cuda",
        engine="atomiverse",
        role="atv",
        backend="cuda",
        cpu_reference="atv.cpu",
        entrypoint=f"{__name__}:atv_adapter",
    ),
    Participant(
        id="dftbplus",
        engine="dftbplus",
        role="oracle",
        backend="cpu",
        entrypoint=f"{__name__}:oracle_adapter",
        required=True,
    ),
]
SPEC = Method(
    id="dftb0",
    rows=[
        Row(
            id=f"dftb0.{key}",
            label=f"DFTB0 {key}",
            capability=f"dftb0-{key}",
            task="forces",
            model={"method": "DFTB0", "parameters": "mio-1-1"},
            systems=SYSTEMS,
            participants=PARTICIPANTS,
            reference="dftbplus",
            checks=[
                Check(
                    observable=key,
                    unit=unit,
                    atol=limit,
                    justification="Absolute component gate in regressions/semiempirical/dftb0/REFERENCE.md",
                )
            ],
        )
        for key, unit, limit in (
            ("energy", "eV", 1e-6),
            ("charges", "e", 1e-7),
            ("forces", "eV/Å", 1e-5),
        )
    ],
)


def check_net_force(forces):
    if not np.linalg.norm(forces.sum(axis=0)) <= 1e-8:
        raise ValueError("net force exceeds 1e-8 eV/Å")


def atv_adapter(row, system, participant, threads):
    import atomiverse as av
    import molpy

    xyz = np.asarray(system.positions_angstrom) * (ATV_BOHR / GEN_BOHR)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T):
        atoms.insert(key, column.copy())
    atoms.insert("atomic_number", np.asarray(system.atomic_numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(80.0 if system.id == "chno128" else 30.0)
    method = av.DFTB0(device=participant.backend)
    meta = dict(
        binary_sha256=file_hash(import_module(type(method).__module__).__file__),
        version=av.__version__,
        threads=threads,
    )

    def run():
        forces = method.forces(frame)
        energy, charges = method.last_energy(), method.last_charges()
        published = frame["atoms"]
        if (
            forces.shape != xyz.shape
            or frame.meta["energy"] != energy
            or not np.array_equal(published["charge"], charges)
            or not np.array_equal(
                np.column_stack([published[k] for k in ("fx", "fy", "fz")]), forces
            )
        ):
            raise ValueError("DFTB0 result disagrees with Frame")
        check_net_force(forces)
        return dict(
            observables=dict(energy=energy, charges=charges, forces=forces.tolist()),
            metadata=meta,
        )

    return run


def oracle_adapter(row, system, participant, threads):
    import dftbplus

    sk = Path(os.environ["ATV_DFTBPLUS_SK_MIO"]).resolve()
    lib = Path(os.environ["DFTBPLUS_LIBRARY"]).resolve()
    release = checked_release(lib.read_bytes())
    record = (ARCHIVE / "REFERENCE.md").read_text()
    for a in "HCNO":
        for b in "HCNO":
            name = f"{a}-{b}.skf"
            if f"{file_hash(sk / name)}  {name}" not in record:
                raise ValueError(f"unexpected mio-1-1 file {name}")
    deck = INPUTS / system.id
    hsd = (deck / "dftb_in.hsd").read_text().replace('"./"', f'"{sk}/"')
    hsd = hsd.replace('"geo.gen"', f'"{deck}/geo.gen"')
    # The library provides both tables directly. Keep Fortran side files inside the worker.
    hsd = hsd.replace("WriteDetailedOut = Yes", "WriteDetailedOut = No")
    hsd = hsd.replace("WriteResultsTag = Yes", "WriteResultsTag = No")
    work = tempfile.TemporaryDirectory()
    with chdir(work.name):
        Path("dftb_in.hsd").write_text(hsd)
        calc = dftbplus.DftbPlus(libpath=str(lib), logfile="solver.log")
    weakref.finalize(work, calc.close)
    xyz = np.asarray(system.positions_angstrom) / GEN_BOHR
    pin = archived(system.id, len(xyz))
    meta = dict(binary_sha256=file_hash(lib), threads=threads, reference=release)

    def run():
        with chdir(work.name):
            calc.set_geometry(xyz)
            energy = calc.get_energy()
            charges = calc.get_gross_charges()
            forces = -calc.get_gradients()
        if abs(energy - pin["energy"]) > 5.1e-11:
            raise ValueError("library energy disagrees with printed total in Hartree")
        return dict(
            observables=dict(
                energy=energy * HARTREE,
                charges=charges.tolist(),
                forces=(forces * FORCE).tolist(),
            ),
            metadata=meta,
        )

    return run
