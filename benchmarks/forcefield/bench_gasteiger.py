"""Fresh graph construction and Gasteiger assignment against live antechamber."""

import os
import tempfile
from pathlib import Path

from benchmarks.forcefield.bench_gaff import CANONICAL, SYSTEMS, _graph
from benchmarks.forcefield.bench_gaff import SPEC as GAFF
from benchmarks.framework.provenance import file_hash
from benchmarks.framework.specification import Check, Method, Participant, Row
from tools.gasteiger_oracle.pin import run_antechamber

CASES = ("octane", "ethanol", "acetate", "methylammonium", "acetamide", "pyridine",
         "thiophene", "halogenated")

SPEC = Method(id="gasteiger", rows=[Row(
    id="forcefield.gasteiger.assign", label="Gasteiger–Marsili partial charges",
    capability="forcefield.gasteiger", task="charge assignment",
    model={"canonical_sha256": file_hash(SYSTEMS), "equivalencing": 0},
    systems=[system for system in GAFF.rows[0].systems if system.id in CASES],
    participants=[
        Participant(id="atv.cpu", engine="atomiverse+molpy", backend="cpu", role="atv",
                    required=True, entrypoint="benchmarks.forcefield.bench_gasteiger:atv_adapter"),
        Participant(id="atv.cuda", engine="atomiverse+molpy", backend="cuda", role="atv",
                    cpu_reference="atv.cpu",
                    required=True, entrypoint="benchmarks.forcefield.bench_gasteiger:atv_adapter"),
        Participant(id="ambertools.cpu", engine="AmberTools", backend="cpu", role="oracle",
                    required=True, entrypoint="benchmarks.forcefield.bench_gasteiger:amber_adapter"),
    ], reference="ambertools.cpu",
    checks=[Check(observable="charges_e", unit="e", atol=5e-7,
                  justification="Half a unit in the sixth decimal of MOL2 charges.")],
)])


def atv_adapter(row, system, participant, threads):
    import atomiverse as atv
    import molpy as mp
    from atomiverse._binding import require_cpp

    case = CANONICAL["systems"][system.id]
    metadata = {"molpy_version": mp.__version__, "binary_sha256": file_hash(require_cpp().__file__)}

    def run():
        model = atv.GasteigerCharges(charge=system.charge, device=participant.backend)
        frame = _graph(mp, case).to_frame()
        atv.Evaluate(device=participant.backend).set_evaluator(model).run(frame)
        charges = frame["atoms"]["charge"]
        return {"observables": {"charges_e": list(map(float, charges))}, "metadata": metadata}

    return run


def amber_adapter(row, system, participant, threads):
    case = CANONICAL["systems"][system.id]
    executable = Path(os.environ["AMBERHOME"]) / "bin/antechamber"
    metadata = {"binary_sha256": file_hash(executable)}

    def run():
        with tempfile.TemporaryDirectory() as tmp:
            _, atoms = run_antechamber(case, Path(tmp), str(executable))
        charges = [float(atom["charge_e"]) for atom in atoms]
        return {"observables": {"charges_e": charges}, "metadata": metadata}

    return run
