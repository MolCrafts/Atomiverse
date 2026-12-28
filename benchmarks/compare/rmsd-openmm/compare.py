"""Run with the Atomiverse interpreter, passing the OpenMM interpreter as argv[1]."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

n = 4096
rng = np.random.default_rng(812)
reference = rng.uniform(5, 35, (n, 3))
positions = reference + rng.normal(0, 0.15, reference.shape)
k, center = 2.75, 0.12
root = Path(__file__).resolve().parents[3]


def oracle():
    import openmm as mm
    from openmm import unit

    sys.path.insert(0, str(root / "tools/openmm_oracle"))
    from pin_rmsd import KJ_MOL_PER_EV

    system = mm.System()
    for _ in reference:
        system.addParticle(12)
    bias = mm.CustomCVForce("0.5*k*(r-c)^2")
    bias.addCollectiveVariable("r", mm.RMSDForce(reference / 10))
    bias.addGlobalParameter("k", k * KJ_MOL_PER_EV * 100)
    bias.addGlobalParameter("c", center / 10)
    system.addForce(bias)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    nm = positions / 10
    for i, _ in enumerate(sys.stdin):
        start = perf_counter()
        context.setPositions(nm)
        state = context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer
        )
        result = dict(seconds=perf_counter() - start, version=mm.version.full_version)
        if i == 0:
            result.update(
                energy=energy / KJ_MOL_PER_EV,
                forces=(forces / (10 * KJ_MOL_PER_EV)).tolist(),
            )
        print(json.dumps(result), flush=True)


def compare(process):
    import atomiverse as av

    sys.path.insert(0, str(root / "regressions/sampling/rmsd"))
    from rmsd_python import frame_from_rows

    tags = np.arange(1, n + 1)
    cv = av.RmsdCV(frame_from_rows(np.column_stack((tags, reference))))
    driver = av.Evaluate(units="metal").set_evaluator(av.HarmonicBias(cv, k, center))
    frame = frame_from_rows(np.column_stack((tags, positions)))
    load = os.getloadavg()
    for i in range(7):
        start = perf_counter()
        driver.run(frame)
        energy = frame.meta["energy"]
        atoms = frame["atoms"]
        forces = np.column_stack([atoms["f" + a] for a in "xyz"])
        elapsed = perf_counter() - start
        process.stdin.write("run\n")
        process.stdin.flush()
        ref = json.loads(process.stdout.readline())
        if i == 0:
            np.testing.assert_allclose(energy, ref["energy"], rtol=1e-8, atol=0)
            expected = np.array(ref["forces"])
            np.testing.assert_array_less(
                abs(forces - expected),
                np.where(expected == 0, 1e-12, 1e-8 * abs(expected)),
            )
            continue
        other = ref["seconds"]
        print(
            json.dumps(
                dict(
                    sites=n,
                    cpu=av.__version__,
                    openmm=ref["version"],
                    t_s=elapsed,
                    t_oracle_s=other,
                    before=load,
                    after=os.getloadavg(),
                )
            )
        )
        if i == 1 and max(elapsed, other) > 3 * min(elapsed, other):
            break


if __name__ == "__main__":
    if len(sys.argv) == 1:
        oracle()
    else:
        with subprocess.Popen(
            [sys.argv[1], __file__],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env={
                key: value for key, value in os.environ.items() if key != "PYTHONPATH"
            },
        ) as child:
            compare(child)
