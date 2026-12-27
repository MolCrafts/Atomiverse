"""Time alternating single points. Run with OMP_NUM_THREADS set for both engines."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from atomiverse.units import from_style

threads = os.environ["OMP_NUM_THREADS"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--system", choices=("lattice", "villin"), default="lattice")
parser.add_argument("--model", choices=("obc1", "obc2"), default="obc2")
parser.add_argument(
    "--cuda", action="store_true", help="pair CPU with CUDA instead of OpenMM"
)
args = parser.parse_args()
if not args.cuda or args.system == "villin":
    import openmm as mm

side = 37
if args.system == "lattice":
    box = np.full(3, 3.0 * side)
    i = np.arange(side**3)
    kind = i % 2
    q = np.where(kind, 0.4, -0.4)
    xyz = 1.0 + 3 * np.column_stack((i % side, i // side % side, i // side**2))
    xyz[:, 0] += 0.03 * (i % 5)
    radii, scales = [1.5, 1.7], [0.8, 0.9]
else:
    from openmm import app

    pdb = app.PDBFile(str(Path(app.__file__).parent / "data/test.pdb"))
    ff = app.ForceField("amber99sb.xml", "tip3p.xml")
    amber = ff.createSystem(pdb.topology)
    nb = next(f for f in amber.getForces() if isinstance(f, mm.NonbondedForce))
    cell = np.array(
        pdb.topology.getUnitCellDimensions().value_in_unit(mm.unit.angstrom)
    )
    coords = pdb.getPositions(asNumpy=True).value_in_unit(mm.unit.angstrom) % cell
    xyz = np.vstack([coords + cell * t for t in np.ndindex(2, 2, 2)])
    box = 2 * cell
    charges = [
        nb.getParticleParameters(j)[0].value_in_unit(mm.unit.elementary_charge)
        for j in range(len(coords))
    ]
    q = np.tile(charges, 8)
    elements = ["H", "C", "N", "O", "S", "Cl"]
    kind = np.tile([elements.index(a.element.symbol) for a in pdb.topology.atoms()], 8)
    radii = [1.2, 1.7, 1.55, 1.5, 1.8, 1.7]
    scales = [0.85, 0.72, 0.79, 0.85, 0.96, 0.8]

print(json.dumps({"system": args.system, "box_A": box.tolist()}))
n = len(xyz)
pin = (
    Path(__file__).resolve().parents[3]
    / f"regressions/multiscale/gb_{args.model}/openmm.jsonl"
)
with pin.open() as stream:
    k = json.loads(next(stream))["K"]
factor = from_style("real").coulomb_constant * 0.4184 * (1 / 78.3 - 1) / k

start = perf_counter()
frame = molpy.Frame()
frame.box = molpy.Box.ortho(box.tolist())
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("type_id", kind.astype(np.uint64))
atoms.insert("tag", np.arange(n, dtype=np.int32))
atoms.insert("charge", q)
for key, col in zip("xyz", xyz.T):
    atoms.insert(key, col.copy())
frame["atoms"] = atoms
model = av.GbObc1 if args.model == "obc1" else av.GbObc2
gb = model(radii, scales, model.Mode.CutoffPeriodic, 10, factor, 78.3 * factor)
driver = (
    av.Evaluate(units="real").set_neighbor(av.NeighborList(10, 0.5)).set_evaluator(gb)
)
driver.build()
cpu_setup = perf_counter() - start

start = perf_counter()
if args.cuda:
    from atomiverse.potentials import cuda

    gpu_model = cuda.GbObc1 if args.model == "obc1" else cuda.GbObc2
    gpu_gb = gpu_model(
        radii, scales, model.Mode.CutoffPeriodic, 10, factor, 78.3 * factor
    )
    gpu = av.Evaluate(device="cuda", units="real")
    gpu.set_neighbor(av.NeighborList(10, 0.5)).set_evaluator(gpu_gb)
    gpu.build()
else:
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*np.diag(box / 10))
    if args.model == "obc1":
        from openmm.app.internal.customgbforces import GBSAOBC1Force

        force = GBSAOBC1Force(
            solventDielectric=78.3, soluteDielectric=1, SA="ACE", cutoff=1.0, kappa=0
        )
    else:
        force = mm.GBSAOBCForce()
        force.setSolventDielectric(78.3)
        force.setSoluteDielectric(1.0)
        force.setSurfaceAreaEnergy(2.25936)
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.setCutoffDistance(1.0)
    for charge, t in zip(q, kind):
        system.addParticle(12)
        params = [float(charge), radii[t] / 10, scales[t]]
        if args.model == "obc1":
            force.addParticle(params)
        else:
            force.addParticle(*params)
    if args.model == "obc1":
        force.finalize()
    system.addForce(force)
    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("CPU"),
        {"Threads": threads},
    )
print(
    json.dumps(
        {
            "atoms": n,
            "model": args.model,
            "skin_nm": 0.05,
            "solute": 1,
            "solvent": 78.3,
            "dielectric_scale": factor,
            "convergence": "single point, no iteration thresholds",
            "threads": int(threads),
            "platform": "CUDA" if args.cuda else context.getPlatform().getName(),
            "precision": "FP64"
            if args.cuda
            else "Atomiverse FP64, OpenMM CPU float GBSA buffers",
            "cutoff_nm": 1.0,
            "atomiverse": av.__version__,
            "openmm": None if args.cuda else mm.version.full_version,
            "cpu_setup_s": cpu_setup,
            "cuda_setup_s" if args.cuda else "oracle_setup_s": perf_counter() - start,
            "iterations": 1,
            "load_before": os.getloadavg(),
        }
    ),
    flush=True,
)


def evaluate(driver):
    start = perf_counter()
    driver.run(frame)
    energy = frame.meta["energy"] * 4.184
    forces = (
        np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]) * 41.84
    )
    virial = np.asarray(frame.meta["stress"]) * 4.184
    return perf_counter() - start, energy, forces, virial


paired_time = "cuda_t_s" if args.cuda else "t_oracle_s"
samples = []
for step in range(6):
    # Move even and odd types in opposite directions, below half the skin.
    xyz[:, 0] += 0.0037 * (2 * (kind % 2) - 1)
    frame["atoms"].insert("x", xyz[:, 0].copy())
    cpu, energy, forces, virial = evaluate(driver)
    if args.cuda:
        oracle, reference, ref_forces, moments = evaluate(gpu)
    else:
        context.setPositions(xyz / 10)
        start = perf_counter()
        state = context.getState(getEnergy=True, getForces=True)
        reference = state.getPotentialEnergy().value_in_unit(
            mm.unit.kilojoules_per_mole
        )
        ref_forces = state.getForces(asNumpy=True).value_in_unit(
            mm.unit.kilojoules_per_mole / mm.unit.nanometer
        )
        # Six wrapped force moments cost a tensor reduction. Periodic image
        # corrections are unavailable from getState, so do not use them as pins.
        moments = (xyz.T @ ref_forces / 10)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        oracle = perf_counter() - start
    if not (np.isfinite(virial).all() and np.isfinite(moments).all()):
        raise ValueError("nonfinite force moment")
    delta = forces - ref_forces[np.asarray(frame["atoms"]["tag"])]
    print(
        json.dumps(
            {
                "step": step,
                "warmup": step == 0,
                "t_s": cpu,
                paired_time: oracle,
                "energy": energy,
                "cuda_energy" if args.cuda else "oracle_energy": reference,
                "max_force_difference": float(np.max(np.abs(delta))),
            },
            allow_nan=False,
        ),
        flush=True,
    )
    if step:
        samples.append((cpu, oracle))

print(
    json.dumps(
        {
            "t_s": min(x for x, y in samples),
            paired_time: min(y for x, y in samples),
            "load_after": os.getloadavg(),
        }
    )
)
