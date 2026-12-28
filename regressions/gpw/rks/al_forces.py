"""Replay the weighted Al CP2K force pins through the Python GPW method."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse.gpw import GpwDft, Kind
from benchmarks.scf.hf import HARTREE_IN_EV

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--atoms", type=int, choices=(4, 8, 32))
parser.add_argument("--temperature", type=float, default=3000)
args = parser.parse_args()
inputs = (
    Path(__file__).resolve().parents[3] / "tools/cp2k_oracle/inputs/gpw-metallic-forces"
)
bohr = 0.529177210903
for line in Path(__file__).with_name("al-forces.jsonl").read_text().splitlines():
    pin = json.loads(line)
    n = len(pin["forces_hartree_per_bohr"])
    if args.atoms and args.atoms != n:
        continue
    deck = (inputs / f"al{n}_fd.inp").read_text()
    rows = deck.splitlines()
    lengths = deck.split("ABC [bohr]")[1].splitlines()[0].split()
    xyz = [row.split()[1:] for row in rows if row.strip().startswith("Al ")]
    weights = [
        float(row.split()[-1]) for row in rows if row.strip().startswith("KPOINT ")
    ]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.ortho([float(x) * bohr for x in lengths])
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T):
        atoms.insert(axis, column * bohr)
    atoms.insert("atomic_number", np.full(n, 13, dtype=np.uint32))
    frame["atoms"] = atoms
    method = GpwDft(
        [Kind(13, "DZVP-MOLOPT-SR-GTH", "GTH-PBE-q3")],
        300,
        "PBE",
        k_points=[tuple(row[1:]) for row in pin["mesh"]],
        k_point_weights=weights,
        degauss_ry=2 * 3.166811563e-6 * args.temperature,
        extra_bands=23 * n // 2,
        eps_default=1e-13,
        residual_tol=1e-8,
        tol=1e-10,
        mix=0.3,
        local_pp_on_grid=False,
    )
    method.build(frame)
    forces = method.forces(frame) * bohr / HARTREE_IN_EV
    result = method.last_result
    occupations = np.asarray(result.f_k)
    np.testing.assert_equal(occupations.shape, (len(weights), pin["bands"]))
    np.testing.assert_allclose(result.k_weights, np.asarray(weights) / sum(weights))
    electrons = np.dot(result.k_weights, occupations.sum(axis=1))
    np.testing.assert_allclose(electrons, 3 * n, rtol=0, atol=1e-8)
    de = abs(result.e_total - pin["energy_hartree"])
    df = float(np.max(np.abs(forces - pin["forces_hartree_per_bohr"])))
    print(
        json.dumps(
            dict(atoms=n, iterations=result.iters, energy_error=de, force_error=df)
        )
    )
    if not (result.converged and de <= 1e-6 and df <= 1e-5):
        raise ValueError("Metallic free energy or force outside CP2K tolerance")
