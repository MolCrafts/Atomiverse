"""Replay the isolated water CP2K decks with the public GPW binding."""

import json
from pathlib import Path
from time import perf_counter

import molpy
import numpy as np

from atomiverse.gpw import GpwDft, Kind
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

inputs = Path(__file__).resolve().parents[3] / "tools/cp2k_oracle/inputs"
for line in Path(__file__).with_name("mt-water.jsonl").read_text().splitlines():
    pin = json.loads(line)
    name = pin["deck"]
    folder = inputs if name == "h2o_forces_mt.inp" else inputs / "gpw-mt-product-boundary"
    deck = (folder / name).read_text()
    coords = deck.split("&COORD")[1].split("&END")[0].strip().splitlines()
    xyz = np.array([row.split()[1:] for row in coords], dtype=float)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(float(deck.split("ABC")[1].split()[0]))
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    frame["atoms"] = atoms
    start = perf_counter()
    kinds = [Kind(z, "DZVP-MOLOPT-GTH", f"GTH-PBE-q{q}") for z, q in [(8, 6), (1, 1)]]
    method = GpwDft(kinds, 400, "PBE", nonperiodic=True, ngrids=4, rel_cutoff=60,
                    eps_default=1e-12, tol=1e-7, max_iter=200, mix=0.3)
    method.build(frame)
    forces = method.forces(frame) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
    result = method.last_result
    error = np.max(np.abs(forces - pin["forces_hartree_per_bohr"]))
    de = abs(result.e_total - pin["energy_hartree"])
    net = np.linalg.norm(forces.sum(axis=0))
    print(json.dumps(dict(deck=name, seconds=perf_counter()-start, iters=result.iters,
                          energy=result.e_total, forces=forces.tolist(), de=de,
                          max_df=error, net=net)), flush=True)
    assert result.converged and de <= 1e-3 and error <= 1e-3 and net <= 5e-4
    if folder == inputs:
        assert abs(result.e_total + 17.21233714458516) <= 1e-3
