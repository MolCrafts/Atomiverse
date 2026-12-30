"""Input and timed Python call of component.martini3-python-cpu."""

import os
import runpy
import time
from pathlib import Path

import atomiverse as atv
import numpy as np

# The embedded extension initializes its own logger. Keep stdout for atv_perf JSON.
os.environ.setdefault("ATV_LOG_LEVEL", "error")

deck = runpy.run_path(str(Path(__file__).resolve().parents[3] / "examples/python/martini3.py"))
rng = np.random.default_rng(34567)
side = int(globals().get("side", 32))
box = np.array([0.8 * side, 0.8 * side, 9.0])
grid = np.indices((side, side)).reshape(2, -1).T
lipids = 2 * side**2
layers = []
rotation = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
template = deck["LIPID"].copy()
template[:, :2] = template[:, :2] @ rotation
for sign in [1, -1]:
    offsets = np.column_stack((0.8 * grid + np.array([0.35, 0.22]), np.full(len(grid), 4.5 + sign * 2.07)))
    leaflet = offsets[:, None, :] + template * np.array([1, 1, sign])
    layers.append(leaflet.reshape(-1, 3))
# Twelve solvent beads per lipid, staggered on either side of the bilayer.
water = np.indices((2 * side, 2 * side, 6)).reshape(3, -1).T
water = (water + 0.5) * np.array([0.4, 0.4, 0.48])
water[:, :2] += 0.2 * (np.floor(water[:, 2:] / 0.48) % 2)
water[:, 2] -= 1.44
xyz = np.vstack([*layers, water])
xyz = (xyz + rng.uniform(-0.016, 0.016, xyz.shape)) % box
frame = deck["hydrated_dppc"](xyz, box, lipids)
start = time.perf_counter()
model = atv.forcefield.compile_martini3(frame, pairs=deck["PAIRS"], bonds=deck["BONDS"], angles=deck["ANGLES"])
driver = atv.Evaluate(units=model.units)
driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
for term in model.evaluators:
    driver.set_evaluator(term)
setup_s = time.perf_counter() - start

# Relax the two leaflets under a 323 K bath before collecting snapshots.
# Keep the MD work, frame copies and driver setup outside the measurement.
bath = atv.md.MD(units=model.units)
bath.enable_profiling("off")
bath.set_integrator(atv.md.integrator.VelocityVerlet(10.0))
bath.set_thermostat(atv.md.thermostat.Langevin(323.0, 323.0, 200.0, 10.0, 153))
bath.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
for term in model.evaluators:
    bath.set_evaluator(term)
state = model.frame.copy()
for key in "xyz":
    state["atoms"]["v" + key] = np.zeros(len(xyz))
bath.run(state, 2000)
snapshots = []
for _ in range(6):
    bath.run(state, 25)
    snapshots.append(state.copy())
del bath


def run():
    for snapshot in snapshots:
        driver.run(snapshot)
