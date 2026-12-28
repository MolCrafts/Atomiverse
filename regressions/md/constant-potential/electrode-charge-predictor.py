"""Public CG pair pin and 16-step parallel-plate drift from the C++ case."""

import json

import molpy
import numpy as np

from atomiverse import ChargeASPC, ConstPotBO, units
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
atoms = molpy.Block()
for axis in "xy":
    atoms.insert(axis, np.full(2, 20.0))
atoms.insert("z", np.array([18.0, 22.0]))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("charge", np.zeros(2))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
units.annotate(frame, "metal")

bo = ConstPotBO(1).add_electrode(1, 0).add_electrode(2, 1)
bo.use_cg = True
bo.cg_tol = 1e-13
bo.predictor_order = 5
sim = MD(units="metal").set_integrator(VelocityVerlet(0.1))
sim.set_evaluator(FixEfield(0, 0, 0)).set_observer(bo)
sim.run(frame, 7)
assert bo.last_used_predictor and bo.last_iters == 0
print(json.dumps(dict(charge_e=[bo.total_charge(0), bo.total_charge(1)])))

history = ChargeASPC(order=2)
assert history.predict() is None
for n in range(3):
    history.record([n, n * n])
assert history.predict() == [3, 8]

q = 0.06337479825781812
error = max(abs(np.asarray(frame["atoms"]["charge"]) - [-q, q]))
assert error <= 1e-10
print(json.dumps(dict(pair_error_e=float(error), iterations=bo.last_iters)))


def drift(order):
    # Two 3x3 plates and four ions. With zero field, the velocities reproduce
    # the archived per-step displacements without intervening Frame edits.
    wall = [(x, y, z) for z in (4, 16) for x in (1, 3, 5) for y in (1, 3, 5)]
    ions = [(x, y, z) for y in (1.8, 4.2) for x, z in ((3, 8), (5.4, 12))]
    block = molpy.Block()
    for key, values in zip("xyz", zip(*(wall + ions))):
        block.insert(key, np.array(values, dtype=float))
    for key in ("vx", "vy"):
        block.insert(key, np.zeros(22))
    block.insert("vz", np.array([0.0] * 18 + [0.3, -0.15] * 2))
    block.insert("charge", np.array([0.0] * 18 + [0.5, -0.5] * 2))
    block.insert("type_id", np.repeat([1, 2, 3], [9, 9, 4]).astype(np.uint32))
    block.insert("mass", np.array([12.0] * 18 + [1.0] * 4))
    cell = molpy.Frame()
    cell["atoms"] = block
    cell.box = molpy.Box.ortho([6.0, 6.0, 20.0])
    units.annotate(cell, "metal")
    solver = ConstPotBO(2).add_electrode(1, 0).add_electrode(2, 1)
    solver.use_cg = True
    solver.predictor_order = order
    md = MD(units="metal").set_integrator(VelocityVerlet(0.1))
    md.set_evaluator(FixEfield(0, 0, 0)).set_observer(solver)
    counts = []
    for step in range(1, 17):
        md.run(cell, 1)
        assert solver.last_used_predictor == (order > 0 and step > order + 1)
        assert solver.neutrality_residual <= 1e-8
        counts.append(solver.last_iters)
    z = np.asarray(cell["atoms"]["z"])
    np.testing.assert_allclose(sorted(z)[9:13], [8.48, 8.48, 11.76, 11.76], atol=1e-12, rtol=0)
    return sum(counts[-10:]) / 10


means = {order: drift(order) for order in (0, 2, 5)}
print(json.dumps(dict(mean_iterations=means)))
assert max(means[2], means[5]) < means[0]
