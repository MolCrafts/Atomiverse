## Isolated water dynamics

Use a finite box for MD and select `cluster` explicitly to exclude periodic
images from DFTB2. In metal units the positions are in Å, velocities in
Å/ps, masses in u and the 0.1 fs time step is 0.0001 ps. The neutral
singlet uses mio-1-1 and no thermostat.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.9994, 1.00794, 1.00794]))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
atoms.insert("vx", np.array([0.2, 1.1, -0.6]))
atoms.insert("vy", np.array([-0.1, 0.4, 0.8]))
atoms.insert("vz", np.array([0.3, -0.7, 0.5]))
frame["atoms"] = atoms

method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
method.set_predictor(1)
method.set_convergence(1e-10)
method.set_max_iter(200)
method.set_mixing(0.8)
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))
md.set_neighbor(atv.neighbor.NeighborList(2.0, 0.1))  # cutoff and skin in Å
md.set_evaluator(method)
md.run(frame, 3)
md.run(frame, 5)
print(frame.meta["energy"], frame.meta["kinetic"], method.last_scc_residual())
```

Continue on the same unedited Frame. Each return exposes potential and
kinetic energies in eV, forces in eV/Å and full-step velocities.
The short charge history and stronger mixing work for this water example.
For difficult systems start with the default mixing of 0.3. An SCC solve
that exceeds the iteration cap raises an exception.
