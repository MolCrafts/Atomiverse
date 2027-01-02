## Periodic stress

Choose `DftbBoundary.lattice` explicitly for a neutral singlet cell
containing H, C, N, O or F with three periodic axes and positive volume.
The calculation samples the Γ point. Replication
changes the sampling, so a supercell can have a different stress.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
cell = [[5.31, 0.83, -0.47], [0.0, 5.68, 0.64], [0.0, 0.0, 6.11]]
frame.box = molpy.Box(molpy.core.Cell.matrix(cell))
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1, 8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([1.31, 2.234, 0.958, 3.72, 4.518, 3.859]))
atoms.insert("y", np.array([1.57, 1.729, 2.412, 3.91, 3.492, 4.841]))
atoms.insert("z", np.array([1.84, 2.068, 1.531, 4.24, 4.589, 4.041]))
frame["atoms"] = atoms
method = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
method.set_convergence(1e-9)
method.set_max_iter(250)
print(method.calc_stress(frame))
print(frame.meta["stress"])
```

The first line gives intensive stress in eV/Å³ and the second gives the
extensive virial in eV. Other unit styles use their pressure and energy
units respectively. Both use xx, yy, zz, xy, xz, yz, with compression
positive and tensor shears. The call updates energy and charges, preserves
existing forces and leaves the Frame unchanged on an SCC failure.
Use `calc_forces(frame)` for nuclear forces. The default cluster boundary
rejects stress. Standalone lattice calls install the full neighbor list.
When mounting the method on an evaluator driver, supply a neighbor list
covering 50 Bohr on a single process. Give the cutoff in the driver's
length unit, for example 27 Å in metal units or 2.7 nm in nano units.
The skin does not count toward this cutoff.

```python
driver = atv.Evaluate(units="nano")
driver.set_neighbor(atv.neighbor.NeighborList(2.7, 0.1))
driver.set_evaluator(method)
driver.run(frame)
print(frame.meta["stress"])  # extensive virial in the input Frame's energy unit
```

Cell changes between run segments refresh the lattice storage. Within a
segment the grids have room for an extra shell in each direction. If a
larger deformation exceeds the reserved space, restart with the new cell.

At fixed fractional coordinates and electronic temperature the virial is
\(-\partial A/\partial \epsilon\), where \(A\) is the Helmholtz free energy.
Each image contributes its own displacement dyadic before
forces on equivalent atoms are combined. This keeps the self-image
virial even when the corresponding forces cancel. The overlap term uses
the occupied energy-weighted density. The shell interaction splits off
the periodic sums of \(1/r\) and \(1/r^3\), leaving a residual of order
\(r^{-5}\). The reciprocal phases are invariant under strain, while the
weights and multipole projections change. Normalized nearest-image
weights contribute their own derivatives. D4 includes the charge response
in the SCC potential and the three edge derivatives of each neutral triple.
