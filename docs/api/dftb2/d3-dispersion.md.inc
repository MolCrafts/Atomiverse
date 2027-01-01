## Three-body dispersion

Pass `DftbD3()` to `set_dispersion` for the two-body D3(BJ) correction. Pass
`three_body=True` to include Axilrod–Teller–Muto triples in the energy, forces
and stress. There is no dispersion by default. The correction depends only on geometry,
so it leaves the SCC charges unchanged.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([0.0, 0.757, -0.757]),
            "y": np.zeros(3),
            "z": np.array([0.0, 0.586, 0.586]),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "electronic"
d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
d.set_dispersion(atv.semiempirical.DftbD3(three_body=True, cutoff=40 * 0.529177210903))
forces = d.calc_forces(frame)
print(d.last_e_disp())  # BJ plus ATM, eV
```

For periodic water, set the Hamiltonian boundary and the dispersion boundary
independently. Continue with the same water molecule in a skew cell. The
columns of the matrix are lattice vectors in Å.

```python
cell = [[5.1, 0.77, -0.36], [0.0, 5.45, 0.53], [0.0, 0.0, 5.8]]
frame.box = molpy.Box(molpy.core.Cell.matrix(cell))
se = atv.semiempirical
d = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
d.set_dispersion(se.DftbD3(periodic=True, three_body=True, cutoff=22 * 0.529177210903))
forces = d.calc_forces(frame)
stress = d.calc_stress(frame)  # xx, yy, zz, xy, xz, yz in eV/Å³
print(d.last_e_disp(), stress)
```

Periodic dispersion requires three periodic axes with finite positive face
heights. It counts every image within range, including nonzero translations
of the same atom. Standalone calls build their own list without moving the
atoms in the supplied Frame. In a driver, register a neighbor list covering
`d.neighbor_cutoff` converted from Å to the run's length unit. Keep all atoms
on one process. With periodic 3ob and periodic D3 together, this range is
the larger of the two cutoffs.
The pair cutoff in Å also bounds coordination numbers
and all three triangle edges. These have an additional 40 Bohr cap. Match `Cutoff` in
DFTB+ to the pair distance in Bohr and set `CutoffCN` to the capped value. The default is about 49.85 Å.
Check cutoff convergence carefully because the number of candidate triples
grows quadratically with the number of images inside the cutoff.
Rebuild after changing the
atom count or if cell contraction exhausts the reserved image storage.

The BJ defaults are `s6 = 1`, `s8 = 0.5883`, `a1 = 0.5719`
and `a2 = 3.6017` Bohr. Changing them leaves the ATM scale at one.
Subtract `last_e_disp()` from a two-body solve at the same geometry and
cutoff from the combined result to isolate the ATM energy.
