## Resolve molecular charge by shell

The default SCC model assigns one potential to each atom. In a mio-1-1
cluster you can instead resolve the s and p populations. This lets an atom
redistribute charge between shells even when its net charge stays fixed.

This CO molecule crosses a face of a 16 Å box. Its bond is 1.14 Å long.
Pass continuous coordinates to `Evaluate` so the driver can record the
image flags when it wraps the atoms.

```python
import atomiverse as atv
import molpy
import numpy as np

co = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([6, 8], dtype=np.uint32),
            "x": np.array([-0.32, 0.82]),
            "y": np.full(2, 8.0),
            "z": np.full(2, 8.0),
        }
    }
)
co.meta["units_style"] = "metal"
co.box = molpy.Box.cube(16.0)
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_shell_resolved_scc(True)
method.set_convergence(1e-11)
method.set_max_iter(200)
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.1))  # cutoff and skin in Å
driver.set_evaluator(method).run(co)
energy = co.meta["energy"]  # eV
forces = np.column_stack([co["atoms"][k] for k in ("fx", "fy", "fz")])  # eV/Å
populations = method.last_shell_populations()  # electrons
charges = co["atoms"]["charge"]  # e
```

Each atom contributes its gross s population followed by the sum over
its three p orbitals. Hydrogen contributes only s. The neutral references
are H (1), C (2, 2), N (2, 3) and O (2, 4) electrons. The SCC kernel
uses the Hubbard energy of each shell, including the interaction between
s and p on the same atom. The convergence tolerance bounds the largest
change in any shell population. Atomic charge is the neutral count minus
the sum of the gross populations.

Spin resolution and the additive Dudarev correction remain separate settings.
The on-site correction and TD response require atomic SCC. A driver must
provide a full neighbor list spanning the molecule because the Coulomb
interaction has no finite cutoff. Choose a cutoff that covers every pair.
Keep all atoms on one rank. Each partner counts once, even when several
periodic copies are in range. Distances use the continuous
molecular coordinates, including for +U displacements. If you supply
already wrapped coordinates, include the correct image flags (`ix`, `iy`,
`iz`). Without them the method cannot reconstruct a bond across a face.
A direct call to `method.calc_forces(co)` prepares its own list.

Calling `set_shell_resolved_scc(False)` restores atomic SCC and clears
the predictor history and the last shell populations.
