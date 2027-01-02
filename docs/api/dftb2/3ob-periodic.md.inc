## Periodic 3ob {#periodic-3ob}

Use a fully periodic cell of positive volume, with lattice vectors in
columns. The 3ob Hamiltonian requires neutral closed-shell H/C/N/O with
an even valence count. The default is Γ alone at 0 K. On a mesh at 0 K,
electrons fill the lowest bands across all points using the point weights.
Degenerate levels at the Fermi energy share the same filling. At positive
[electronic temperature](#electronic-temperature), each charge update uses
one Fermi level for the whole cell, both at Γ and on a mesh.
Select `cluster` explicitly for an isolated molecule.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([1.0, 1.98, 0.74]),
            "y": np.array([1.0, 1.02, 1.96]),
            "z": np.array([1.0, 0.97, 1.12]),
        }
    }
)
frame.box = molpy.Box(molpy.core.Cell.matrix([[5.17, 0.73, -0.47], [0.0, 5.26, 0.61], [0.0, 0.0, 4.19]]))
frame.meta["units_style"] = "electronic"
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
method.set_convergence(1e-11)
method.set_max_iter(300)
method.set_ewald(12.0, 1e-12)
method.set_k_points(se.MonkhorstPack((3, 1, 1)))
forces = method.calc_forces(frame)
stress = method.calc_stress(frame)
print(frame.meta["energy"], frame["atoms"]["charge"], forces, stress)

# A driver can request forces and stress in one evaluation.
frame.meta["units_style"] = "metal"
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(method.neighbor_cutoff, 0.3))
driver.set_evaluator(method).run(frame)

# The same cell in Bohr, with a 30 Bohr cutoff and a 0.3 Bohr skin.
water = atv.units.convert(frame, "electron")
atomic = atv.Evaluate(units="electron")
atomic.set_neighbor(atv.neighbor.NeighborList(30.0, 0.3))
atomic.set_evaluator(method).run(water)
```

To see fractional occupations across the gap, use a high electronic
temperature. The example below prints the count per cell in electrons,
the entropy in units of \(k_B\) and the free energy in eV. The folded
mesh keeps two points with weights 2/3 and 1/3. Changing the sampling
clears the previous results.

```python
import atomiverse as atv
import molpy
import numpy as np

atoms = {
    "atomic_number": np.array([6, 8], dtype=np.uint32),
    "x": np.array([0.0, 1.15]),
    "y": np.zeros(2),
    "z": np.zeros(2),
}
frame = molpy.Frame({"atoms": atoms})
frame.box = molpy.Box.ortho([4.25, 12.0, 12.0])
frame.meta["units_style"] = "electronic"
se = atv.semiempirical
warm = se.DFTB2(se.DftbSkSet.threeob, electronic_temperature=20000.0)
warm.set_convergence(1e-9)
warm.set_max_iter(300)
warm.set_ewald(10.0, 1e-15)
for mesh in (se.MonkhorstPack(), se.MonkhorstPack((3, 1, 1))):
    warm.set_k_points(mesh)
    warm.calc_energy(frame)
    print(warm.last_electron_count(), warm.last_entropy(), warm.last_energy())
```

The standalone calls return forces in eV/Å and mechanical stress in
eV/Å³ in the order xx, yy, zz, xy, xz, yz. The Frame stores the virial
in eV, equal to stress times volume. With a driver, `last_stress()` uses
the run pressure unit (bar for `metal`, Pa for `electron`). The Frame
virial uses the run energy unit (eV or Hartree, respectively).

Set the Ewald and dispersion parameters before reading `method.neighbor_cutoff`. Both
the Ewald cutoff and this required range are in Å. Supply the neighbor
list cutoff and skin in the driver's length unit. Here 15.75 Å is
about 29.76 Bohr, so a 30 Bohr list covers the interactions without
counting the skin. All image owners must be on the same rank.

Each translated Slater–Koster block contributes its Bloch phase at
each sampled point. The inverse phase projects the weighted density and
energy-weighted density onto the same image for forces and stress.
Use `time_reversal=False` in `MonkhorstPack` to keep both members of
each ±k pair. The repulsion and bond virial take half the sum over directed
images. Self-images carry strain even though their atomic forces cancel.
The quadratic SCC interaction uses Ewald point charges and undamped
Slater screening, with no third-order or hydrogen correction. The matrix
is fixed during charge mixing. The overlap is factored once per geometry,
and only occupied orbitals need backtransformation to form the density
and energy-weighted density. The dense eigensolve scales cubically with
the orbital count.

DFTB+ 26.1 comparisons use separate Γ calculations for the six-atom
formamide cell and its doubled cell. Doubling folds an additional
primitive wave vector into Γ, so energies need not scale exactly.
