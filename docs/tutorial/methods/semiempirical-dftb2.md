# SCC-DFTB2

Self-consistent-charge **DFTB2** (Elstner et al., *Phys. Rev. B* **58**, 7260
(1998)): minimal valence LCAO with two-centre Slater–Koster hoppings and
overlaps, second-order charge self-consistency on Mulliken fluctuations
\(\Delta q_A\) through the Elstner \(\gamma_{AB}\) kernel, and a short-range
pair repulsive; optionally collinear spin polarization (Köhler / DFTB+ spin
channel), D3(BJ) or D4(BJ) dispersion, DFTB+U, Γ-point or Monkhorst–Pack periodic
sums, analytic nuclear forces and analytic cell stress. The concrete method
is `cpu::semiempirical::DFTB2`. Its constructor fixes the physical system: SK
set, boundary, charge, multiplicity and electronic temperature. The setters
`set_convergence`, `set_max_iter`, `set_mixing`, `set_spin` (spin constants and
+U), `set_shell_resolved_scc`, `set_k_points`, `set_dispersion`, `set_solvation`,
`set_electric_field`, `set_ewald` and `set_predictor` tune the calculation.
`calc_energy(frame)` overwrites energy [eV] and charges [e] and preserves
forces. `calc_forces(frame)` also overwrites forces [eV/Å]. In electronic
units, `calc_stress(frame)` returns intensive stress [eV/Å³] and writes
the extensive virial on `kStress` [eV, Voigt `(xx,yy,zz,xy,xz,yz)`]. Other
unit styles use their own pressure and energy units, and the `last_*()`
results follow the same units. When mounted in Evaluate, the method accumulates the requested energy, force and
supported stress contributions. Mulliken data are also read back
through `last_charges()` / `last_mulliken_spin()`. Linear-response
excitations on the same object are on [TD-DFTB](semiempirical-td-dftb.md#td-dftb-h2);
the third-order extension is [DFTB3](semiempirical-dftb3.md#dftb3-water-mio).

The [reference record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2)
holds the inputs and outputs behind the numbers on this page. It also compares
H₂O on mio-1-1 with DFTB+ 24.1 (−110.9589675208 eV, tol 1e-4 eV), an eight-water
7.0 Å cell with DFTB+ (Ewald \(\gamma\), SCC energy and forces), the D3(BJ)
cluster and lattice sums with s-dftd3 1.2.1, and the analytic stress of H₂O, O₂
and NO with strain differences. There, charge extrapolation (`set_predictor`)
leaves the energy unchanged and needs at least 1.25 times fewer SCC iterations.

## Molecular CM5 charges

After a cluster calculation with mio or 3ob, use `last_cm5_charges()` to
read one net charge per atom in Frame order. The unit is the elementary
charge e. A negative value means an excess of electrons.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([0.0, 0.757, -0.742]),
            "y": np.array([0.0, 0.0, 0.062]),
            "z": np.array([0.0, 0.586, 0.612]),
        }
    }
)
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)  # Å
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.calc_energy(frame)
print(method.last_charges())  # Mulliken charges [e]
print(method.last_cm5_charges())  # CM5 charges [e]
```

The [CM5 pair correction](https://doi.org/10.1021/ct200866d) uses the
continuous molecular geometry, including any image flags. Here its
starting charges are the converged atomic Mulliken charges. For each
pair, atom \(i\) gains \(T_{ij}\exp[-\alpha(r_{ij}-R_i-R_j)]\) and
atom \(j\) loses the same amount. The covalent radii \(R_i\) and separation
\(r_{ij}\) are in Å and \(\alpha=2.474\) Å⁻¹. The sum stays equal to the
molecular charge. This step leaves the SCC cycle, energy, forces and
stress unchanged. The Frame charge column and `last_charges()` still
give Mulliken charges. When you mount DFTB2 alongside other evaluators,
`Evaluate` keeps the input rows in place so both charge arrays follow the
same atom order as the returned Frame. In C++, this also applies when
you pass the method to `set_evaluator_ref` through a `cpu::DriverNode&` reference.

For lattices, `last_cm5_charges()` always returns an empty array.
See the [DFTB roadmap](../../roadmap/semiempirical.md#2-dftb) for backend coverage.

For the water geometry above, the mio-1-1 oxygen charge changes from
about −0.58745 e (Mulliken) to −0.92119 e (CM5). The reference calculations
used [DFTB+ 26.1](https://doi.org/10.1021/acs.jpca.5c01146) at 0 K with
atomic SCC and the CM5 analysis enabled. They cover water, formamide and
ammonium with [mio-1-1](https://doi.org/10.1103/PhysRevB.58.7260) and
[3ob-3-1](https://github.com/dftbparams/3ob/tree/v3.1.0).
The 3ob parameters are © 2017 Marcus Elstner, Karlsruher Institut für
Technologie, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
For H, C, N and O, cite [Gaus, Goez and Elstner, J. Chem. Theory Comput.
9, 338–354 (2013)](https://doi.org/10.1021/ct300849w).

## Saving results and changing controls

Save the values you need before changing settings or evaluating again.
In Python, `saved = method.last_cm5_charges()` keeps an independent,
writable `float64` array of shape `(N,)`. The same holds for
`last_charges()`. In C++, copy the elements of each span into a vector.
The spans borrow the method's storage.

For both clusters and lattices, changing the SCC tolerance, iteration
cap, mixing fraction, predictor order, spin parameters, Hubbard U,
shell resolution, on-site integrals, electric field, Ewald settings or
k-point mesh clears all previous results. This includes changing
time-reversal symmetry on the mesh. Reapplying the same on-site integrals
in any row order preserves the results. Calling `set_dispersion` or
`set_solvation` clears results even if the parameters are unchanged.

After a control change or a failed evaluation, the method reports the
same state as before its first solve. This includes failures while
`Evaluate` builds the plan or imports the Frame, such as a missing
neighbor list or an unknown unit style. In Python, passing `None` to
`calc_energy`, `calc_forces` or `calc_stress` raises `TypeError` and clears
the results. `Evaluate.run(None)` also clears the results and raises an
exception. Its type depends on the mounted components. For example, with
an `EwaldGroupGroup` observer, preparing the Frame can raise `AttributeError`.
`last_energy()` returns NaN, both charge arrays are empty and
`last_scc_iterations()` returns zero. Run the calculation again before
reading new results. For example, after `method.set_max_iter(88)` on the
water molecule above, call `method.calc_energy(frame)` again.

## Molecular electric field

For a cluster, pass the Cartesian field in V/Å to `set_electric_field`.
This unit is independent of the Frame units. For example, to compare
opposite fields along the z axis on the same molecular Frame, use

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
for ez in (0.05, -0.05, 0.0):
    method.set_electric_field((0.0, 0.0, ez))
    forces = method.calc_forces(frame)
    print(method.last_energy(), method.last_charges(), forces)
```

The zero vector restores the default field-free calculation. Each iteration
couples the field to the Mulliken dipole through
\(-\sum_A Q_A \mathbf E\cdot\mathbf R_A\), where \(Q_A\) is the net atomic
charge. The potential vanishes at the Cartesian origin. Keep the same origin
when comparing energies of ions. Translating a molecule of total charge \(Q\)
by \(\mathbf d\) changes the energy by \(-Q\mathbf E\cdot\mathbf d\).
A uniform field exerts a total force of \(Q\mathbf E\).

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

## Equal-filling +U stress

For the same periodic water frame, use mio at Γ and 0 K. The array index
is the atomic number. A zero value turns off the correction for that element.

```python
d = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
d.set_convergence(1e-11)  # e
u = [0.0] * 96
u[1], u[8] = 1.0, 4.0  # eV for H and O
d.set_spin(u_eff=u)
stress = d.calc_stress(frame)  # eV/Å³, including tensor shear
```

The energy adds \(E_U=\sum_A U_A n_A(1-n_A/N_A)/2\) after SCC, where
\(n_A\) is the valence count minus the reported charge and \(N_A\) is twice
the number of atomic orbitals. Strain changes these populations. To include
that response, hold \(v_A=U_A(1/2-n_A/N_A)\) fixed and add
\(\lambda\sum_A v_A n_A\) to the SCC functional. Its derivative with respect
to \(\lambda\) at stationarity is \(\sum_A v_A n_A\). Differentiating the
stress with respect to \(\lambda\) therefore gives the +U stress correction.
Two opposite shifts of at most 1 meV give the central difference. The
reported charges and energy belong to the unshifted system.

## Molecular GBSA

Use a cluster for a molecule in a dielectric continuum. Supply a radius
in Å for each atomic number, a dimensionless dielectric constant and a
surface tension in eV/Å². The example values illustrate a water-like
solvent. They are not a fitted set of hydration free energies.

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_convergence(1e-10)
radii = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52}
method.set_solvation(se.GBSA(78.4, radii, surface_tension=0.002, probe_radius=1.4))
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_e_gb(), method.last_e_surface())
method.set_solvation(None)
```

The energy outputs use the Frame energy unit. The total includes the
electrostatic reaction energy and the surface term. To obtain a change
relative to vacuum, call `calc_energy(frame)` after removing the solvent.
Charges relax in solution, so the total change can differ from the sum
of the two terms.

For mio and 3ob, the Still kernel uses OBC-II Born radii \(B_i\) with
unit descreening, unit scale and zero offset. For a sphere of radius
\(a\) fully inside a neighbour of radius \(b\) at distance \(r\),
DFTB+ 26.1 GeneralisedBorn extends the spherical cap integral from
\(a\) to \(r+b\). Molecular GBSA uses this same lower limit for the
Born radii and their derivatives. It adds no separate full shell between
\(a\) and \(b-r\).

The solute permittivity is one. In atomic units,

\[
G_{ij} = \frac{1/\epsilon-1}
 {\sqrt{r_{ij}^2 + B_i B_j \exp[-r_{ij}^2/(4B_i B_j)]}},\qquad
E_{\rm GB}=\tfrac12 \Delta q^\mathsf{T}G\Delta q .
\]

The SCC Hamiltonian and its overlap derivative use the same reaction
potential \(G\Delta q\). With shell SCC, the solvent sees the sum of the
shell charge fluctuations on each atom. The forces include derivatives
of both the Born radii and the exposed area. The molecular virial needs
a box of positive volume. A driver needs a full neighbor list covering the
whole molecule. The standalone call registers that list itself. Remove
GBSA before using `u_eff` or computing excitations.

The default surface is the exact exposed area of the union of spheres
with radii enlarged by the probe radius (default 1.4 Å). Its derivative
can jump at tangency. For smooth forces, set `smoothing=0.3` (half-width
in Å). This selects the cubic exposure function of Im, Lee and Brooks
(2003), integrated on a 302-point Lebedev grid per atom. The finite grid
introduces a small orientation dependence. The isolated sphere of
inflated radius \(R\) has area \(4\pi(R^2+w^2/5)\) at half-width \(w\).
To match the numerical surface convention of DFTB+ 26.1, use the same
radii, grid and smoothing with zero area tolerance. Its numeric surface
coefficient multiplies \(10^{-5}\) Hartree/Bohr², so convert the
coefficient to eV/Å² before passing it here.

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

## Molecular D4 dispersion

For an isolated molecule, pass `DftbD4` to `set_dispersion`. This replaces
D3, including any periodic sum. Using the water frame above in electronic
units, run

```python
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_dispersion(se.DftbD4(three_body=True))
forces = method.calc_forces(frame)  # eV/Å
print(method.last_e_disp())  # eV
method.set_dispersion(None)  # remove dispersion
```

The [D4 model](https://doi.org/10.1063/1.5090222) fits EEQ charges to
the geometry and constrains their sum to the molecular charge in e.
The forces include the response of these charges. The SCC Mulliken
charges stay unchanged. The molecular stress includes the force virial
divided by the box volume.

By default only BJ pairs contribute. With `three_body=True`, neutral
ATM triples also contribute. The [published fits](https://doi.org/10.1063/1.5143190)
differ between these choices and between mio and 3ob. Read the resolved
coefficients on `method.dispersion`. To override them, pass `s6`, `s8`,
`a1` (dimensionless) and `a2` (Bohr) to `DftbD4`. To isolate the ATM term
by subtraction, use identical coefficients for both calculations.

D4 coordination, pairs and triples use cutoffs of 30, 60 and 40 Bohr,
respectively. EEQ needs the whole molecule. Standalone calls build the
list automatically. In a driver, register a full neighbor list spanning
all owned atoms on one process.

## Molecular on-site correction

The [Domínguez, Niehaus and Frauenheim correction](https://doi.org/10.1021/acs.jpca.5b01732)
lets a valence shell polarize even at fixed atomic charge. Use a restricted
mio-1-1 cluster at 0 K with H, C, N or O. Supply both parallel and opposite
spin integrals in Hartree for every species, including explicit zeros for H.
Each matrix is symmetric and flattened in row order
\(ss,sp,ps,pp\) for C, N and O, or just \(ss\) for H. Both \(ss\) entries
must be zero. The option excludes Hubbard U, periodic dispersion, stress
and time-dependent response.

```python
import atomiverse as atv
import molpy
import numpy as np

se = atv.semiempirical
frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([0.0, 0.757, -0.742]),
            "y": np.array([0.0, 0.0, 0.062]),
            "z": np.array([0.0, 0.586, 0.612]),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_convergence(1e-11)
method.set_max_iter(300)
method.set_onsite_correction(
    [
        se.DftbOnsiteIntegral(1, [0], [0]),
        se.DftbOnsiteIntegral(8, [0, 0.08672, 0.08672, -0.00523], [0, 0.14969, 0.14969, 0.03834]),
    ]
)
forces = method.calc_forces(frame)  # eV/Å
energy = method.last_energy()  # eV
charges = method.last_charges()  # e
method.set_onsite_correction(None)
method.calc_energy(frame)
print(energy - method.last_energy())  # relaxed energy change in eV
```

The read-only `onsite_correction` property gives a copy of the table.
Changing it through the setter clears charge prediction history.
For spin-summed density \(P\) and overlap \(S\), each iteration mixes
the independent entries of \(B_A=[(PS+SP)/2]_{AA}\). The SCC residual
is the largest absolute input–output change across all block entries
and all atomic charges. Each charge change includes the full trace change,
so several small diagonal changes can add up to exceed the tolerance.
The atomic kernel uses
\(\Delta q_A=\mathrm{tr}(B_A)-N_A^0\), the negative of the reported charge.
A charge prediction starts with spherical shells and zero coherences.

Expand \(K=U^{\uparrow\uparrow}+U^{\uparrow\downarrow}\) by shell and form
\(T_A=K_A\odot B_A\), subtracting each shell's mean diagonal from that
shell's diagonal. This removes the spherical neutral contribution.
With block-diagonal \(T\), the extra Hamiltonian is \((TS+ST)/2\).
The energy gains \(\tfrac12\sum_A T_A:B_A\) at the converged density.
The on/off difference also includes density relaxation.
The projection is self-adjoint, so the explicit overlap derivative adds
\((TP+PT)/2\) to the usual negative energy-weighted density.
Only local column contractions are needed, quadratic in basis size
with linear additional storage.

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

## Common setup

**SK sets.** `DftbSkSet::MioSketch` is DFTB.org **mio-1-1** H/C/N/O — onsite
energies, Hubbard \(U\), the full two-centre SK grids and the spline
repulsive for every ordered pair, transcribed from the released `.skf`
(`basis_data/dftb_mio_sk_tables.h`). Despite the name, no pair is a sketch.
Python calls it `DftbSkSet.mio`.
`DftbSkSet::ThreeOb` is DFTB.org **3ob-3-1** organic CHNO
(`basis_data/dftb_3ob_tables.h`), `DftbSkSet.threeob` in Python. There is no runtime `.skf` parser; tables
store length in Bohr and energy in Ha, converted at the use site. Elements
outside H/C/N/O throw.

**Boundary.** `boundary = DftbBoundary::cluster` is an isolated molecule
(DFTB+ `C` geometry: no lattice images in \(H^0\), \(S\), \(\gamma\) or the
repulsive); `lattice` (the default) image-sums \(H^0\)/\(S\)/repulsive inside
the SK cutoff and Ewald-sums \(\gamma\) (DFTB+ `S`/`F` geometry). Every
molecular section below sets `cluster` explicitly; a large box is not a
substitute.

**SCC and energy.** Anderson charge mixing (`mix_beta`, default 0.3) until
\(\max|\Delta q|\) (and \(|\Delta m|\) when open shell) is below `tol`;
exhausting `max_iter` throws. The total energy is assembled as
\(E = \mathrm{Tr}(\rho H^0) + E^{(2)} (+ E_{\mathrm{spin}}) + E_{\mathrm{rep}}\),
which equals the band-sum form
\(\sum_i n_i\varepsilon_i - \tfrac12\sum_{AB}\Delta q_A\gamma_{AB}\Delta q_B + E_{\mathrm{rep}}\)
once the SCC shift is double-count subtracted.

**Analytic forces and stress.** Closed form at the converged SCC density —
Hellmann–Feynman on \(\partial H^0\), Pulay energy-weighted density on
\(\partial S\) plus the SCC (and spin) shift on \(\partial S\), the
fixed-\(\Delta q\) \(\gamma\) gradient, and the repulsive derivative — in one
spin-resolved assembly (`analytic_forces_stress` in
`src/cpu/semiempirical/dftb2_forces.cpp`) that also emits the pair virial. A
converged SCC-DFTB2 density is stationary, so no coupled-perturbed term is
needed and analytic vs re-SCC central FD is exact up to truncation. This is
the DFTB+ force-module boundary (Hourahine et al., *J. Chem. Phys.* **152**,
124101 (2020)).

**Units.** Public surface eV, Å, eV/Å, eV/Å³, Mulliken populations in e.
Masses (H 1.008, C 12.011, O 15.999) are Frame columns only, not in the
Hamiltonian.
1 Ha = 27.211386245988 eV (`kHartreeInEv`, DFTB+ printout / CODATA);
1 Ha/Bohr = 51.42206747467393 eV/Å.

**Build.** Set `ATV_BUILD_SEMIEMPIRICAL`, and `ATV_BUILD_EVALUATE` to mount the
method on `cpu::Evaluate`.

**Reference program.** Every DFTB number on this page comes from **DFTB+** (24.1
unless stated). Where no DFTB+ number exists for a geometry, the check compares
the analytic result with re-SCC finite differences of the same energy, and the
oracle line says `literature`.

## dftb2-dftbplus-energy-pin — SCC-DFTB2 H₂ total energy vs DFTB+ / mio-1-1 {#dftb2-dftbplus-energy-pin}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

SCC-DFTB2 on isolated H₂ at \(r(\mathrm{H–H}) = 0.74\) Å is compared with a
**DFTB+ 24.1** total energy obtained with the published **mio-1-1** `H-H.skf`.

### Method

\[
E = E_{\mathrm{band}} + E_{\mathrm{SCC}} + E_{\mathrm{rep}},\quad
E_{\mathrm{band}} = \sum_{i\in\mathrm{occ}} n_i\,\varepsilon_i
  \ (\text{or }\operatorname{Tr}(P H^0)),\quad
E_{\mathrm{SCC}} = \tfrac12\sum_{A,B}\Delta q_A\,\gamma_{AB}(R_{AB})\,\Delta q_B,\quad
E_{\mathrm{rep}} = \sum_{A<B} V_{\mathrm{rep}}^{AB}(R_{AB}).
\]

\(H^0_{μν}\) and \(S_{μν}\) come from the H \(s\) SK radial tables;
\(\gamma_{AB}\) is the DFTB+ Elstner screened kernel with atomic \(U_A\). At
homonuclear H₂ symmetry \(\Delta q_A = 0\), so \(E_{\mathrm{SCC}} = 0\) and the
energy reduces to band + repulsive.

| Piece | Source | DFTB+ input |
| ----- | ------------- | ----------- |
| H–H \(H_{ss}\), \(S_{ss}\) radial grids | `dftb_mio_sk_tables.h` (mio-1-1) | DFTB+ `H-H.skf` |
| H onsite \(E_s\), Hubbard \(U\) | `dftb_mio_tables.h` | mio-1-1 |
| Repulsive | mio-1-1 spline (static) | DFTB+ spline |

| Setting | Value |
| ------- | ----- |
| System | H₂, \(Z=1\), closed shell, charge 0 |
| \(r(\mathrm{H–H})\) | **0.74 Å** |
| Box | cubic 30 Å, `boundary = cluster` |
| SCC | `tol = 1e-8`, `max_iter = 50`; forces off |

```cpp
cpu::Frame frame(2);   // H (0,0,0), H (0.74,0,0) [Å]; kAtom_atomic_number = 1
frame.box = cpu::Box::cubic(30.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-8);
dftb.set_max_iter(50);
dftb.calc_energy(frame);

const double E_eV = frame.meta.get(kEnergy);  // −18.36635052
```

### Validation

DFTB+ 24.1, mio-1-1, `SCC = Yes`, `SCCTolerance = 1e-8`,
`MaxAngularMomentum { H = "s" }`, Type2 SK names, dftbparams/mio `H-H.skf`.

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | −0.6749509324 | Ha |
| Total energy | **−18.36635052** | eV |
| Band energy | −0.6807883427 | Ha |
| Repulsive | +0.0058374104 | Ha |
| SCC energy | 0 (\(\Delta q = 0\)) | Ha |

The Atomiverse energy differs by about 3×10⁻⁹ eV. The unit test allows
5×10⁻³ eV.

### Limitations

This covers H–H only, where \(\Delta q = 0\) and \(\gamma_{AB}\) never enters
the energy. The H₂O comparison of the reference record covers a polar molecule,
[`dftb2-3ob-organic`](#dftb2-3ob-organic) the 3ob set.

## dftb2-3ob-organic — SCC-DFTB2 — CH₄ / 3ob-3-1 organic SK {#dftb2-3ob-organic}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

SCC-DFTB2 total energy for isolated methane using the DFTB.org **3ob-3-1**
organic H/C/N/O tables, via `DFTB2{DftbSkSet::ThreeOb, DftbBoundary::cluster}`.
Atomiverse gives −87.86856823 eV, DFTB+ 24.1 −87.86856831 eV (pure SCC-DFTB2,
**no** ThirdOrder). 3ob was fitted with third-order corrections, so use
[DFTB3](semiempirical-dftb3.md) for its published accuracy.

### Method

```text
ParameterSet → SK → H/S → eigen → P → SCC(Hubbard, γ) → repulsive → E
```

**SK set — 3ob-3-1 organic CHNO** (Gaus, Goez, Elstner, *J. Chem. Theory
Comput.* **9**, 338 (2013); DOI
[10.1021/ct300849w](https://doi.org/10.1021/ct300849w)). The in-tree header
transcribes the DFTB.org `.skf` with 17 significant digits.

**ThreeOb Hamiltonian and overlap.** Each element pair has its own SK
cutoff. DFTB2 uses eight-point Lagrange interpolation on the pair's radial
grid, then a quintic polynomial that brings the integrals smoothly to zero
one bohr beyond the last grid point. Forces and stress use the analytic
derivatives of both polynomials.

For unlike heavy atoms, the two orbital orders use distinct tables. For
example, \(s_\mathrm{C}\)–\(p_\mathrm{O}\) uses C–O, while
\(p_\mathrm{C}\)–\(s_\mathrm{O}\) uses O–C with the bond direction reversed.

| Item | Setting |
| ---- | ------- |
| Spin | Closed shell (`multiplicity = 1`), charge 0 |
| SCC | Yes, `tol = 1e-10`, `max_iter = 80` |
| ThirdOrder | **No** (pure DFTB2) |
| SK | 3ob-3-1 (`H-H`, `C-C`, `C-H`, `H-C`) |
| System | CH₄, tetrahedral, C at origin; H at \(\pm s,\pm s,\pm s\) with \(s=1.09/\sqrt{3}\), \(r(\mathrm{C{-}H})=1.09\) Å |
| Cell | cubic \(L = 20\) Å, `boundary = cluster` |
| Forces | off (`calc_energy(frame)`) |

```cpp
cpu::Frame frame(5);   // C and four H as above, s = 1.09 / std::sqrt(3.0)
frame.box = cpu::Box::cubic(20.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::ThreeOb,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-10);
dftb.set_max_iter(80);
dftb.calc_energy(frame);

const double e_eV = frame.meta.get(kEnergy);  // [eV]
```

### Validation

DFTB+ 24.1 total energy −3.2291103259 Ha. Decomposition:

| Term | Ha | eV |
| ---- | --: | --: |
| Electronic | −3.1685644194 | −86.2210 |
| SCC | 0.0011039499 | 0.0300 |
| Repulsive | −0.0605459065 | −1.6475 |
| **Total** | **−3.2291103259** | **−87.8686** |

The Atomiverse energy is −87.86856823 eV; the check allows 0.05 eV. Methane
contains only C–H and H–H pairs, so this check cannot detect errors in the
ordered channels for unlike heavy atoms.

To reproduce the reference, run DFTB+ 24.1 with `SCC = Yes`, ThirdOrder off and
3ob-3-1 SK tables at \(r_{\mathrm{CH}}=1.09\) Å. Multiply the total energy
in hartree by 27.211386245988 to obtain eV.

### Performance

DFTB+ takes about 0.12 s for this molecule (single core, release).

### Limitations

- **DFTB2 + 3ob SK**, not DFTB3 accuracy for the 3ob training set.
- This molecular check covers the energy. The [periodic example](#periodic-3ob)
  uses the same tables for analytic forces and cell stress.
- Organic CHNO only; other 3ob extensions (S, P, …) are not in-tree.
- Related narrative: [ch17-semiempirical-am1](../ch17-semiempirical-am1.md)
  (NDDO/AM1, a different family).

## Molecular ions with 3ob {#ionic-3ob}

Set `boundary=se.DftbBoundary.cluster` and give the total charge in elementary
charges. Positive charge removes electrons. Negative charge adds them.
For example, HCOO⁻ has 17 neutral valence electrons and gains one to
make nine occupied orbitals at 0 K.

```python
import atomiverse as atv
import molpy
import numpy as np

se = atv.semiempirical
xyz = np.array([[0, 0, 0], [1.22, 0.08, 0.03], [-0.61, 1.12, -0.04], [-0.58, -0.94, 0.08]])
atoms = {"atomic_number": np.array([6, 8, 8, 1], dtype=np.uint32)}
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms[axis] = column.copy()
frame = molpy.Frame({"atoms": atoms})
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, charge=-1)
method.set_convergence(1e-11)
method.set_max_iter(300)
forces = method.calc_forces(frame)
print(method.last_energy(), forces)  # eV and eV/Å
print(method.last_charges().sum(), method.last_electron_count())  # −1 and 18
```

For H, C, N and O the neutral valences are 1, 4, 5 and 6. The singlet
electron count \(N = \sum_A v_A - Q\) must be even and between zero and
twice the number of orbitals, inclusive. The initial populations scale
with valence to sum to \(N\). The gross charge \(q_A = v_A - p_A\) uses the
original neutral valence and the converged Mulliken population \(p_A\).

Set `electronic_temperature` in kelvin at construction for Fermi filling.
At fixed charge and temperature, `last_energy()` gives the free energy
\(F = U - TS\) and forces are its negative gradient. Read \(U\) with
`last_internal_energy()`.

## Periodic 3ob {#periodic-3ob}

Use a fully periodic cell of positive volume, with lattice vectors in
columns. The 3ob Hamiltonian requires neutral closed-shell H/C/N/O with
an even valence count at 0 K. The default is Γ alone. For a mesh,
the electrons fill the lowest bands across all points using the point
weights. Degenerate levels at the Fermi energy share the same filling.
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

## dftb2-analytic-forces — SCC-DFTB2 analytic forces — H₂O (mio-1-1) {#dftb2-analytic-forces}

```text
oracle: literature
oracle_version: Hourahine et al., J. Chem. Phys. 152, 124101 (2020); Elstner
  et al., Phys. Rev. B 58, 7260 (1998) — closed-form SCC-DFTB2 nuclear gradient
family_oracle: dftb+
```

### Summary

Closed-shell SCC-DFTB2 nuclear forces on off-equilibrium water. After one SCC
solve, forces are the closed-form gradient at the SCC density, written to
`frame.span(kAtom_f*)` in eV/Å — **not** a \(6N\) re-SCC finite difference of
\(E\). The check compares the analytic \(F\) with re-SCC central differences of
the same energy; there is no DFTB+ number for this geometry.

### Method

Ionic forces, pairwise accumulation of antisymmetrized bond contributions:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial \mathbf{R}_A}
= \mathbf{F}_A^{H_0} + \mathbf{F}_A^{\mathrm{Pulay}}
+ \mathbf{F}_A^{\mathrm{SCC}\,\gamma} + \mathbf{F}_A^{\mathrm{rep}},
\]

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H_0\) | \(\mathrm{Tr}\!\bigl(P\,\partial H_0/\partial R\bigr)\) |
| Pulay + shift on \(S\) | \(-\mathrm{Tr}\!\bigl(W\,\partial S/\partial R\bigr) + \mathrm{Tr}\!\bigl(P\,(\tfrac12(V_A+V_B)\,\partial S/\partial R)\bigr)\) with \(V_A=\sum_B\gamma_{AB}\Delta q_B\), \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| SCC \(\gamma\) (fixed \(\Delta q\)) | \(+\Delta q_A\Delta q_B\,(\partial\gamma_{AB}/\partial r)\,\hat r\) with bond \(= R_B - R_A\) |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) from the mio-1-1 pair spline |

SK block derivatives \(\partial H_0/\partial R\), \(\partial S/\partial R\)
combine the radial derivative of the SK grids with directional factors for
\(s\)/\(p\) blocks (`MioSketchPair::set_block_derivative`).

| Knob | Value |
| ---- | ----- |
| System | Isolated H₂O, **off-equilibrium** so \(\|F\|\neq 0\): O (0, 0, 0), H1 (1.05, 0, 0), H2 (−0.26, 1.00, 0) Å |
| Cell | Cubic 20 Å, `boundary = cluster` |
| Method | SCC-DFTB2, closed shell (`multiplicity = 1`, `charge = 0`), `DftbSkSet::MioSketch` |
| SCC | `tol = 1e-10` |
| Forces | requested by the driver |
| FD protocol | Central re-SCC energy-only, \(h=10^{-4}\) Å |

```cpp
cpu::Frame frame(3);   // geometry above; kAtom_atomic_number = Z
frame.box = cpu::Box::cubic(20.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-10);

cpu::Evaluate eval;
eval.set_units("metal");  // Å, eV
eval.on(evaluate::Phase::evaluate).add(std::move(dftb));
eval.build();
eval.run(frame);
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation

| Quantity | Expected | Tol | Notes |
| -------- | -------: | --- | ----- |
| \(\|\sum_i F_{i,d}\|\) [eV/Å] | 0 | \(10^{-6}\) | Translation invariance, each Cartesian |
| \(F_{\mathrm{O},x}\) vs re-SCC FD [eV/Å] | identity | \(1\times10^{-5}\) | measured 2.5e-07 |
| \(F_{\mathrm{H1},y}\) vs re-SCC FD [eV/Å] | identity | \(1\times10^{-5}\) | measured 4.9e-09 |

The analytic path replaces \(6N\) full re-SCC force evaluations with **one**
post-SCC contraction of \(P\), \(W\), \(\partial H_0\), \(\partial S\),
\(\partial\gamma\), and \(\partial E_{\mathrm{rep}}\).

### Limitations

- This is not an absolute comparison with DFTB+ forces.
- Molecular cluster only here; periodic and open-shell analytic forces use
  the same assembly (see [`dftb2-periodic-forces`](#dftb2-periodic-forces),
  [`dftb2-spin-analytic-forces`](#dftb2-spin-analytic-forces)).

## spin-dftb2-o2 — Collinear spin-polarized SCC-DFTB2 — O₂ triplet {#spin-dftb2-o2}

```text
oracle: dftb+
oracle_version: 24.1
family_oracle: dftb+
```

### Summary

Collinear unrestricted SCC-DFTB2 on gas-phase **O₂** in the triplet ground
multiplet \(^3\Sigma_g^-\). `DFTB2` owns the SCC loop, dual \(\alpha/\beta\)
Fock matrices and Mulliken charge/spin populations. Collinear spin constants
\(W\) are **not** in the SK tables: they are explicit `set_spin` input in Ha
(as in DFTB+ HubbardDerivs / SpinConstants — NOT eV), assigned from
`basis_data::kDftbSpinConstantsPbeHa` (`basis_data/dftb_spin_constants.h`,
included by `dftb2.h`). `multiplicity = 3` without spin constants throws.

### Method

- Charge SCC: DFTB+ Elstner \(\gamma_{AB}\) + onsite Hubbard \(U\).
- Spin: the method converts the spin constants Ha→eV and collapses the shell matrix
  to the highest-occupied atomic orbital (HOAO) diagonal (H \(W_{ss}\), O
  \(W_{pp}\)), matching DFTB+ `ShellResolvedSpin = No`. Published PBE table for
  O \(\{W_{ss},W_{sp},W_{ps},W_{pp}\}=\{-0.035,-0.030,-0.030,-0.028\}\) Ha (DFTB+
  manual appendix; Köhler et al. 2007). Dual \(\alpha/\beta\) generalized
  eigenproblems per SCC cycle.

\[
\varepsilon_A^\sigma = \sum_B \gamma_{AB}\,\Delta q_B + \sigma\, W_A\, m_A,
\qquad \sigma \in \{+1,-1\}\ (\alpha/\beta),
\]

\[
E = \mathrm{Tr}(\rho H^0)+E^{(2)}+E_{\mathrm{spin}}+E_{\mathrm{rep}}
  = \sum_{\sigma i} f_{i\sigma}\,\varepsilon_{i\sigma}
  - \tfrac12\sum_{AB}\gamma_{AB}\,\Delta q_A\Delta q_B
  - \tfrac12\sum_A W_A\, m_A^2
  + E_{\mathrm{rep}}.
\]

**Occupations.** Integer fillings from charge \(q\) and multiplicity:
\(N_\alpha - N_\beta = m-1\), \(N_\alpha + N_\beta = N_{\mathrm{val}} - q\).
Oxygen \(Z_{\mathrm{val}}=6\) → \(N_{\mathrm{val}}=12\); multiplicity 3 →
\(N_\alpha=7\), \(N_\beta=5\), \(\sum_A m_A = 2\).

**Why \(\Delta E_{\mathrm{total}} = \Delta E_{\mathrm{spin}}\) under a change
of \(W\).** O₂ is homonuclear, so \(\Delta q_A\equiv 0\) and the spin shift
\(\sigma W_A m_A\) is one constant \(c\) on both atoms; \(H^\sigma=H^0\pm cS\)
has the same eigenvectors as \(H^0\), so \(\rho^\alpha,\rho^\beta\),
\(\mathrm{Tr}(\rho H^0)\), \(E^{(2)}\) and \(E_{\mathrm{rep}}\) are unchanged and
only \(E_{\mathrm{spin}}=W_{\mathrm{pp}}(\mathrm{O},\mathrm{PBE})\) moves
(\(m_A=1\)). Against a \(W=-1\) eV reference energy −177.2425823576 eV, the
published \(W=-0.028\) Ha \(=-0.761918814888\) eV shifts the total by exactly
\(+0.238081185112\) eV.

| Observable | Definition | Unit | Access |
| ---------- | ---------- | ---- | ------ |
| \(E\) | total energy | eV | `frame.meta.get(kEnergy)` / `last_energy()` |
| \(q_A=-\Delta q_A\) | gross Mulliken charge | e | `last_charges()` |
| \(m_A\) | Mulliken spin \(N_{\alpha,A}-N_{\beta,A}\) | e | `last_mulliken_spin()` |

### Implementation

```cpp
cpu::Frame frame(2);   // O (0,0,0), O (1.21,0,0) [Å]; kAtom_atomic_number = 8
frame.box = cpu::Box::cubic(30.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster, // DFTB+ `C` geometry
                               /*charge=*/0, /*multiplicity=*/3};
dftb.set_spin(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);
dftb.set_convergence(1e-10);
dftb.set_max_iter(80);
// set_spin(w, /*shell_resolved=*/true) is DFTB+ ShellResolvedSpin = Yes

dftb.calc_energy(frame);

const double e = frame.meta.get(kEnergy);          // [eV]
const auto& m = dftb.last_mulliken_spin();         // m_A [e]
const auto q = dftb.last_charges();                // gross charge [e]
```

In a driver, `add_ref(dftb)` keeps the method with the caller, so that its
accessors stay readable; `add(std::move(dftb))` transfers ownership.

### Validation

DFTB+ 24.1 twin: mio-1-1 `O-O.skf`, `SpinConstants { ShellResolvedSpin = No;
O = { -0.028 } }`, `UnpairedElectrons = 2`, cluster geometry; O₂ at
\(R(\mathrm{O{-}O}) = 1.21\) Å (near experimental), charge 0, multiplicity 3,
`tol = 1e-10`, `max_iter = 80`.

| Quantity | DFTB+ | Converted |
| -------- | ----- | --------- |
| Total energy | −6.5047954387 H | **−177.004501133607 eV** |
| Energy SPIN | −0.0280000000 H | **−0.761918814888 eV** |
| Energy SCC | 0 (Δq = 0) | 0 |
| Gross atomic spins | 1.000, 1.000 | e |

| Quantity | Atomiverse | Reference | Tol | Notes |
| -------- | ---------: | --------: | --- | ----- |
| \(E\) [eV] | **−177.004501172479** | DFTB+ 24.1 **−177.004501133607** | **\(10^{-4}\)** | \(\lvert\Delta\rvert=3.9\times10^{-8}\) eV |
| \(E_{\mathrm{spin}}\) [eV] | **−0.761918814888** | DFTB+ Energy SPIN \(=-0.028\) Ha | **\(10^{-9}\)** | \(W_{pp}(\mathrm{O},\mathrm{PBE})\); \(m_A=1\) |
| \(E-E_{\mathrm{ref}}\) [eV] | +0.238081185121 | +0.238081185112 | \(10^{-4}\) | \(W=-1\) eV reference −177.2425823576 eV |
| \(m_A\) [e] | \([1.0, 1.0]\) | 1.000, 1.000 | — | sum 2 (triplet occupations) |
| \(\Delta q_A\) [e] | \([0, 0]\) | 0 | — | homonuclear |

### Performance

DFTB+ 24.1 takes about 0.3 s, process start and I/O included; `DFTB2` in
`Evaluate` takes about 0.02 s. This does not compare the kernels.

### Limitations

- **MioSketch only for spin.** ThreeOb open shell throws.
- **The spin constants are required.** There is no silent \(W\) default, and \(W\)
  does not live in the SK tables.
- Periodic spin calculations and triplet TD require the default HOAO collapse.
- **No noncollinear / SOC.**
- Multiplet reference: Herzberg, *Molecular Spectra and Molecular Structure*
  I (O₂ \(^3\Sigma_g^-\) ground multiplet).

When a driver reorders atoms, DFTB2 follows the current Frame order for
both spin models. Match entries of `last_mulliken_spin()` to atom tags in
that order when tracking an atom across steps.

### Resolve s and p spin separately

For an isolated open-shell mio molecule, pass `shell_resolved=True`
to `set_spin` to use the full symmetric spin matrix of each element. This example uses
neutral doublet NO with six alpha and five beta electrons.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([7, 8], dtype=np.uint32),
            "x": np.array([0.0, 1.20]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"

d = atv.semiempirical.DFTB2(
    atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, multiplicity=2
)
d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa, shell_resolved=True)
d.set_convergence(1e-10)
print(d.calc_forces(frame))
print(d.last_energy(), d.last_mulliken_spin(), d.last_scc_residual())
```

The coordinates are in Å. The first call returns forces in eV/Å. The next
line prints energy in eV, one spin per atom in electrons (about 0.68118 on
N and 0.31882 on O), and the maximum SCC residual in electrons.

Supply the spin constants in Hartree. Hydrogen needs one s shell. C, N and O
need an s shell and one p shell shared by all three p orbitals. For shell
spin \(m_{Al}=\sum_{\mu\in Al}[(P^\alpha-P^\beta)S]_{\mu\mu}\),
the spin shift is \(u_A=W_A m_A\) and the energy contribution is
\(\tfrac12\sum_A m_A^T u_A\) after conversion to eV. SCC checks every
shell spin and every atomic charge against `tol`. The reported atomic
spin sums the shell spins. Closed shells ignore the flag.

## dftb2-spin-analytic-forces — Collinear spin-DFTB2 analytic forces — O₂ {#dftb2-spin-analytic-forces}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

Closed-form nuclear forces for collinear unrestricted SCC-DFTB2 on triplet
O₂ at a stretched bond: dual \(\alpha/\beta\) Hellmann–Feynman + Pulay with
spin-dependent onsite shifts on \(\partial S\) + fixed-\(\Delta q\) SCC
\(\gamma\) + repulsive. \(W_A\) is geometry-independent and the fixed-\(m\)
spin energy contributes no extra nuclear term. Same public surface as
[`spin-dftb2-o2`](#spin-dftb2-o2), with `calc_forces(frame)`.

### Settings and checks

O₂ at (0, 0, 0) and (1.30, 0, 0) Å, cubic 30 Å box, `boundary = cluster`,
`multiplicity = 3`, `set_spin(kDftbSpinConstantsPbeHa)`,
`tol = 1e-10`, `max_iter = 80`.

| Check | Tol |
| ----- | --- |
| \(\lvert\sum_i F_{i,d}\rvert\) per Cartesian | \(10^{-6}\) eV/Å |
| \(F_{0,x}\), \(F_{1,x}\) vs re-SCC central FD (\(h=10^{-4}\) Å) | 0.05 eV/Å |

Measured: \(E = -176.77425642\) eV, \(F_{0,x} = 4.91147291\) eV/Å
(re-SCC FD 4.91147232, \(\lvert d\rvert = 5.9\times10^{-7}\) eV/Å). DFTB+ 24.1
gives a total energy of
−6.4963341184 H = −176.774256878772 eV, \(F_{0,x} = +0.095512870310\) Ha/Bohr
= +4.9114692618 eV/Å; \(\lvert\Delta E\rvert = 4.6\times10^{-7}\) eV,
\(\lvert\Delta F_{0,x}\rvert = 3.6\times10^{-6}\) eV/Å. Homonuclear O₂ has
\(\Delta q\equiv 0\), so this does not exercise the charge-dependent
\(\gamma\) gradient.

## dftb2-kpoints — Periodic polar water on a 3×1×1 mesh {#dftb2-kpoints}

Use a lattice boundary and the mio tables. The restricted solver fills
the same number of bands at every point, so choose an insulator with a
common gap. This example uses eight water molecules in a 7 Å cube.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array(
    [  # O, H, H of one molecule a line, in Å
        [-0.07328, -0.000708, 0.110177, 0.180961, -0.634755, -0.56432, 0.682443, 0.037806, 0.700939],
        [-0.05143, -0.298269, 3.242605, 0.614178, -0.4893, 2.577719, 0.053564, -0.99477, 3.89488],
        [-0.240768, 3.621005, -0.083841, 0.109444, 2.758813, -0.319588, -1.141482, 3.445652, 0.198231],
        [-0.162678, 3.601382, 3.535073, -0.524768, 3.91907, 2.704672, -0.732742, 2.869314, 3.781454],
        [3.376286, -0.126788, 0.128257, 4.053371, 0.362301, -0.344975, 3.716981, -0.205139, 1.022342],
        [3.335858, -0.046264, 3.518694, 2.614148, 0.398649, 3.969011, 3.257113, 0.233439, 2.603727],
        [3.53441, 3.652803, -0.118345, 2.748935, 3.182555, 0.170614, 3.740677, 3.272393, -0.975283],
        [3.437252, 3.34803, 3.687764, 3.825691, 2.479489, 3.815637, 2.502001, 3.176051, 3.556126],
    ]
).reshape(-1, 3)
atoms = dict(zip("xyz", xyz.T.copy()))
atoms["atomic_number"] = np.array([8, 1, 1] * 8, dtype=np.uint32)
frame = molpy.Frame({"atoms": atoms})
frame.box = molpy.Box.cube(7.0)
frame.meta["units_style"] = "electronic"

d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
d.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
d.set_convergence(1e-11)
d.set_ewald(cutoff=10.0, accuracy=1e-11)
d.set_max_iter(200)
forces = d.calc_forces(frame)
stress = d.calc_stress(frame)
print(d.last_energy(), d.last_scc_residual(), forces[0], stress)
```

Each call solves the SCC problem. Expect about −888.066508 eV and a
residual below 1e-11 e. Forces have shape (24, 3) in eV/Å. The returned
stress contains xx, yy, zz, xy, xz, yz in eV/Å³. Use the shear values
directly as tensor entries. The virial on the Frame includes the cell
volume. Pass `time_reversal=False` to `MonkhorstPack` to evaluate all three points.

To evaluate the same cell at Γ only, continue with the same frame and method.

```python
d.set_k_points(atv.semiempirical.MonkhorstPack())
xx, yy, zz, xy, xz, yz = d.calc_stress(frame)
sigma = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
print(d.last_energy(), sigma)
```

Expect about −888.059399 eV and xy ≈ 0.000126 eV/Å³. A simple shear
that adds h times y to x in both the cell and atomic positions gives
xy = −(dE/dh)/V at h = 0. Changing y by h times x at the same time
would measure twice that value. This convention also applies to molecular
virials and the optional D3 correction.

### Method

Restricted closed-shell SCC-DFTB2 with a Monkhorst–Pack k-mesh beyond Γ
(`set_k_points`; requires `boundary = lattice`). With k-point
weights \(w_k\) (\(\sum_k w_k = 1\)), complex Bloch matrices \(H^{0k}\),
\(S^k\) and density \(P^k\),

\[
E = \sum_k w_k\,\mathrm{Re}\,\mathrm{Tr}\bigl(P^k H^{0k}\bigr)
  + E^{(2)}[\{\Delta q\}] + E_{\mathrm{rep}},
\qquad
E^{(2)} = \tfrac12\sum_{AB}\Delta q_A\,\gamma_{AB}\,\Delta q_B,
\]

with \(\Delta q_A\) the **k-weighted** Mulliken fluctuation; the SCC shift
\(\varepsilon_A = \sum_B \gamma_{AB}\,\Delta q_B\) is real, k-independent, and
added onsite at every \(\mathbf{k}\). For fractional wavevector
\(\boldsymbol{\kappa}\) and \(\mathbf{T}=n_0\mathbf{a}_1+n_1\mathbf{a}_2+n_2\mathbf{a}_3\),

\[
H^{0k}_{\mu\nu}
  = \sum_{\mathbf{T}} e^{2\pi i\,\boldsymbol{\kappa}\cdot\mathbf{n}}\,
    H^{0,\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\quad
S^{k}_{\mu\nu}
  = \sum_{\mathbf{T}} e^{2\pi i\,\boldsymbol{\kappa}\cdot\mathbf{n}}\,
    S^{\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\]

with the Γ-path shell enumeration (`fill_sk_block_phased`). Mesh (CP2K / DFTB+ convention, `MonkhorstPack{.mesh = {N_0, N_1, N_2}}`,
sampled by `cpu::electronic::sample_kpoints`):
\(\kappa_d = (2r - N_d - 1)/(2 N_d)\), \(r = 1,\ldots,N_d\), uniform weight
\(1/(N_0 N_1 N_2)\) before folding. `gamma_centered = true` shifts every axis with an even
\(N_d\) by \(1/(2 N_d)\), so that the mesh contains Γ. `time_reversal = true` (default) folds
\(\pm\mathbf{k}\) pairs with doubled weight — exact for real-Hamiltonian
closed-shell densities. The default mesh `{1,1,1}` keeps the real Γ solver.
For this example Γ carries weight 1/3 and the folded pair at ±1/3
carries 2/3. The DFTB+ 26.1 reference uses all three points explicitly.
Multi-k mio also accepts collinear spin with spin constants.
[Periodic 3ob](#periodic-3ob) uses closed shells at 0 K. DFTB2+U requires Γ.

## dftb2-periodic-forces — Γ-PBC SCC-DFTB2 analytic forces — off-eq 1-D C chain {#dftb2-periodic-forces}

### Method

Closed-form nuclear forces for Γ-point periodic SCC-DFTB2 under the **same
lattice-image walk** used for the energy (\(H^0\), \(S\), \(\gamma\),
repulsive), so \(F=-\nabla E\) of the lattice-summed energy rather than a
min-image contraction. Matrices walk lattice translations with \(|\mathbf{T}|\)
up to the maximum pair cutoff (element `r_cut`; `enumerate_lattice` /
`lattice_images_for`):

\[
H^0_{\mu\nu} = \sum_{\mathbf{T}} H^{0,\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\quad
S_{\mu\nu} = \sum_{\mathbf{T}} S^{\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big).
\]

The force terms are those of [`dftb2-analytic-forces`](#dftb2-analytic-forces),
accumulated over every lattice image of \(B\) within \(r_\mathrm{cut}\) (with
the symmetric \(A\leftarrow B+\mathbf{T}\) bookkeeping, matching the energy). Self-images (\(A=A+\mathbf{T}\),
\(\mathbf{T}\ne\mathbf{0}\)) carry **zero** nuclear force (\(|\mathbf{T}|\) is
geometry-independent) but enter the virial.

### Recorded check

Two C atoms at (0, 0, 0) and (1.20, 0, 0) Å, orthorhombic \(L_x=2.8\),
\(L_y=L_z=12.0\) Å, so left/right image contacts sit at 1.20 Å and 1.60 Å
(plus farther shells inside \(r_\mathrm{cut}\approx 4.5\) Å) and
\(F_x\neq 0\); `calc_forces(frame)`, `tol = 1e-10`, `max_iter = 50`,
no dispersion.

| Quantity | Expected | Tol | Notes |
| -------- | -------: | --- | ----- |
| \(\|\sum_i F_{i,d}\|\) [eV/Å] | 0 | \(10^{-6}\) | each Cartesian |
| \(F_{0,x}\), \(F_{1,x}\) vs re-SCC FD [eV/Å] | identity | **\(1\times 10^{-5}\)** | \(h=10^{-4}\) Å, lattice-summed \(E\) |
| \(\lvert E_{\mathrm{PBC}}-E_{\mathrm{mol}}\rvert\) [eV] | \(> 0.05\) | — | the same dimer in a 20 Å cubic box |

The equilibrium \(r=1.4\) chain of [dftb2-periodic-gamma](#dftb2-periodic-gamma)
has vanishing force by symmetry and is not used.

## dftb2-periodic-gamma — Γ-point periodic SCC-DFTB2 — 1-D carbon chain {#dftb2-periodic-gamma}

### Method

Γ-point SCC-DFTB2 with `boundary = lattice`: lattice-summed two-centre
\(H^0\) and \(S\) and pair repulsive within the static SK cutoffs (element
`r_cut`), and the Ewald-summed \(\gamma\). When all \(L_d \gg r_\mathrm{cut}\)
only \(\mathbf{T}=\mathbf{0}\) contributes to \(H^0\)/\(S\). On this
homonuclear chain \(\Delta q\equiv 0\), so \(\gamma\) does not enter the
energy.

### Geometry

Two C atoms at (0, 0, 0) and (1.40, 0, 0) Å, orthorhombic \(L_x=2.8\) Å,
\(L_y=L_z=12.0\) Å: each carbon has nearest-neighbour contacts along \(\pm x\)
from the partner **and** its periodic images. The energy differs by several eV
from the same dimer with `DftbBoundary::cluster`. The reference record compares a
periodic polar cell with DFTB+.

## References

- M. Elstner, D. Porezag, G. Jungnickel, J. Elsner, M. Haugk, Th. Frauenheim,
  S. Suhai, G. Seifert, *Phys. Rev. B* **58**, 7260 (1998),
  DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)
- B. Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020),
  DOI 10.1063/1.5143190 (DFTB+ force module)
- M. Gaus, A. Goez, M. Elstner, *J. Chem. Theory Comput.* **9**, 338 (2013),
  DOI [10.1021/ct300849w](https://doi.org/10.1021/ct300849w) (3ob-3-1)
- C. Köhler, Th. Frauenheim, B. Hourahine, G. Seifert, M. Sternberg,
  *J. Phys. Chem. A* **111**, 5622 (2007),
  DOI [10.1021/jp068802p](https://doi.org/10.1021/jp068802p)
  (collinear spin-DFTB / DFTB+ spin constants)
- DFTB.org / dftbparams mio-1-1 and 3ob-3-1; DFTB+ 24.1
- Roadmap: [`docs/roadmap/semiempirical.md`](../../roadmap/semiempirical.md) §2

## Electronic temperature

For a stretched molecule, the frontier levels can be close enough that both
contribute to the density. Set the electronic temperature in kelvin when
constructing the method. This temperature stays fixed during the solve and
does not thermostat the nuclei.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.ones(2, dtype=np.uint32),
            "x": np.array([0.0, 2.1]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "electronic"
d = atv.semiempirical.DFTB2(
    atv.semiempirical.DftbSkSet.mio,
    boundary=atv.semiempirical.DftbBoundary.cluster,
    electronic_temperature=3000.0,
)
d.set_convergence(1e-12)
forces = d.calc_forces(frame)
print(d.last_occupations(), d.last_electron_count(), d.last_entropy())
print(d.last_internal_energy(), d.last_energy(), frame.meta["energy"])
# DFTB+ Total Electronic energy in eV (without +U)
print(d.last_internal_energy() - d.last_e_rep() - d.last_e_disp())
```

The default 0 K retains integer filling. Positive temperatures require an
even electron count and singlet multiplicity. Use mio for a lattice or
a cluster. With threeob use a cluster, including [molecular ions](#ionic-3ob).
Periodic dispersion, shell spin, on-site correction, +U and TD-DFTB are
incompatible with thermal filling. Molecular D3 contributes equally to
both energies. At Γ alone the occupations sum to `last_electron_count()`.

For a periodic mio calculation, supply the cell and choose a mesh.
Omitting `set_k_points` gives Γ alone. This example uses a stretched
hydrogen pair with three points along the first reciprocal vector.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.ones(2, dtype=np.uint32),
            "x": np.array([0.0, 2.1]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.ortho([4.5, 8.0, 8.0])
frame.meta["units_style"] = "electronic"
method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=3000.0)
method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
stress = method.calc_stress(frame)
occupations = method.last_occupations().reshape(2, 2)
print(np.average(occupations.sum(axis=1), weights=[2, 1]))
print(method.last_electron_count(), method.last_internal_energy(), method.last_energy())
print(stress)  # xx, yy, zz, xy, xz, yz in eV/Å³
```

All k points share one chemical potential. The restricted occupations
include both spins and lie in [0, 2]. Each sampled point contributes a
block in increasing band energy order. The mesh runs with the last axis
varying fastest. By default the first of each inversion pair carries both
weights, so the example retains −1/3 and Γ with weights 2/3 and 1/3.
With `time_reversal=False`, all three points have weight 1/3.
Only the weighted count \(N=\sum_k w_k\sum_i n_{ki}\) is fixed.

For a thermal mesh beyond Γ, Anderson mixing screens trial charge
updates with an estimate of the static response from the first spectrum.
This estimate uses atomic projectors in the Cholesky basis and a common
chemical potential. The convergence test still uses the largest unscreened
Mulliken charge residual. Energies and derivatives use the full eigensystem
of the accepted iteration.

At positive electronic temperature, changing the mesh or its time-reversal
setting clears the method's previous results, including stress and SCC
diagnostics. Evaluate the frame again to get results for the new mesh.
Setting the same mesh keeps the results.

`last_entropy()` reports \(s=S/k_B\). The internal energy
`last_internal_energy()` and the Mermin free energy
`last_energy()` use the Frame's energy unit. All three evaluation calls
publish \(F=U-k_BT s\) and the gross atomic charges in electrons. At fixed temperature
and electron count the occupation term in the derivative is
\(\mu\,dN=0\). Thus forces are the negative gradient of F, and mechanical
stress is minus its strain derivative per volume at fixed fractional k.
