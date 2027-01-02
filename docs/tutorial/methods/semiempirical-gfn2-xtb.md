# GFN2-xTB

GFN2-xTB (Bannwarth, Ehlert, Grimme, *J. Chem. Theory Comput.* **15**, 1652
(2019)) is the third-generation extended tight-binding Hamiltonian. Beyond
the isotropic shell-resolved SCC of GFN1 it carries anisotropic electrostatics
(AES): cumulative atomic dipoles **and** traceless quadrupoles interact
through a damped multipole kernel, with on-site anisotropic XC (AXC) kernels
\(d_{\mathrm{kernel}}\) and \(q_{\mathrm{kernel}}\), plus a self-consistent D4
dispersion. AES and D4 enter the SCC Fock as \(\partial E/\partial P\), so the
converged energy is stationary in \(P\) and the closed-form gradient is its
exact derivative. GFN-xTB is **not** DFTB3: the Hamiltonian and the tables
differ.

## Single point with forces

Use an isolated molecule containing H, B, C, N, O, F, P, S and Cl in any
combination. Supply atomic numbers and positions in Å. For wrapped coordinates,
supply image flags so the molecule can be reconstructed across cell faces.
The defaults are a neutral molecule
and a singlet, which requires an even valence electron count that fits the
basis. This example evaluates a distorted phosphine sulfide (H₃PS).

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([15, 16, 1, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([30.974, 32.06, 1.008, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.08, 1.360, -0.695, -0.635]))
atoms.insert("y", np.array([0.0, -0.06, 0.035, 1.153, -1.201]))
atoms.insert("z", np.array([0.0, 1.94, -0.47, -0.51, -0.44]))
frame["atoms"] = atoms

method = atv.semiempirical.GFN2(charge=0)
forces = method.calc_forces(frame)
print(frame.meta["energy"], frame["atoms"]["charge"])
print(forces)
print(method.last_scc_iterations(), method.last_scc_residual())
```

With these units the energy is in eV, Mulliken charges in e and forces in
eV/Å, in input order. `method.calc_energy(frame)` writes energy and charges only.
`method.last_energy()` (in the Frame's energy unit) and
`method.last_charges()` (e) describe the last successful solve. The SCC loop mixes populations and atomic multipoles
with `mix_beta` (default 0.4, greater than zero and at most one). The maximum
change in atomic units must fall below `tol` (default 1e-8) within
`max_iter` iterations (default 50) or the solve raises `RuntimeError`.

The iteration count includes intermediate orbital predictions. Before
accepting convergence, GFN2 recomputes the D4 charge shift and diagonalizes
the Fock matrix at the same input. The reported residual, energy and
forces use this final solve.

### Neighbor lists on a driver

`calc_energy`, `calc_forces` and `atv.single_point` build a full neighbor
list for the given molecule. On a driver, register a list explicitly.
For the H₃PS frame above, use a 4 Å cutoff and a 0.3 Å skin.

```python
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
driver.set_evaluator(atv.semiempirical.GFN2())
driver.run(frame)
print(frame.meta["energy"])
```

The molecular coordination function has a positive tail at every distance.
Use one rank and choose a cutoff in the driver's length unit that covers
the largest distance between atoms in the **unwrapped** molecule. Allow for
stretching and for all displacements in a finite-difference Hessian.
GFN2 checks the unwrapped distances before each SCC calculation. It raises
an error if a pair is missing from the list or exceeds the cutoff, even if
a closer periodic copy is listed. Repeating `Evaluate.run` on the same
geometry preserves this check across periodic faces. GFN2 uses the
difference between the atoms' image flags, so moving both atoms by the
same number of cells leaves the check unchanged. The molecular integrals
use positions relative to the first atom. A common image shift therefore
preserves the energy and forces in zero field. In a [static electric
field](#static-electric-field), a charged molecule retains the energy
contribution from its position relative to the input origin.

When the input and driver use different length units, GFN2 compares
the unwrapped distance and cutoff in Å. For example, a listed 1 Å bond
fits a 0.1 nm cutoff. Both a 1.25 Å bond along one axis and a bond with
components (0.75, 1, 0) Å fit a 0.125 nm cutoff. A smaller cutoff rejects
both. In the other direction, a 0.125 nm bond fits a 1.25 Å cutoff.
The single point leaves the input coordinates unchanged.

GFN2 clears its previous results when it starts an evaluation. If the
driver fails during setup, for example because no neighbor list was
registered, GFN2 may still report the previous energy and charges.

The list includes pairs strictly inside the cutoff plus the skin. GFN2
accepts a listed pair exactly at the cutoff. Use a positive skin at equality.
With zero skin, leave a margin for rounding when positions wrap across a
cell face. For example, for a 1 Å H₂ bond use a 1.01 Å cutoff with zero
skin or a 1 Å cutoff with a 0.3 Å skin.

In C++, `cpu::single_point(frame, gfn2)` supplies the list and writes energy,
charges and forces in the Frame's units. This also works when you pass
the method through a `cpu::Component&` reference. Include
`atomiverse/cpu/evaluate/single_point.h` for this helper.
For an explicit `cpu::Evaluate` driver, set `eval.set_units("metal")` for Å and eV.
Register `cpu::NeighborList<>{4.0, 0.3}` with `eval.set_neighbor` and
`cpu::semiempirical::GFN2{charge, multiplicity}` on `evaluate::Phase::evaluate`.
For the corresponding Hessian, use the same list settings on the Hessian driver.

```python
hessian = atv.vibration.Hessian()
hessian.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
hessian.set_evaluator(atv.semiempirical.GFN2())
print(hessian.run(frame).hessian.shape)
```

For an extended molecule, scale the cutoff with its size.
Raise the iteration limit if needed, for example
`method.set_max_iter(250)` for the Gly53 aldehyde.
The energy includes charge-dependent D4 pairs out to 50 Bohr and neutral
three-body dispersion with each edge limited to 25 Bohr. Contributions
decrease smoothly to zero over the last 0.05 Bohr of each range.
This affects both the total energy and the forces on long chains.

Gly24 and Gly53 aldehyde energies, Mulliken charges and all signed force
components were compared with xtb 6.8.0, including the two water components affected
by the 6.7.1 orientation error. The [reference record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn2-xtb/REFERENCE.md)
explains how the reference was checked.

## Boron and chlorine

For B and Cl, use the default cluster boundary, no solvent and
`spin_scale=0`. Boron contributes three electrons in four orbitals
(one 2s and three 2p). Chlorine contributes seven electrons and adds
five 3d polarization functions to its 3s and 3p basis.

This distorted BF₂Cl molecule has 24 valence electrons. The output lists
the energy in eV, Mulliken charges in e and signed forces in eV/Å.
The second row gives the force on Cl.

```python
import atomiverse as atv
import molpy
import numpy as np

bf2cl = molpy.Frame()
bf2cl.meta["units_style"] = "electronic"
bf2cl.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([5, 17, 9, 9], dtype=np.uint32))
atoms.insert("mass", np.array([10.81, 35.453, 18.998403163, 18.998403163]))
atoms.insert("x", np.array([0.03, 1.76, -0.74, -0.58]))
atoms.insert("y", np.array([-0.02, 0.17, 1.09, -1.23]))
atoms.insert("z", np.array([0.06, -0.11, 0.19, -0.09]))
bf2cl["atoms"] = atoms

gfn2 = atv.semiempirical.GFN2()
forces = gfn2.calc_forces(bf2cl)
print(gfn2.last_energy(), gfn2.last_charges())
print(forces)
```

## Electronic temperature

Use Fermi–Dirac occupations for a molecule with shared spatial
orbitals (`spin_scale=0`). The temperature is in kelvin. The default is
0 K and occupations remain integers through 0.1 K. The molecular charge
fixes the electron count. The multiplicity fixes the difference between
the alpha and beta counts.

```python
warm = atv.semiempirical.GFN2(electronic_temperature=300)
forces = warm.calc_forces(frame)
print(warm.last_occupations(), warm.last_electron_count())  # e
print(warm.last_entropy())  # in units of the Boltzmann constant
print(warm.last_energy(), warm.last_internal_energy())  # eV for this Frame
```

The energy on the Frame and in `last_energy()` is the Helmholtz free
energy \(A=U-TS\). Both energies use the Frame's units. The density that
determines the charges, multipoles and D4 interaction includes the thermal
occupations. The forces are the negative gradient of \(A\) at fixed temperature.
The change of occupations cancels the entropy derivative, so the same
occupations weight the orbital energies in the overlap force.

For the [methyl radical](#open-shell-molecules), set both arguments on
the same method and use the methyl Frame from that example.

```python
radical = atv.semiempirical.GFN2(multiplicity=2, electronic_temperature=10000)
forces = radical.calc_forces(frame)
alpha = radical.last_alpha_occupations()  # e per orbital
beta = radical.last_beta_occupations()  # e per orbital
print(alpha.sum(), beta.sum())  # 4 e and 3 e
```

The two spins share the orbital energies but have separate chemical
potentials. For \(N\) valence electrons and multiplicity \(M\), each SCC
step fills \((N+M-1)/2\) alpha and \((N-M+1)/2\) beta electrons. Heating
redistributes each population among the orbitals while preserving both
counts. The sum of the two arrays is `last_occupations()`. Entropy uses
the individual probabilities for each spin.

## Orbital spectrum

Return to the phosphine sulfide Frame from the first example. Read the
levels and occupations from the same converged calculation.

```python
method = atv.semiempirical.GFN2(electronic_temperature=300)
method.calc_energy(frame)
levels = method.last_orbital_energies()  # eV
occupations = method.last_occupations()  # electrons per level
print(method.last_homo_lumo_gap())  # eV
```

The arrays are independent copies in ascending energy order, including
repeated and unoccupied levels. Levels and gaps stay in eV for every Frame
unit style. The gap is the spacing across the integer alpha electron count
before thermal smearing. For separate spin channels, the levels and gap
refer to alpha, while occupations sum both channels by level index.

Before a successful calculation, after a failed solve or after changing
settings, the arrays are empty and the gap is NaN. The gap is also NaN if
there is no occupied level or no higher level.

## Molecular ALPB solvation

Use the isolated molecule above. The solvent reaction field acts on the
Mulliken charges during each SCC iteration. The fitted solvent contribution
includes the polar response, cavity surface energy, hydrogen bonding and a
constant shift (Ehlert et al., *J. Chem. Theory Comput.* **17**, 4250, 2021).
The standard state is 1 mol/L in both gas and solution.

```python
method.set_solvation(atv.semiempirical.ALPB("water"))
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_solvation_energy())
method.set_solvation(atv.semiempirical.ALPB("acetone"))
method.calc_forces(frame)
method.set_solvation(None)
method.calc_forces(frame)
```

Both energies use Frame units (eV here). The total includes the solvent
contribution evaluated at the solution density. Subtracting a separate
vacuum total also includes the cost of changing the density. Replacing
the solvent clears the previous results. In vacuum the solvent contribution
is zero after a successful call.

Standalone calls register a full neighbor list spanning the molecule.
For a driver, set the solvent before building and provide a full list
covering every pair throughout the run. Lattice boundaries are unsupported.

## GBSA in solution

For the molecule above, compare the solution and vacuum energies at the
same geometry. Select the model before building a driver.

```python
method.set_solvation(None)
method.calc_energy(frame)
vacuum = method.last_energy()
method.set_solvation(atv.semiempirical.GBSA("water"))
forces = method.calc_forces(frame)
print(method.last_energy() - vacuum, method.last_solvation_energy())  # eV
method.set_solvation(None)
```

The first value includes relaxation of the electron density. The second is
the solvent term at the converged solution density. Both refer to equal
volumes of gas and solution (1 mol/L in each phase). The fitted constant
is included once per molecule. No pressure correction is added.

GBSA couples Mulliken charges to the Still reaction field and the
charge-dependent hydrogen bond term at each SCC step. The surface term uses
a 230-point angular grid per atom. Forces include the response of the
surface and the Born radii to nuclear motion. Standalone calls register a
full neighbor list automatically. In a driver, supply a full list spanning
the molecule throughout its motion.

Use a fitted name in lowercase. The choices are `acetone`, `acetonitrile`,
`benzene`, `ch2cl2`, `chcl3`, `cs2`, `dmf`, `dmso`, `ether`, `hexane`,
`methanol`, `thf`, `toluene` and `water`. An unknown name raises
`ValueError`. Use `set_solvation(None)` to restore vacuum.

## Free energy in water

For an isolated neutral molecule or ion, use [CPCM-X](https://doi.org/10.1021/acs.jpca.3c04382)
to transfer the solute from a 1 mol/L ideal gas to a 1 mol/L solution at
298.15 K. Keep the electronic temperature at 0 K. CPCM-X requires
integer occupations and replaces any ALPB or GBSA model selected earlier.

```python
method = atv.semiempirical.GFN2(charge=0)
method.set_solvation(atv.semiempirical.CPCMX("water"))
result = method.calc_energy(frame)
print(result.energy_ha)  # solution energy in Hartree
print(method.last_gas_energy(), method.last_screened_energy())  # eV
print(method.last_solvation_energy())  # solution minus gas in eV
method.set_solvation(None)  # return to the gas phase
```

The first SCC calculation polarizes the solute inside a conductor.
The screened energy includes the cavity surface term. CPCM-X averages
the screening charges over surface segments and adds the restoring,
surface tension and standard state corrections. A second SCC calculation
gives the isolated gas energy and the Mulliken charges written to the Frame.
The iteration count includes both solves. Each has its own iteration limit.

The Frame receives the total solution energy. All `last_*` energies use
the Frame energy unit. Only water is tabulated. A request for another
solvent, a lattice, forces or stress raises an error. In a driver, register
a full neighbor list covering at least 12 Angstrom. The standalone call
registers it for you.

## Static electric field

Use the same isolated molecule and Frame as above. Supply a
finite Cartesian field in atomic units \(E_h/(e\,a_0)\), independent of the
Frame units. Each call replaces the previous field. Changing it clears
the method's last results and SCC diagnostics. A nonzero field requires
the cluster boundary because its linear potential is not periodic.

```python
method.set_max_iter(250)
method.set_electric_field((0.001, 0.0, 0.0))
forces_in_field = method.calc_forces(frame)
energy_in_field = method.last_energy()
print(method.electric_field, forces_in_field)
method.set_electric_field((0.0, 0.0, 0.0))
method.calc_energy(frame)
print("Relaxed energy shift (eV)", energy_in_field - method.last_energy())
```

The field couples to the Mulliken charges \(q_A\) and local electronic
dipoles \(\boldsymbol\mu_A\) at each SCC iteration. In atomic units the
extra energy is

\[
E_{\rm field}=-\mathbf F\cdot\sum_A(q_A\mathbf R_A+\boldsymbol\mu_A).
\]

Positions \(\mathbf R_A\) are measured in Bohr from the input coordinate
origin. Translating a molecule of net charge \(Q\) by \(\mathbf t\)
changes its energy by \(-Q\mathbf F\cdot\mathbf t\). The total force is
\(Q\mathbf F\). Individual forces include both the explicit \(q_A\mathbf F\)
and the effects of the relaxed density. The field stays fixed when the
molecule rotates.

## Open-shell molecules

Set `multiplicity` explicitly for a radical. Neutral methyl has seven valence
electrons. The doublet has three doubly occupied orbitals and one singly
occupied orbital. The following example uses a distorted geometry in Å.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array([[0, 0, 0], [1.09, 0.03, 0.02], [-0.56, 0.94, -0.04], [-0.51, -0.96, 0.05]])
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 1, 1, 1], dtype=np.uint32))
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
frame["atoms"] = atoms

method = atv.semiempirical.GFN2(charge=0, multiplicity=2)
method.set_convergence(2e-9)
method.set_max_iter(500)
forces = method.calc_forces(frame)
print(method.multiplicity, method.last_energy(), method.last_charges())
print(forces)
```

The total energy is about −96.92237 eV. For triplet O₂ use
`multiplicity=3` with the oxygen geometry. The 12 valence electrons
fill five pairs and two singly occupied orbitals.

For a spin-polarized doublet, replace the constructor in the methyl example
with `atv.semiempirical.GFN2(multiplicity=2, spin_scale=1.0)`. Four alpha
and three beta orbitals relax separately. The energy becomes −97.30786 eV.
The read-only `spin_scale` is a finite dimensionless multiplier. Zero
(the default) shares spatial orbitals and is required for periodic cells.
In C++ use `GFN2{0, 2, DftbBoundary::cluster, 1.0}` in `ATV::cpu::semiempirical`.

## Periodic energies and forces

Set `boundary=atv.semiempirical.DftbBoundary.lattice` to sum over periodic
images at Γ. The cell vectors are the **columns** of the cell matrix.
For a neutral singlet with three periodic axes, use the same Frame for
energy, Mulliken charges and signed nuclear forces.

```python
import atomiverse as atv

lattice = atv.semiempirical.DftbBoundary.lattice
method = atv.semiempirical.GFN2(boundary=lattice)
method.set_convergence(1e-9)
method.set_max_iter(250)
forces = method.calc_forces(frame)  # (atoms, 3), eV/Å in electronic units
print(frame.meta["energy"])  # eV per cell
print(frame["atoms"]["charge"])  # e per atom
```

For energy and charges alone use `method.calc_energy(frame)`. The example
below shows how to construct a periodic Frame. Translating an atom by
whole lattice vectors preserves its results. Doubling the cell changes the
states sampled at Γ, so compare each supercell with its own calculation.

The finite charge sum starts from the primary cell on all three axes for
crystals, including layers and chains. A rigid translation that moves atoms
across a face can change the residual of the truncated sum. Use the same
origin when comparing crystal energies. If all sites fit within less than
half a period in each of the three directions, the solver keeps the
cluster together even when it crosses a face.

## Periodic stress

Choose `DftbBoundary.lattice` explicitly for a neutral singlet cell
containing H, C, N, O or F with three periodic axes and positive volume.
The calculation samples the Γ point with integer occupations. Replication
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

At fixed fractional coordinates the virial is \(-\partial E/\partial
\epsilon\). Each image contributes its own displacement dyadic before
forces on equivalent atoms are combined. This keeps the self-image
virial even when the corresponding forces cancel. The overlap term uses
the occupied energy-weighted density. The shell interaction splits off
the periodic sums of \(1/r\) and \(1/r^3\), leaving a residual of order
\(r^{-5}\). The reciprocal phases are invariant under strain, while the
weights and multipole projections change. Normalized nearest-image
weights contribute their own derivatives. D4 includes the charge response
in the SCC potential and the three edge derivatives of each neutral triple.

## Method

**GFN2-xTB energy** (Bannwarth et al., *J. Chem. Theory Comput.* **15**, 1652
(2019), DOI 10.1021/acs.jctc.8b01176) — molecular SCC at zero spin scale:

\[
E = \operatorname{Tr}(P H^{0})
  + E_{\mathrm{IES}}
  + E^{(3)}
  + E_{\mathrm{rep}}
  + E_{\mathrm{D4}}
  + E_{\mathrm{AES}} + E_{\mathrm{field}}.
\]

| Term | Role |
| ---- | ---- |
| \(\operatorname{Tr}(P H^{0})\) | Occupied density on the extended-Hückel \(H^0\) (CN'-shifted self-energies, distance polynomial \(\Pi(R)\)); \(S\) from STO-\(n\)G |
| \(E_{\mathrm{IES}}\) | Shell-resolved (DFTB2-style) isotropic electrostatics, \(\gamma_{AB}\) with \(g_{\exp}=2\) |
| \(E^{(3)}\) | On-site cubic \(\frac13\sum_l \Gamma_l q_l^3\) in the shell charge \(q_l\) |
| \(E_{\mathrm{rep}}\) | Screened \(Z_{\mathrm{eff}}\) pair repulsion |
| \(E_{\mathrm{field}}\) | [Uniform field](#static-electric-field) coupled to charges and dipoles, zero by default |
| \(E_{\mathrm{D4}}\) | Self-consistent Grimme D4 (\(C_6\) scaled by the SCC Mulliken charges) — **Fock potential** \(\partial E/\partial q\); GFN2 damping \(s_6=1\), \(s_8=2.7\), \(a_1=0.52\), \(a_2=5\), \(s_9=5\) |
| \(E_{\mathrm{AES}}\) | Anisotropic electrostatics (charge–dipole \(f_3\), charge–quadrupole and dipole–dipole \(f_5\)) + dipole/quadrupole AXC on the cumulative multipoles of every atom (H included) — **Fock potential** |

Parameter path: static tables → double-exponential CN' (\(k_a=10\),
\(k_b=20\), 2 Bohr shift, \(4/3\)-scaled Pyykkö radii) → \(H^0\) with
\(\Pi(R)=\prod\bigl(1+k\,(R/(R_A+R_B))^{1/2}\bigr)\) (\(\Pi\) radius
O = 0.64 Å) and \(S\) → generalized eigen → Mulliken shell \(q\) and
cumulative multipoles \(\boldsymbol{\mu}, \Theta\) → SCC mix of the IES,
\(E^{(3)}\), AES and D4 potentials → band + IES + \(E^{(3)}\) + repulsion +
D4 + AES. The tables are in `basis_data/gfn2_xtb_tables.h`. Unsupported
\(Z\) throws.

\(H^{0}\) is the CN-shifted STO-\(n\)G valence Hamiltonian (tblite
`get_hamiltonian` scales \(k_{s}=1.85\), \(k_{p}=2.23\),
\(w_{\mathrm{exp}}=0.5\)). At 0 K the molecular charge is subtracted
from the reference valence population to obtain \(N\). For multiplicity
\(M=2S+1\), set \(u=M-1\) and \(b=(N-u)/2\). At zero spin scale, in order of increasing
energy, the first \(b\) spatial orbitals have weight 2, the next \(u\)
have weight 1 and the rest have weight 0. Both spins share one Hamiltonian.
These weights \(f_i\) enter both \(P=\sum_i f_i c_i c_i^\top\) and the Pulay
term through \(W=\sum_i f_i \varepsilon_i c_i c_i^\top\).

### Collinear spin polarization

For nonzero \(\lambda=\)`spin_scale`, occupy the lowest \(b+u\) alpha and
\(b\) beta orbitals with unit weights. Only the sum of the two densities
enters the ordinary GFN2 terms. Following [Moradi et al., Eqs. 2–3](https://arxiv.org/abs/2405.05761),
form the shell populations from \(D=P_\alpha-P_\beta\),

\[
m_i=\sum_{\mu\in i,\nu}D_{\mu\nu} S_{\mu\nu},\quad
v_A=\lambda W_A m_A,\qquad E_{\rm spin}=\tfrac12\sum_A m_A^\top v_A .
\]

The on-site matrices \(W_A\) in Hartree couple s, p and, where present, d
shells. The contraction costs linear work in the atom count. Symmetrizing
the density derivative adds \(\pm S_{\mu\nu}(v_i+v_j)/2\) to the common
Fock matrix. Both channels reuse one overlap factorization. A pair counted
once adds \(D_{\mu\nu}(v_i+v_j)\partial S_{\mu\nu}\) to the gradient and
both occupied spectra contribute to the Pulay term. The relaxed energy
change also includes the response of the ordinary terms.

The SCC mixer includes shell magnetizations. A final diagonalization of
both channels checks the maximum residual. For molecular comparisons,
`set_convergence(2e-9)` bounds every component, while tblite 0.8.0 at
accuracy 0.0001 uses an RMS threshold of \(2\times10^{-9}\) and energy
change below \(10^{-10}\) Hartree.

### Third-period shells

Phosphorus, sulfur and chlorine each add nine orbitals. The 3s and 3p shells use
four Gaussian primitives each and the 3d shell uses three. The reference
shell populations are (1.5, 3.5, 0) for P, (2, 4, 0) for S
and (2, 5, 0) for Cl. The empty
reference d shell participates in the eigenproblem and charge response.
The off-site couplings are \(K_{sd}=K_{pd}=2\) and \(K_{dd}=2.23\).
The cubic coefficient scales by 1, 1/2 and 1/4 for s, p and d.

For pairs involving d, each primitive pair shares one table per axis for
overlap and moments through second order. The derivative on the first
center uses \(2\alpha I_{i+1}-iI_{i-1}\) for Cartesian power \(i\).
After contraction, the six Cartesian products transform to five real
traceless harmonics. The work is linear in the number of primitive pairs
for fixed angular momenta. Both energies and derivatives omit pairs with
\(\alpha\beta R^2/(\alpha+\beta)>25\). One-center s–d quadrupoles and
p–d dipoles contribute even when the overlap vanishes.

### Anisotropic electrostatics {#anisotropic-electrostatics}

Moments are cumulative atomic multipoles of \(P\) on **every** atom (H
included), with the operator centred on the bra atom \(A\) of \(\kappa\):

\[
q_A = -\sum_{l\in A}\Delta n_l,
\qquad
\mu_{A,\alpha}
  = -\sum_{\kappa\in A}\sum_{\nu} P_{\kappa\nu}
    \langle\kappa|r_\alpha-R_{A,\alpha}|\nu\rangle,
\]

\[
\Theta_{A,\alpha\beta}
  = -\sum_{\kappa\in A}\sum_{\nu} P_{\kappa\nu}
    \bigl\langle\kappa\bigr|
      \tfrac32(r-R_A)_\alpha(r-R_A)_\beta
      -\tfrac12\delta_{\alpha\beta}\lvert r-R_A\rvert^2
    \bigl|\nu\bigr\rangle,
\]

with \(\Delta n_l=\mathrm{pop}_l-n^0_l\) the Mulliken shell population minus
its reference occupation. The \(R_A\)-centred integrals come from origin-0
\(S\), \(D^\alpha\), \(Q_{\alpha\beta}\): \(D^\alpha-R_{A,\alpha}S\) and the
Cartesian origin shift
\(q^{\mathrm{shift}}_{\alpha\beta}
 = Q_{\alpha\beta}-R_{\alpha}D_{\beta}-R_{\beta}D_{\alpha}+R_{\alpha}R_{\beta}S\),
mapped to the **traceless** \(3/2\) form
\(\tfrac32 q^{\mathrm{shift}}_{\alpha\beta}
 -\tfrac12\delta_{\alpha\beta}\operatorname{Tr}q^{\mathrm{shift}}\)
(tblite packed \((xx,xy,yy,xz,yz,zz)\)).

Pair damping uses a CN'-dependent AES radius (tblite `damped_multipole` 0d):

\[
R_{A}
  = R_{\mathrm{mp},A}
  + \frac{R_{\max}-R_{\mathrm{mp},A}}
        {1+\exp\bigl(-k_{\mathrm{aes}}(\mathrm{CN}_{A}
          -\mathrm{CN}_{\mathrm{mp},A}-\mathrm{shift})\bigr)},
\]

with \(k_{\mathrm{aes}}=4\), \(\mathrm{shift}=1.2\), \(R_{\max}=5\) Bohr, and
the same double-exponential CN' as \(H^0\). For pair \(AB\) with
\(r=\lvert\mathbf{r}\rvert\), \(\mathbf{r}=\mathbf{R}_{A}-\mathbf{R}_{B}\),
\(R_{\mathrm{avg}}=(R_{A}+R_{B})/2\),

\[
f_{n}(r)
  = \bigl(1+6(R_{\mathrm{avg}}/r)^{a_n}\bigr)^{-1},
\qquad a_3=3,\; a_5=4,
\qquad g_n=f_n/r^n.
\]

The energy assembled by `GFN2` (tblite `get_energy` / `amat_sq` /
`amat_sd`) is, for every pair \(A\neq B\),

\[
\begin{aligned}
E_{q\mu}
  &= g_{3}\,(q_{A}\boldsymbol{\mu}_{B}-q_{B}\boldsymbol{\mu}_{A})\!\cdot\mathbf{r},\\
E_{\mu\mu}
  &= g_{5}\bigl(
        (\boldsymbol{\mu}_{A}\!\cdot\boldsymbol{\mu}_{B})\,r^{2}
      - 3(\boldsymbol{\mu}_{A}\!\cdot\mathbf{r})(\boldsymbol{\mu}_{B}\!\cdot\mathbf{r})
      \bigr),\\
E_{q\Theta}
  &= g_{5}\bigl(
        q_{A}\,\mathbf{r}\!\cdot\Theta_{B}\!\cdot\mathbf{r}
      + q_{B}\,\mathbf{r}\!\cdot\Theta_{A}\!\cdot\mathbf{r}
      \bigr).
\end{aligned}
\]

\(\Theta\) is already the traceless \(3/2\) form, so no extra factor enters;
charge–quadrupole is even in \(\mathbf{r}\). On-site AXC (off-diagonal packed
quadrupole scaled by 2, tblite):

\[
E_{\mathrm{AXC}}
  = \sum_{A}
    \Bigl(
      d_{A}\lvert\boldsymbol{\mu}_{A}\rvert^{2}
    + q_{A}\bigl(
        \Theta_{xx}^{2}+2\Theta_{xy}^{2}+\Theta_{yy}^{2}
        +2\Theta_{xz}^{2}+2\Theta_{yz}^{2}+\Theta_{zz}^{2}
      \bigr)
    \Bigr).
\]

Dipole–quadrupole and quadrupole–quadrupole pair ranks are not GFN2 terms and
are not assembled.

### Tables

| Piece | Atomiverse | Reference |
| ----- | ---------- | --------- |
| H/B/C/N/O/F/P/S/Cl element rows (ζ, ε, Hubbard, \(d/q_{\mathrm{kernel}}\), AES radii) | `basis_data/gfn2_xtb_tables.h` | xtb `param_gfn2-xtb.txt` / tblite `gfn2.f90` |
| AES damping exponents (\(a_3=3\), \(a_5=4\)) | same header | tblite 0d molecular kernel |
| D4 damping | self-consistent D4 with GFN2 atom and hydrogen reference charges at the SCC charges + GFN2 \(s_{6,8,9},a_{1,2}\) | xtb GFN2 D4 |
| Other elements | **unsupported** (throw) | xtb is all-element |

O `qkernel` is tabulated and non-zero (\(-3.10828\times10^{-3}\) Eh); the
unit test `Gfn2XtbTables.ElementsTabulateOxygenMultipoleKernels` checks it.

Fluorine contributes seven electrons in one 2s and three 2p orbitals.
The parameters follow tblite 0.8.0 and xtb 6.8.0. The mctc-lib 0.7.0
coordination radius (0.64 Å) differs from the Hamiltonian polynomial
radius (0.60 Å). The AES damping radius is 2.4 Bohr. D4 uses the F and
HF reference charges from dftd4 4.3.1.

| Path | Role |
| ---- | ---- |
| `gfn2.h` | Public `GFN2` |
| `src/cpu/semiempirical/gfn2.cpp` | SCC with AES + self-consistent D4 in the Fock (`aes_eval`, `build_fock`) + analytic \(\nabla E\) (HF+Pulay, CN', \(\Pi\), IES, rep, D4, AES kernel + multipole-integral derivatives) |
| `src/cpu/scf/dftd4.cpp` | `internal::fixed_charge_dispersion`: D4 at given charges, \(\partial E/\partial q\), fixed-\(q\) forces |

## Common setup

Two water geometries (Å), both closed shell, charge 0, in a cubic 20 Å cell.

| Atom | \(Z\) | near-eq \((x,y,z)\) | stretched \((x,y,z)\) |
| ---- | ----: | ------------------- | --------------------- |
| O | 8 | \((0.00, 0.00, 0.00)\) | \((0.00, 0.00, 0.00)\) |
| H1 | 1 | \((0.96, 0.00, 0.00)\) | \((\mathbf{1.10}, 0.00, 0.00)\) |
| H2 | 1 | \((-0.24, 0.93, 0.00)\) | \((-0.24, 0.93, 0.00)\) |

The **near-eq 0.96 Å** geometry is used by `gfn2-quadrupole-aes` and `gfn-xtb-analytic-hessian`. The **stretched**
geometry (O–H 0.96 → **1.10** Å, so \(\|F\|\neq 0\)) is used by
`gfn2-xtb-forces` and `gfn2-aes-fock`.

Units: \(E\) [eV] on `kEnergy`; \(\mathbf{R}\) [Å]; \(\mathbf{F}\) [eV/Å];
internals in Hartree / Bohr (tblite convention). Conversions:
\(a_0=1/1.8897261245650618\) Å (CODATA); Ha → eV public write
\(27.211386245988\) (CODATA-2018, `units::kHartreeInEv`); Ha → eV for table
ε \(27.21138505\) (xtb/tblite `kXtbEvInHartree`); forces
\(F=-\nabla E\times\) `units::kHartreePerBohrInEvPerAngstrom`.

```cpp
cpu::Frame frame(3);                 // one geometry above: kAtom_x/y/z, kAtom_atomic_number = Z
frame.box = cpu::Box::cubic(20.0);
```

Build with `-DATV_BUILD_SEMIEMPIRICAL=ON -DATV_BUILD_EVALUATE=ON`.
Enable `ATV_BUILD_PYTHON` for the Python example and `ATV_BUILD_VIB` for
the C++ Hessian section.

## Oracle {#oracle}

The sections below use **xtb 6.7.1** (`edcfbbe`). The glycine aldehyde
comparison uses **xtb 6.8.0** (`103e542`). Both run with one thread.

```text
oracle: xtb
oracle_version: 6.7.1 (edcfbbe)
```

**Near-eq H₂O** (`xtb mol.xyz --gfn 2 --chrg 0 --uhf 0`): 6 AO, 4 shells, 8
electrons; HOMO–LUMO 14.519 eV; Mulliken \(q(\mathrm{O})=-0.563\),
\(q(\mathrm{H})=0.282/0.281\).

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | **−5.070383095219** | Eh |
| SCC | −5.104517627658 | Eh |
| isotropic ES | +0.031400392671 | Eh |
| anisotropic ES | +0.000610908598 | Eh |
| anisotropic XC | −0.000805309300 | Eh |
| dispersion | −0.000141270483 | Eh |
| repulsion | +0.034134532439 | Eh |

**Stretched H₂O** (`xtb mol.xyz --gfn 2 --chrg 0 --uhf 0 --acc 1.0 --grad`): 6 AO, 4 shells, 8 electrons;
HOMO–LUMO 10.606 eV; Mulliken \(q(\mathrm{O})=-0.549\),
\(q(\mathrm{H})=0.271/0.277\).

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | **−5.058625058504** | Eh |
| SCC | −5.080060971331 | Eh |
| isotropic ES | +0.031320691734 | Eh |
| anisotropic ES | +0.001306928885 | Eh |
| anisotropic XC | −0.000150463849 | Eh |
| dispersion | −0.000143706605 | Eh |
| repulsion | +0.021435912826 | Eh |
| HOMO–LUMO | 10.605534434298 | eV |
| \(\|\nabla E\|\) | 0.109121448851 | Eh/\(a_0\) |

xtb \(\nabla E\) [Eh/\(a_0\)]:

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| O | −7.5243103995119×10⁻² | −1.7310256877367×10⁻² | ~0 |
| H1 | +7.5511039446358×10⁻² | +1.5529339054184×10⁻² | ~0 |
| H2 | −2.6793545123835×10⁻⁴ | +1.7809178231828×10⁻³ | ~0 |

On both geometries the Atomiverse energy agrees with xtb within
\(10^{-7}\) eV.

**xtb y-gradient orientation artifact.** At the stretched orientation (O at
the origin, H1 on the \(x\) axis) the O / H1 \(y\)-gradients xtb 6.7.1 prints
are not the derivative of its own energy. Central FD of xtb 6.7.1 energies
(\(h=10^{-3}\) Å) gives \(g_{O,y}=-1.942\times10^{-3}\),
\(g_{H1,y}=+1.620\times10^{-4}\) Eh/\(a_0\); xtb on the same molecule rotated
0.5 rad about \(z\) and translated prints \(-1.943\times10^{-3}\) /
\(+1.620\times10^{-4}\) (rotated back); tblite 0.4.0 prints
\(-1.9425\times10^{-3}\) / \(+1.6183\times10^{-4}\); Atomiverse gives
\(-1.9428\times10^{-3}\) / \(+1.6203\times10^{-4}\). The tabled
\(-1.731\times10^{-2}\) / \(+1.553\times10^{-2}\) are not GFN2 gradients.
Atomiverse matches FD of xtb’s own energies, rotated-frame xtb and tblite
0.4.0 to \(\le 1\times10^{-6}\) Eh/\(a_0\).

## Limitations

- **H/B/C/N/O/F/P/S/Cl tables only.** Unsupported \(Z\) throws.
  Lattice calculations, fitted solvents and nonzero spin polarization
  are limited to H, C, N, O, F, P and S.
- **Spin populations.** Both \(b\) and \(u\) must be
  nonnegative integers and \(b+u\) must fit the basis. An odd electron
  count with the default singlet raises an error. Set the spin multiplicity
  explicitly for open shells. Thermal smearing requires an isolated
  molecule with shared spatial orbitals. The symmetric singlet initial guess does
  not seed broken spin symmetry.
- **No dipole–quadrupole / quadrupole–quadrupole pair ranks** (not GFN2
  terms).
- ALPB, GBSA and CPCM-X require an isolated molecule. CPCM-X provides
  energies only, in water with integer occupations.
- sTDA is outside this method. GFN-FF is a separate classical force field.

Sibling methods: GFN0 is [`gfn0-xtb-forces`](semiempirical-gfn0-xtb.md#gfn0-xtb-forces) /
[`gfn0-xtb-analytic-hessian`](semiempirical-gfn0-xtb.md#gfn0-xtb-analytic-hessian);
GFN1 [`gfn1-xtb-organic`](semiempirical-gfn1-xtb.md#gfn1-xtb-organic) /
[`gfn1-xtb-forces`](semiempirical-gfn1-xtb.md#gfn1-xtb-forces).
IPEA energy / \(G\) / FD Hessian / VIP/VEA are [`ipea-xtb-small`](semiempirical-ipea-xtb.md#ipea-xtb-small) /
[`ipea-xtb-forces`](semiempirical-ipea-xtb.md#ipea-xtb-forces) /
[`ipea-xtb-analytic-hessian`](semiempirical-ipea-xtb.md#ipea-xtb-analytic-hessian) /
[`ipea-xtb-vip`](semiempirical-ipea-xtb.md#ipea-xtb-vip).

## References

- C. Bannwarth, S. Ehlert, S. Grimme, *J. Chem. Theory Comput.* **15**, 1652
  (2019), DOI [10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176)
- C. Bannwarth et al., *WIREs Comput. Mol. Sci.* **11**, e01493 (2021) (xtb)
- tblite `coulomb/multipole.f90` `get_potential`; `scf/potential.f90`
  `add_vmp_to_h1`; `get_hamiltonian_gradient`; `get_multipole_gradient_0d`;
  `damped_multipole` molecular 0d
- xtb inputs and outputs: [`tools/tb_oracle/inputs/xtb`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/xtb)

## gfn2-xtb-forces — analytic nuclear forces, stretched H₂O {#gfn2-xtb-forces}

### Summary

Closed-form nuclear gradient of GFN2-xTB on the stretched water. Because AES
and the self-consistent D4 are in the SCC Fock ([`gfn2-aes-fock`](#gfn2-aes-fock)),
\(\mathbf{F}=-\nabla E\) is the exact derivative of the converged energy —
Hellmann–Feynman + Pulay on \(\partial S\), CN' and \(\Pi(R)\) chains through
\(H^0\), IES \(\partial\gamma/\partial R\), pair repulsion, fixed-charge D4,
and the AES kernel plus frozen-\(P\) \(\partial\boldsymbol{\mu}/\partial R\),
\(\partial\Theta/\partial R\) — written to `frame.span(kAtom_f*)` in eV/Å.
This is the quantity of xtb `--gfn 2 --grad`, **not** a \(6N\) re-SCC
finite-difference.

### Ionic forces

`GFN2::calc_forces(frame)` returns the forces. xtb
prints \(\nabla E\) [Eh/\(a_0\)]; Atomiverse stores \(\mathbf{F}=-\nabla E\) [eV/Å]:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial\mathbf{R}_A}
=
\mathbf{F}_A^{H^{0}}
+ \mathbf{F}_A^{\mathrm{IES}}
+ \mathbf{F}_A^{\mathrm{rep}}
+ \mathbf{F}_A^{\mathrm{D4}}
+ \mathbf{F}_A^{\mathrm{AES}},
\]

with equal and opposite contributions for each molecular pair.
Both the coordination sum and its derivative use the same distinct
neighbors. For a pair at distance \(r\), the same count \(f(r)\) enters
both coordination numbers. With \(u_i=\partial E/\partial\mathrm{CN}'_i\)
from the shell levels and AES damping, the force on \(i\) from this chain is
\(-(u_i+u_j) f'(r)(\mathbf R_i-\mathbf R_j)/r\). The partner receives its
negative. D4 has its own coordination function.

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H^0\) + Pulay | \(2\,\mathrm{Tr}\!\bigl((P\odot H^0-W)\,\partial S/\partial R\bigr)\) plus shell-polynomial \(\partial\Pi/\partial R\); \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| Self-energy CN' chain | \(\sum_A (\partial E_{H^0}/\partial\varepsilon_A)\,(\partial\varepsilon_A/\partial\mathrm{CN}'_A)\,(\partial\mathrm{CN}'_A/\partial R)\) |
| IES \(\gamma\) (fixed \(q\)) | \(\sum_{ij} q_i q_j\,(\partial\gamma_{ij}/\partial R)\) |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) of the GFN2 \(Z_{\mathrm{eff}} e^{-\alpha r^{k_{\exp}}}/r\) pair (\(k_{\exp}=1.5\), light–light \(1.0\)) |
| D4 | Two-body + ATM D4 forces at the fixed SCC charges; the charge response is carried by the Fock |
| AES kernel + multipoles | tblite `get_multipole_gradient_0d`: explicit charge–dipole, dipole–dipole, charge–quadrupole geometry + CN'\(\to R_{\mathrm{mp}}\) damping chain, plus frozen-\(P\) \(\partial\boldsymbol{\mu}/\partial R\), \(\partial\Theta/\partial R\) through the dipole / quadrupole integrals (incl. AXC) |

Because the SCC energy is stationary in \(P\), no response term appears:
\(\mathrm{d}E/\mathrm{d}R=\partial E/\partial R|_P-\operatorname{Tr}(W\,\partial S/\partial R)\).

### Implementation

```cpp
cpu::semiempirical::GFN2 gfn2;       // charge 0
cpu::Evaluate eval;
eval.set_units("metal");             // Å, eV
eval.set_neighbor(cpu::NeighborList<>{2.0, 0.3}); // Å, including stretched H–H distance
eval.on(evaluate::Phase::evaluate).add_ref(gfn2);
eval.build();
eval.run(frame);                     // stretched geometry
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation (xtb)

The xtb values are the stretched-geometry tables under [Oracle](#oracle).

| Quantity | xtb 6.7.1 | Difference of Atomiverse |
| -------- | --------: | -----------------------: |
| \(E\) | **−5.058625058504 Eh** | \(5.5\times10^{-8}\) eV |
| \(F_{O,x}\) | **+3.869155970641 eV/Å** | \(2.6\times10^{-6}\) eV/Å |

The xtb 6.7.1 value of \(F_{H1,y}\) (−0.7986 eV/Å) has the orientation error
described under [Oracle](#oracle); Atomiverse gives −0.0083 eV/Å. The analytic
forces agree with central differences of the energy (\(h=10^{-4}\) Å) within
\(5.4\times10^{-7}\) eV/Å.

### Performance

The analytic path is one SCC + one gradient; a \(6N\) FD would need 18 energy
solves. xtb takes 0.018 s with one thread.

## gfn2-aes-fock — AES and D4 in the SCC Fock, stretched H₂O {#gfn2-aes-fock}

### Summary

AES — charge–dipole, dipole–dipole, charge–quadrupole, and dipole/quadrupole
AXC on the cumulative atomic multipoles of every atom (H included) — and the
self-consistent D4 enter the **SCC Fock** as \(\partial E/\partial P\). The SCC
energy is therefore stationary in \(P\), and the closed-form
\(\mathbf{F}=-\nabla E\) of [`gfn2-xtb-forces`](#gfn2-xtb-forces) is the exact
derivative of the energy. In every SCC iteration, multipoles \(\to\)
potential \(\{v, \mathbf{v}^\mu, \mathbf{v}^\Theta\}\) \(\to\) \(H\).
The calls and the comparison with xtb are those of
[`gfn2-xtb-forces`](#gfn2-xtb-forces).

### AES and D4 potential in the Fock

tblite `coulomb/multipole.f90` `get_potential` differentiates
\(E_{\mathrm{AES}}+E_{\mathrm{AXC}}\) w.r.t. \(\{q, \boldsymbol{\mu},
\Theta\}\) at frozen geometry / damping radii (pair kernel and AXC under
[Anisotropic electrostatics](#anisotropic-electrostatics)); the
self-consistent D4 adds \(\partial E_{\mathrm{D4}}/\partial q_A\) to the
charge channel. Per pair (and symmetrically for \(B\) with
\(\mathbf{R}\to-\mathbf{R}\), \(\mathbf{R}=\mathbf{R}_A-\mathbf{R}_B\)):

\[
\begin{aligned}
v_A
  &\mathrel{+}= g_3\,\boldsymbol{\mu}_B\!\cdot\mathbf{R}
              + g_5\,\mathbf{R}\!\cdot\Theta_B\!\cdot\mathbf{R},\\
\mathbf{v}^\mu_A
  &\mathrel{+}= -g_3\,q_B\,\mathbf{R}
              + g_5\bigl(\boldsymbol{\mu}_B\,r^2
                - 3\,\mathbf{R}\,(\boldsymbol{\mu}_B\!\cdot\mathbf{R})\bigr),\\
\mathbf{v}^\Theta_A
  &\mathrel{+}= g_5\,q_B\,\mathbf{R}\mathbf{R},
\end{aligned}
\]

and on site \(v_A \mathrel{+}= \partial E_{\mathrm{D4}}/\partial q_A\),
\(\mathbf{v}^\mu_A \mathrel{+}= 2d_A\boldsymbol{\mu}_A\),
\(\mathbf{v}^\Theta_A \mathrel{+}= \partial E_{\mathrm{AXC}}/\partial\Theta_A\).
AXC on packed \(\Theta\) uses the tblite off-diagonal scale 2 in the
energy, hence 4 in the potential (diag \(2 q^{\mathrm{kern}}\Theta_{ii}\)).

tblite `scf/potential.f90` `add_vmp_to_h1` then folds those channels into
the SCC Hamiltonian (`build_fock` in `gfn2.cpp`), for
\(\kappa\in A\) in shell \(l\), \(\nu\in B\) in shell \(l'\):

\[
\begin{aligned}
H_{\kappa\nu}
  &= H^0_{\kappa\nu}
  + \tfrac12 S_{\kappa\nu}\,(v_l+v_{l'})\\
  &\quad - \tfrac12\sum_\alpha
      \bigl[
        v^\mu_{A,\alpha}\langle\kappa|r_\alpha-R_{A,\alpha}|\nu\rangle
      + v^\mu_{B,\alpha}\langle\nu|r_\alpha-R_{B,\alpha}|\kappa\rangle
      \bigr]\\
  &\quad - \tfrac12\sum_k
      \bigl[
        v^\Theta_{A,k}\,\theta^{A}_{k,\kappa\nu}
      + v^\Theta_{B,k}\,\theta^{B}_{k,\nu\kappa}
      \bigr],
\end{aligned}
\]

with \(\theta^A\) the traceless \(R_A\)-centred quadrupole integrals and
\(v_l=\partial E/\partial\Delta n_l
=\sum_{l''}\gamma_{ll''}\Delta n_{l''}-\Gamma_l\Delta n_l^2-v_A\) (IES,
\(E^{(3)}\) in the shell charge, AES + D4 charge channel). Every atom
carries all three channels. After the generalized eigen, \(\Delta n\),
\(\boldsymbol{\mu}\) and \(\Theta\) are rebuilt from the new \(P\), mixed
together, and the loop repeats until their largest change is below
`tol`. \(H=\partial E/\partial P\), so the converged energy is
stationary in \(P\), and
\(\mathrm{d}E/\mathrm{d}R=\partial E/\partial R|_P-\operatorname{Tr}(W\,\partial S/\partial R)\).

## gfn2-quadrupole-aes — quadrupole AES energy, near-eq H₂O {#gfn2-quadrupole-aes}

### Summary

GFN2 total energy of near-eq water, which includes the charge–quadrupole AES
\(E_{q\Theta}\) and the quadrupole AXC terms.

### Implementation

```cpp
cpu::semiempirical::GFN2 gfn2;
gfn2.set_convergence(1e-8);
gfn2.calc_energy(frame);                     // near-eq geometry

const double E_eV = frame.meta.get(kEnergy);
const double xtb_eV = -5.070383095219 * units::kHartreeInEv;
```

### Validation (vs xtb)

xtb 6.7.1 (`xtb mol.xyz --gfn 2 --chrg 0 --uhf 0`) gives
**−5.070383095219 Eh**; the terms are listed under [Oracle](#oracle).
Atomiverse differs by \(7.3\times10^{-8}\) eV. xtb takes 0.155 s with one
thread, of which the SCC takes 0.115 s.

## gfn-xtb-analytic-hessian — GFN1/GFN2 FD Hessian, near-eq H₂O vs xtb `--hess` {#gfn-xtb-analytic-hessian}

### Summary

Nuclear Hessian of **GFN1-xTB** and **GFN2-xTB** on the near-eq
water, assembled as a **\(6N\) central finite difference of the analytic
gradient** (\(h=10^{-3}\) Å) through `cpu::vib::Hessian` with
`cpu::semiempirical::GFN1` / `GFN2` on
`vib::Phase::force` — the same shape as
[`gfn0-xtb-analytic-hessian`](semiempirical-gfn0-xtb.md#gfn0-xtb-analytic-hessian),
**not** a closed-form \(\partial^2 E/\partial R_i\partial R_j\) kernel. xtb 6.7.1 `--gfn 1 --hess` / `--gfn 2 --hess` prints an
**analytical** Hessian (log: “analytical hessian”). Because the GFN2 gradient
is the exact derivative of its SCC energy, the GFN2 FD Hessian differs from
xtb only by FD step and masses, as for GFN1. After mass-weighting (IUPAC-2013
from \(Z\)) and TR projection the three vibrational wavenumbers are written
on `HessianResult::frequencies` [cm⁻¹]; the Cartesian matrix is
`HessianResult::hessian` [eV/Å²].

### Method

The GFN1 energy (Grimme, Bannwarth, Shushkov, *J. Chem. Theory Comput.*
**13**, 1989 (2017), DOI
[10.1021/acs.jctc.7b00118](https://doi.org/10.1021/acs.jctc.7b00118)) and its
analytic gradient are described on the [GFN1-xTB page](semiempirical-gfn1-xtb.md#gfn1-xtb-forces):

\[
E = \mathrm{Tr}(P H_0)
  + \tfrac12 q\,\gamma\,q
  + \tfrac13 \Gamma q^3
  + E_{\mathrm{rep}}
  + E_{\mathrm{D3}},
\]

Klopman–Ohno SCC (\(g_{\exp}=2\), harmonic-mean hardness), frozen-\(q\)
\(\partial E_\Gamma/\partial R=0\), pair
\(Z^{\mathrm{eff}}_A Z^{\mathrm{eff}}_B\,e^{-\sqrt{\alpha_A\alpha_B}\,r^{1.5}}/r\),
D3(BJ) GFN1 set \(s_6=1\), \(s_8=2.4\), \(a_1=0.63\), \(a_2=5.0\) (xtb
\(s_9=0\)); hydrogen double-ζ (1s + orthogonalized 2s polarization); tables in
`basis_data/gfn1_tables.h`.
The GFN2 energy and gradient are [above](#gfn2-xtb-forces).

Central FD of the analytic forces, then symmetrized. With \(g=-F\) and
\(h=10^{-3}\) Å (`cpu::vib::kHessianStepAngstrom`):

\[
H_{ij}
  \approx
  \frac{g_i(+h\,e_j)-g_i(-h\,e_j)}{2h},
  \qquad
  H\leftarrow\tfrac12(H+H^\top).
\]

For \(N=3\) this is a fixed **\(6N=18\)** force budget plus one finalize
pass (restore \(R_0\), mass-weight, TR-project, diagonalize). The driver
is `cpu::vib::Hessian` (`Driver<vib::Phase>`); stages
`setup → displace → force → accumulate → diagonalize → thermochem →
end_of_step`. Masses for \(\omega\) come from IUPAC-2013 `mass_amu(Z)`
(`kAtom_atomic_number`), **not** `kAtom_mass`.

**Not included.** Closed-form \(\partial^2 E/\partial R_i\partial R_j\)
(CPHF / GFN second-derivative kernel). IR intensities from an APT (the FD
driver does not solve CPHF).

### Settings

| Knob | Value |
| ---- | ----- |
| System | Near-eq H₂O (same xyz as `gfn1-xtb-forces` / `gfn0-xtb-analytic-hessian`; **not** the 1.10 Å stretch of `gfn2-xtb-forces`) |
| GFN1 | `--gfn 1 --chrg 0 --uhf 0 --acc 0.01 --hess` |
| GFN2 | `--gfn 2 --chrg 0 --uhf 0 --acc 0.01 --hess` |
| Hessian | `cpu::vib::Hessian`, \(h=10^{-3}\) Å central FD of closed-form \(G\) |
| Units | \(H\) [eV/Å²]; \(\omega\) [cm⁻¹] |
| Conversion | \(a_0=0.529177210903\) Å (CODATA `units::kBohrInAngstrom`); \(H[\mathrm{eV}/\mathrm{Å}^2]=H[\mathrm{Eh}/a_0^2]\times 27.211386245988/(0.529177210903)^2\) |
| Thermochemistry | \(T=298.15\) K, \(P=1.01325\) bar, multiplicity 1, \(\sigma=1\); empty recorder paths |

xtb reports “incompletely optimized geometry” for both methods; all three
vibrational eigenvalues are real.

```cpp
cpu::semiempirical::GFN1 gfn1;
// Empty recorder paths: do not write frequencies.tsv / mode_*.xyz.
cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
hess.on(vib::Phase::force).add(std::move(gfn1));
hess.build();
const cpu::vib::HessianResult res = hess.run(frame);
// res.hessian: [9,9] dense, eV/Å²; res.frequencies: 3 modes, cm⁻¹
// The displacements use a private copy; `frame` does not change.
```

For GFN2, use `cpu::semiempirical::GFN2` in place of `GFN1` and call
`hess.set_neighbor(cpu::NeighborList<>{2.0, 0.3})` before `hess.build()`.
The 2 Å cutoff covers every displaced water geometry in this example.

| Path | Role |
| ---- | ---- |
| `hessian.h` | `cpu::vib::Hessian` FD preset |
| `hessian_result.h` | `HessianResult` (\(H\), \(\omega\), \(n_{\mathrm{imag}}\)) |
| `hessian_workspace.h` | \(h=10^{-3}\) Å (`kHessianStepAngstrom`) |

### Validation (xtb)

Command: `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --hess`
(`OMP_NUM_THREADS=1`); `--gfn 2` for GFN2.

**xtb projected \(\omega\) [cm⁻¹]** (six translations and rotations projected
out):

| Mode | Assignment | GFN1 xtb 6.7.1 | GFN2 xtb 6.7.1 |
| ---- | ---------- | -------------: | -------------: |
| \(\omega_1\) | bend | **1474.96** | **1565.10** |
| \(\omega_2\) | symmetric stretch | **3657.78** | **3634.95** |
| \(\omega_3\) | antisymmetric stretch | **3761.56** | **3643.62** |

xtb also printed TOTAL ENERGY **−5.768641651774 Eh** (GFN1) /
**−5.070383095219 Eh** (GFN2) and Cartesian \(H_{O_x,O_x}=0.5466593694\)
/ \(0.5210291876\) Eh/\(a_0^2\), which is 53.12087 / 50.63029 eV/Å².

Absolute differences of Atomiverse:

| | GFN1 | GFN2 |
| - | ---- | ---- |
| \(E\) | \(1.2\times10^{-7}\) eV | \(7.3\times10^{-8}\) eV |
| \(\omega_1\) / \(\omega_2\) / \(\omega_3\) | 0.04 / 0.20 / 5.33 cm⁻¹ | 0.05 / 5.41 / 0.83 cm⁻¹ |
| \(H_{O_x,O_x}\) | \(0.108\) eV/Å² | \(0.104\) eV/Å² |

The frequency and Hessian differences come from the FD step and from
IUPAC-2013 against isotope masses.

### Performance

Atomiverse uses 18 force evaluations; xtb 6.7.1 has an analytical Hessian.
Times with one thread:

| Case | xtb process [s] | xtb printed [s] | Atomiverse [s] |
| ---- | --------------: | --------------: | -------------: |
| H₂O GFN1 | 0.03 | 0.020 | \(3.2\times10^{-3}\) |
| H₂O GFN2 | 0.02 | 0.012 | \(1.4\times10^{-3}\) |

### Limitations

- **FD of analytic \(G\), not closed-form \(H\).** Cost is
  \(O(N_{\mathrm{atoms}})\) GFN1/GFN2 force evaluations.
- **Off-eq geometry.** xtb warns “incompletely optimized”; frequencies are
  still all real. Do not cite these \(\omega\) as a GFN1/GFN2 minimum of
  water.
- No IR intensities.
