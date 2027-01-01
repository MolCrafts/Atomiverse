# SCC-DFTB3

## Molecular 3ob-3-1

Use a molecule or ion containing H, C, N or O. The molecular
calculation uses raw distances even when the Frame carries a box. It does
not include periodic images or cell stress.
[Molecular ions](#molecular-ions), [open shells](#molecular-collinear-spin)
and molecules with an explicit
[electronic temperature](#electronic-temperature) use the published
Hubbard derivatives by default. For other neutral molecules, supply the
derivatives in Hartree explicitly. The read-only property `method.hubbard_du_ha`
returns the table indexed by atomic number, or `None` if no table is set.
An absent table, a nonfinite entry or a zero
for a required element in a partially filled table raises an error. For
a 3ob cluster, `method.set_hubbard_derivatives([0.0] * 96)` explicitly
selects the second-order limit for both ground and excited states.
Also call `method.set_hydrogen_damping(None)` to recover ordinary undamped
3ob DFTB2. See [third-order singlets](semiempirical-td-dftb.md#third-order-singlets)
for the response calculation.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.98, -0.26]))
atoms.insert("y", np.array([0.0, 0.02, 0.96]))
atoms.insert("z", np.array([0.0, -0.03, 0.12]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
method.set_convergence(1e-10)
method.set_max_iter(200)
method.set_hydrogen_damping(3.5)
print(method.hydrogen_damping)
method.calc_energy(frame)
print(frame.meta["energy"], frame["atoms"]["charge"])
print(method.calc_forces(frame))
print(method.last_scc_iterations(), method.last_scc_residual())
```

Frame values follow the run unit style, and so do `last_energy()`,
`last_e2()` and `last_e3()`. In this example energy is in eV, gross Mulliken charges in elementary charges and
forces in eV/Å. A positive charge denotes electron loss. Both calls
replace energy and charges. Only `calc_forces` replaces the three force columns
and returns an array of shape `(N, 3)`. A driver launch adds energy and
requested forces to the other contributions.
For a single evaluation through the driver, use the same geometry in Å
and the `metal` run style. Read the results from the Frame.

```python
frame.meta["units_style"] = "metal"
atv.Evaluate(units="metal").set_evaluator(method).run(frame)
print(frame.meta["energy"], frame["atoms"]["charge"], frame["atoms"]["fx"])
```

The driver reuses the molecular workspace across geometry changes and atom
reordering. Start a new driver run if the atom count, basis size or number
of electrons changes. Each evaluation starts with an empty mixing
history and distributes the total charge equally among the atoms.

The stopping criterion is the maximum change in charge or spin population in e.
The defaults are `tol = 1e-8`, `max_iter = 50` and `mix_beta = 0.65`
for 3ob. Exhausting the budget raises an error.

### Electronic temperature

For a small orbital gap, set a finite electronic temperature in K. A 3ob
cluster then uses the published Hubbard derivatives. You can override them
with `set_hubbard_derivatives`. Passing `electronic_temperature=0.0` selects
the same table at zero temperature. Levels below a gap are doubly occupied.
If the frontier is degenerate within 1e-12 Ha, its orbitals share the remaining
electrons equally.

```python
threeob = atv.semiempirical.DftbSkSet.threeob
warm = atv.semiempirical.DFTB3(threeob, electronic_temperature=300.0)
forces = warm.calc_forces(frame)
print(warm.last_occupations(), warm.last_electron_count())  # e
print(warm.last_internal_energy(), warm.last_energy())  # Frame energy units
print(warm.last_entropy())  # units of k_B
```

At each SCC step the chemical potential fixes the total electron count.
Each spatial orbital can hold up to two electrons. The resulting density
determines the charges and internal energy \(E\). The Frame and
`last_energy()` report the Mermin free energy \(F=E-TS\).
Forces are the negative gradient of \(F\) at fixed temperature and electron count.
The temperature argument requires a neutral closed-shell 3ob molecule.
For `td_casida`, use zero temperature.

### Molecular collinear spin

For a radical, choose the multiplicity \(2S+1\) at construction. A doublet
has one more alpha than beta electron. A triplet has two more.
Open shells start with the published 3ob Hubbard derivatives. For example,
evaluate the amidogen radical at 0 K with positions in angstrom.

```python
se = atv.semiempirical
radical = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([7, 1, 1], dtype=np.uint32),
            "x": np.array([0.0, 1.07, -0.53]),
            "y": np.array([0.0, 0.05, 0.97]),
            "z": np.array([0.0, 0.0, 0.14]),
        }
    }
)
radical.meta["units_style"] = "electronic"
model = se.DFTB3(se.DftbSkSet.threeob, multiplicity=2)
model.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
forces = model.calc_forces(radical)
print(model.last_energy(), model.last_e3(), model.last_mulliken_spin())
```

The spin constants are in Hartree. By default each atom uses the diagonal
entry for its outer shell. With `shell_resolved=True` the full matrix couples
s and p populations. In both cases the solver mixes charge and spin together
until the largest change in either falls below the SCC tolerance.
The atomic moments are alpha minus beta Mulliken populations in electrons.
The energy includes half the contraction of these spin populations with
their magnetic shifts. The cubic term uses the total charge fluctuation.
Standalone calls provide the full molecular neighbor list. For a driver,
register a full list spanning the entire molecule because the charge
interaction extends beyond the orbital cutoff.

### D3(BJ) dispersion

For a 3ob cluster, add Becke-Johnson damped dispersion to the method above.
The default `DftbD3()` includes pairs. Set `three_body=True` for the
Axilrod-Teller-Muto (ATM) term as well.

```python
se = atv.semiempirical
method.set_dispersion(se.DftbD3(three_body=True, cutoff=12.0))
forces = method.calc_forces(frame)
print(method.dispersion.cutoff, method.last_energy())
method.set_dispersion(None)
```

The pair cutoff is in Å. Coordination numbers and all three edges of each
ATM triangle use the smaller of this cutoff and 40 Bohr. The 3ob defaults
are `s6=1`, `s8=0.5883`, `a1=0.5719` and `a2=3.6017` Bohr.
The correction adds the same energy to the internal and free energies.
It also changes nuclear forces and lattice stress at Γ and with k-point
sampling. The SCC charges, quadratic and cubic terms, and vertical
excitation energies stay unchanged.

For a 3ob lattice, pass `periodic=True` to `DftbD3`. The image sum includes
translated copies of the same atom, at Γ and with k-point sampling.
Match the dispersion boundary to the Hamiltonian. For either boundary
configure dispersion before a driver run and register a neighbor list as
shown below for k-point sampling, using `method.neighbor_cutoff` in Å
converted to the driver's length unit. For an open shell, the same list
must also span the entire molecule. Standalone calls prepare the list.

### Hydrogen damping

Both 3ob boundaries default to the published exponent `4.0`. The example
above uses `3.5` to illustrate a change of parameterization. Set any finite
positive dimensionless exponent with `set_hydrogen_damping`. Read the current
value through `hydrogen_damping`. Pass `None` to remove only the hydrogen
correction. Both charge orders still use the same short-range screening
and the Hubbard derivatives remain required.

For a pair containing hydrogen (including H–H), use Hartree and Bohr and
write \(m=(U_A+U_B)/2\), \(k=m^\zeta\), \(h=\exp(-kR^2)\). For all other
pairs or with damping disabled, \(h=1\). Only the Slater screening \(S\)
is multiplied by \(h\). The Coulomb tail is unchanged.

\[
\gamma_{AB}=1/R-Sh,\qquad
\Gamma_{AB}=-U'_A(S_{U_A}h+Sh_{U_A}).
\]

For damped pairs, \(h_{U_A}=-\zeta k R^2 h/(2m)\). At equal Hubbard values
differentiate the common Slater exponent in \(S\), keeping the single-site
factor \(1/2\) in the derivative of \(m\). Exchange the sites to obtain
\(\Gamma_{BA}\). On site, \(\gamma_{AA}=U_A\) and \(\Gamma_{AA}=U'_A/2\).

With electron population changes \(q_A\) (reported gross charges are
\(-q_A\)), the radial derivative of the two charge terms for a distinct pair is

\[
q_Aq_B\left[\partial_R\gamma_{AB}+
  (q_A\partial_R\Gamma_{AB}+q_B\partial_R\Gamma_{BA})/3\right].
\]

The force uses the negative gradient, including the derivatives of the
orbital, overlap and repulsive terms.

## Molecular ions

Pass the net charge as an integer in elementary charges. For example,
with an acetate Frame use
`atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, charge=-1).calc_forces(frame)`.
This adds one electron to the 23 valence electrons of neutral CH₃COO.
For ammonium, `charge=1` removes one electron from NH₄ and leaves eight.
The electron count must be positive and even for a closed shell.
For an open shell, pass both `charge` and `multiplicity`. The alpha and
beta electron counts must each fit within the available orbitals.
The gross charges sum to `method.charge` in elementary charges.

A nonzero charge selects the published `k3obHubbardDerivsHa` table.
You can replace it with `set_hubbard_derivatives`. The neutral closed-shell
default (`charge=0`, `multiplicity=1`) requires an explicit table
unless you set an electronic temperature.
Periodic calculations and `td_casida` require a neutral closed shell.

## Periodic 3ob-3-1

Choose `boundary=atv.semiempirical.DftbBoundary.lattice` explicitly. The default
`cluster` ignores the cell regardless of its size. For the water Frame above,
this example uses a 4.8 Å cubic cell and reports eV, elementary charges and
eV/Å.

```python
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(4.8)
periodic = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, boundary=atv.semiempirical.DftbBoundary.lattice)
periodic.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
periodic.set_convergence(1e-10)
periodic.set_max_iter(200)
periodic.set_hydrogen_damping(None)
forces = periodic.calc_forces(frame)
print(frame.meta["energy"], frame["atoms"]["charge"], forces)
```

Use a positive-volume cell periodic in all three directions. Skew cells are
allowed. Keep the cell fixed within a driver run. Start a new run after changing
the cell so the evaluator can rebuild the bond and reciprocal image lists.
Keep the cell neutral and closed shell with H, C, N and O only.
The Hamiltonian, overlap and repulsion include periodic images. Ewald
summation handles the Coulomb tail. The example disables damping for the
short-range image terms. Use `periodic.set_hydrogen_damping(4.0)` to restore
the 3ob default.
The mixed set `DftbSkSet.mio` uses an undamped finite image sum at Γ.
Enabling damping on this set raises `ValueError`.

### Stress at Γ

For a 3ob lattice at Γ, request the stress with the same parameters as the
energy. For example, restore the standard damping on the water cell above.

```python
periodic.set_hydrogen_damping(4.0)
xx, yy, zz, xy, xz, yz = periodic.calc_stress(frame)
print(frame.meta["stress"])
```

The return values are tensor entries in the Frame pressure unit (eV/Å³
for electronic units). Positive stress means compression. At fixed
fractional coordinates, the negative energy derivative with respect to
strain is the virial. The Frame stores this virial in energy units, equal
to stress times volume. A symmetric shear changes two matrix entries, so
its derivative includes twice the corresponding off-diagonal virial.

The calculation updates energy and gross charges and preserves forces.
With periodic D3 enabled, both the returned stress and the Frame virial
include the pair correction and any requested ATM triples.
It contracts the orbital, overlap, repulsive and short-range charge
derivatives with the full bond vectors, including periodic translations.
An atom's own images contribute even when their forces cancel. The
long-range charge term includes both parts of the Ewald sum.

### Sampling beyond Γ

For a periodic 3ob cell, use either a regular mesh or an explicit list.
The first two choices sample the same three points for the water cell
above. The first combines the weights of time-reversed partners. The second
retains every point in the supplied order.

```python
se = atv.semiempirical
periodic.set_hydrogen_damping(4.0)
periodic.set_k_points(se.MonkhorstPack((3, 1, 1)))
print(periodic.k_points.mesh, periodic.calc_forces(frame))
periodic.set_k_points(se.KPointList([(-1 / 3, 0, 0), (0, 0, 0), (1 / 3, 0, 0)], [1, 1, 1]))
periodic.calc_energy(frame)
print(frame.meta["energy"], frame["atoms"]["charge"])
periodic.set_k_points(se.MonkhorstPack((2, 2, 2)))
print(periodic.calc_stress(frame))
```

Coordinates are fractional in the reciprocal lattice. Weights must be
finite and nonnegative, with a positive sum. The method normalizes them.
Use `time_reversal=False` to keep a full regular mesh, or
`periodic.set_k_points(se.MonkhorstPack())` to return to Γ alone.
Clusters and the mixed mio set accept only Γ. This calculation excludes
spin polarization.

For stress, keep the fractional k points fixed as the cell deforms. The
shifted 2 by 2 by 2 mesh above has four time-reversal pairs. Each bond
uses the density and energy-weighted density summed with its image phase
and the k-point weights. The sign, units and component order are the same
as at Γ.

Standalone calls construct the image list from the Frame. For a driver run
beyond Γ, register a neighbor list that covers `periodic.neighbor_cutoff`
in Å, converted to the driver's length unit. All periodic image owners must
be local to one rank. For example, in the metal style lengths are in Å.

```python
frame.meta["units_style"] = "metal"
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(periodic.neighbor_cutoff, 0.3))
driver.set_evaluator(periodic).run(frame)
print(frame.meta["energy"])
```

Each image with integer translation \(n\) contributes to \(H^0(k)\)
and \(S(k)\) with phase \(\exp(2\pi i k\cdot n)\). At zero temperature,
fill the weighted spectrum up to a common chemical potential. States
degenerate at that level share one fractional occupation. A common gap
permits the same doubly occupied prefix at every point. One SCC update
uses the weighted sum of \(\mathrm{Re}\,\mathrm{diag}[P(k)S(k)]\).
The electronic one-body energy is the corresponding weighted trace
of \(P(k)H^0(k)\). Add the two charge terms and repulsion once per cell.

The overlap factor is reused through the SCC loop. With \(m\) orbitals
and \(N_k\) sampled points, dense diagonalization costs \(O(N_k m^3)\)
per iteration and storage is \(O(N_k m^2)\). For forces, inverse transform
the accepted density and energy-weighted density using the conjugate
phase. A self image contributes to the matrices but its displacement
does not change when its owner moves.

## Mixed set: mio-1-1 with 3ob Hubbard derivatives

Self-consistent-charge **DFTB3** (Gaus, Cui, Elstner, *J. Chem. Theory
Comput.* **7**, 931 (2011)) extends Elstner SCC-DFTB2 by a third-order
charge-fluctuation term \(E^{(3)}\) built from the charge derivative of the
Elstner \(\gamma\) kernel (\(\Gamma_{AB}=\partial\gamma_{AB}/\partial q_A\),
on-site \(U^{\mathrm{d}}\)). The concrete method is
`cpu::semiempirical::DFTB3{cpu::semiempirical::DftbSkSet::MioSketch}` with
the setters `set_hubbard_derivatives`, `set_convergence`, `set_max_iter` and
`set_mixing`. Diagnostics after an evaluation:
`last_scc_residual()`, `last_scc_iterations()`, `last_e2()`, `last_e3()`. SK, Hubbard
\(U\) and repulsives are static in-tree transcribed mio-1-1 H/C/N/O tables
(`basis_data/dftb_mio_tables.h`, `basis_data/dftb_mio_sk_tables.h`); there is no
runtime `.skf` parser. Third-order Hubbard derivatives are **not** in that
table: they are explicit `set_hubbard_derivatives` input in Ha, set to the published
3ob values `basis_data::k3obHubbardDerivsHa`.

The [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb3/REFERENCE.md)
holds the DFTB+ 26.1 comparisons of the 3ob methods above and three mixed-set
checks: the H₂O SCC energy below, H₂O forces against re-SCC central differences
(tol 3×10⁻⁵ eV/Å) and Γ-periodic carbon-chain forces against the same kind of
differences (tol 1×10⁻⁵ eV/Å).

### Mixed-set parameter set

```text
oracle: literature
oracle_version: Gaus, Cui, Elstner, J. Chem. Theory Comput. 7, 931 (2011),
  DOI 10.1021/ct100684s — DFTB3 E^(3)/Γ formulation
family_oracle: dftb+
```

The absolute energies below are Atomiverse results, not DFTB+ references, for two
reasons:

1. **Mixed parameter set.** mio-1-1 SK/repulsive paired with 3ob-class
   \(U^{\mathrm d}\) [Ha]: H −0.1857, C −0.1492, N −0.1535, O −0.1575
   (3ob-3-1 README; 3ob "supersedes the MIO parameter set"). The method logs a warning once. DFTB+ has no
   matching Hamiltonian.
2. **MioSketch omits \(\gamma^h\) X–H damping (\(\zeta = 4.00\), DFTB+
   `DampXHExponent`).** Select `threeob` for the damped cluster or lattice Hamiltonian.

The independent checks are the homonuclear reduction to the DFTB+ 24.1 / mio-1-1 H–H
number of [`dftb2-dftbplus-energy-pin`](semiempirical-dftb2.md#dftb2-dftbplus-energy-pin)
and \(E^{(3)}\) moving the energy by its own magnitude.

## dftb3-water-mio — SCC-DFTB3 energy — H₂O (mio SK + 3ob \(U^{\mathrm d}\)) {#dftb3-water-mio}

### Method

#### Energy (closed shell, molecular)

\[
E = \mathrm{Tr}(\rho H^{0}) + E^{(2)} + E^{(3)} + E_{\mathrm{rep}},
\]

with second- and third-order SCC terms (Gaus/Cui/Elstner 2011 form)

\[
E^{(2)}=\tfrac12\sum_{AB}\gamma_{AB}\,\Delta q_A\Delta q_B,\qquad
E^{(3)}=\tfrac13\sum_{AB}\Delta q_A^{2}\,\Delta q_B\,\Gamma_{AB}.
\]

Here \(\gamma_{AB}\) is the DFTB+ Elstner charge kernel (on-site
\(\gamma_{AA}=U_A\)), \(\Gamma_{AB}=\partial\gamma_{AB}/\partial q_A\)
(\(\Gamma_{AB}\neq\Gamma_{BA}\); on-site \(\Gamma_{AA}=U^{\mathrm{d}}_A\)),
and \(\Delta q_A\) are Mulliken charge fluctuations from the neutral valence
reference. The SCC atomic potential is the **exact** derivative

\[
V^{(3)}_{C}=\tfrac23\,\Delta q_C\sum_B\Gamma_{CB}\Delta q_B
         +\tfrac13\sum_B\Delta q_B^{2}\,\Gamma_{BC},
\]

so the Euler identity \(\sum_A\Delta q_A V_A=2E^{(2)}+3E^{(3)}\) holds and a
band-structure energy built from \(V\) double-counts by \(E^{(2)}+2E^{(3)}\).


**Assembly route.** Both DFTB2 and DFTB3 assemble
\(E = \mathrm{Tr}(\rho H^{0}) + E^{(2)} + E^{(3)} + E_{\mathrm{rep}}\), not
\(E_{\mathrm{band}}-E_{\mathrm{dc}}\) with \(\sum_A V_A\Delta q_A\) only.
Using gross Mulliken populations as \(\sum_A V_A q_A\) while subtracting only
\(E^{(2)}+2E^{(3)}\) would inject a spurious linear term
\(\sum_A V_A q^{0}_A\).

#### Pipeline

```text
ParameterSet → SK → H/S → eigen → P → SCC(Hubbard, γ, Γ, Uᵈ) → repulsive → E
```

1. **SK tables.** Ordered pair \((Z_A,Z_B)\) radial grids for \(H_{\mu\nu}(r)\),
   \(S_{\mu\nu}(r)\) plus short-range repulsive (static; length Bohr / energy Ha
   in-header; public surface eV/Å). Z ∈ {1, 6, 7, 8} only; other Z throws.
2. **Electronic structure.** Assemble \(H^{0}\), \(S\); generalized eigenproblem;
   density \(P\); Mulliken \(\Delta q_A\).
3. **SCC.** Build \(V^{(2)}+V^{(3)}\); Anderson charge mixing (`mix_beta`, default
   0.3) until \(\max|\Delta q_{\mathrm{out}}-\Delta q_{\mathrm{in}}|<\texttt{tol}\).
   Exhausting `max_iter` **throws** (no silent budget-exhausted energy);
   undamped Picard is a period-2 limit cycle for polar systems.
4. **Total energy.** Trace + \(E^{(2)}\) + \(E^{(3)}\) + repulsive →
   `frame.meta.get(kEnergy)` [eV].

#### Settings

| Setting | Value |
| ------- | ----- |
| System | H₂O, \(Z=(8,1,1)\), closed shell, charge 0 |
| Geometry (Å) | O \((0,0,0)\); H \((0.96,0,0)\); H \((-0.24,0.93,0)\) — slightly off-eq |
| Box | cubic **20 Å**, so that no image is inside a pair cutoff |
| Public energy unit | **eV** on `frame.meta.get(kEnergy)` |
| SCC | `tol = 1e-10`, `max_iter = 50`, `mix_beta = 0.3` (default) |
| \(U^{\mathrm d}\) | `set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa)` |
| Forces | not requested (`calc_energy`) |
| DFTB2 twin | same geometry, `DFTB2{MioSketch}`, `boundary = DftbBoundary::cluster`, `tol = 1e-10` |

### Implementation

```cpp
cpu::Frame frame(3);   // geometry above; kAtom_atomic_number = Z
frame.box = cpu::Box::cubic(20.0);

cpu::semiempirical::DFTB3 dftb3{cpu::semiempirical::DftbSkSet::MioSketch};
dftb3.set_hubbard_derivatives(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
dftb3.set_convergence(1e-10);
dftb3.calc_energy(frame);

const double E_eV = frame.meta.get(kEnergy);
// dftb3.last_scc_residual() < 1e-10; dftb3.last_e3() is E^(3)
```

| Role | Path |
| ---- | ---- |
| Method | `include/atomiverse/cpu/semiempirical/dftb3.h` |
| Impl | `src/cpu/semiempirical/dftb3.cpp` |
| SCC kernel (private) | `internal/dftb3_scc.h` |
| mio-1-1 SK | `…/basis_data/dftb_mio_tables.h`, `…/basis_data/dftb_mio_sk_tables.h` |

### Validation

#### Recorded checks

| Quantity | Value | Check | Tol |
| -------- | ----: | ----- | --- |
| \(E_{\mathrm{tot}}\) | **−111.195830730395 eV** | Atomiverse result | \(10^{-6}\) eV |
| SCC residual | \(< 10^{-10}\,e\) | converged, not budget-exhausted | — |
| \(\lvert E_{\mathrm{DFTB3}}-E_{\mathrm{DFTB2}}\rvert\) | \(> 10^{-6}\) eV | third order active | — |
| \(\lvert E_{\mathrm{DFTB3}}-E_{\mathrm{DFTB2}}\rvert / \lvert E^{(3)}\rvert\) | 0.777 | within \([0.5, 2]\) | — |

Measured (Release, `OMP_NUM_THREADS=1`): DFTB2 on the same geometry
**−110.958967574695 eV**; \(E^{(3)}=-3.048297\times10^{-1}\) eV.

#### Homonuclear reduction (absolute oracle)

For homonuclear H₂ at \(r=0.74\) Å, \(\Delta q\equiv 0\) so
\(E^{(2)}=E^{(3)}=0\) and DFTB3 **must** equal DFTB2:

| Twin | \(E\) [eV] | Notes |
| ---- | ---------: | ----- |
| DFTB3 H₂ | **−18.366350522958** | shared `MioSkTable` |
| DFTB2 H₂ / DFTB+ 24.1 | **−18.36635052** | residual ~3×10⁻⁹ eV |

### Limitations

| Item | Status |
| ---- | ------ |
| Absolute \(E\) vs DFTB+ for H₂O | use the 3ob method; see the linked record |
| Spin / cell stress / D3 / TD-DFTB on MioSketch | not implemented |

## References

- M. Gaus, Q. Cui, M. Elstner, *J. Chem. Theory Comput.* **7**, 931 (2011),
  DOI [10.1021/ct100684s](https://doi.org/10.1021/ct100684s)
- M. Elstner et al., *Phys. Rev. B* **58**, 7260 (1998),
  DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)
- B. Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020) (force-module boundary)
- DFTB.org / dftbparams mio-1-1 and 3ob-3-1 README
- Roadmap: [`docs/roadmap/semiempirical.md`](../../roadmap/semiempirical.md)
