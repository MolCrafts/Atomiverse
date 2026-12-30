# Molecules and Environment

Status tables: [Multiscale roadmap](../roadmap/multiscale.md).

A molecule near an ion or in a solvent is not the same system as the
isolated molecule. Fields, point charges, QM/MM regions, and dielectric
continua describe different aspects of those surroundings. More detail is
useful only when its parameters and sampling are controlled.

**Learning goals.** Distinguish environmental models, include all relevant
coupling energies, and interpret a continuum electrostatic contribution.

**Before you begin.** [Charges and Multipoles](ch20-hf-properties-environment.md)
and the electronic Hamiltonian in [Hartree–Fock Theory](ch02-rhf.md).

## Fields and explicit charges

For a weak uniform field $\boldsymbol{\mathcal E}$,
$E\simeq E_0-\boldsymbol\mu\cdot\boldsymbol{\mathcal E}
-\tfrac12\boldsymbol{\mathcal E}^T\boldsymbol\alpha\boldsymbol{\mathcal E}$.
Dipole and polarizability are response coefficients. Field differences
need consistent units, origins, and state tracking; periodic fields require
additional boundary treatment.

A fixed external charge contributes to both electronic and nuclear
interactions. Keeping only its electronic attraction gives an incomplete
total energy and force. Nearby unscreened charges can overpolarize a
quantum density, exposing a model limitation rather than an SCF defect.

QM/MM divides the system into quantum and molecular-mechanics regions.
Electrostatic embedding lets the MM field polarize the quantum subsystem;
mutually polarizable embedding adds another response problem. Region
boundaries, link atoms, exclusions, and double counting must be defined.
Partitioning changes the model, which is why this material belongs here
rather than under numerical acceleration.

## A dielectric reaction field

Continuum solvent replaces surrounding molecules by a dielectric outside
a cavity. In linear response, induced charges respond to the solute
potential; gradual charging gives an electrostatic energy with the
characteristic one-half factor. The solute density and reaction field
must be mutually consistent, and nuclear derivatives include cavity and
response changes.

An electrostatic solvent contribution is not automatically a full hydration
free energy. Cavitation, dispersion, thermal sampling, and standard-state
conventions may be absent. A specified dielectric constant alone does not
define a solvent model at every temperature.

## Practice plan

First place a water molecule near a fixed ion, then move the ion away and
test the isolated limit. Check forces on every mobile degree of freedom.
For continuum water, compare gas and solvent models at a common geometry
before comparing relaxed structures. Record radii, cavity discretization,
dielectric, convergence controls, and the precise reported energy.

## External field and point-charge embedding

### Theory

These prescribed electrostatic fields add terms to the one-electron
Hamiltonian, together with the appropriate classical interactions. This
statement concerns the models below, not every possible environmental coupling:

- Point charges: \(h\leftarrow h-\sum_C q_C\langle 1/|\mathbf r-\mathbf R_C|\rangle\),
  plus classical nucleus–charge and charge–charge terms.
- Uniform field: \(h\leftarrow h+\mathbf F\cdot\langle\mathbf r-\mathbf R_0\rangle\),
  \(\mathbf R_0\) = nuclear-charge centre (same as multipoles).

For a fixed charge distribution, the field coupling is
\(-\boldsymbol\mu\cdot\mathbf F\). A self-consistently relaxed density also
polarizes, so its total energy generally contains quadratic and higher
field terms; the linear expression is not an exact finite-field identity.
Test a range of small fields and electronic tolerances. Strong fields and
diffuse bases can destabilize the intended state. The forces are analytic for
fixed point charges, a uniform field, and the C-PCM free energy.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_point_charges({{0.0, 0.0, 3.0, 0.5}, {0.0, 0.0, -3.0, -0.5}});  // x, y, z [Å], q [e]
rhf.set_external_field({0.0, 0.0, 1e-4});                                // a.u.
rhf.calc_energy(frame);
```

### Results

| Check | Observation |
|---|---|
| H₂O STO-3G finite-field \(\mu_z\) vs analytic | agree to \(10^{-5}\) a.u. |
| H₂O STO-3G + ±0.5 \(e\) charges vs PySCF `qmmm.mm_charge` | \(10^{-8}\) Ha after MM–MM bookkeeping |

See the [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/embedding/REFERENCE.md). PySCF omits MM–MM self-energy by default;
this engine includes it in nuclear repulsion.

---

## Continuum Solvation

### Theory

The dielectric surrounds a cavity of scaled modified Bondi spheres.
Each surface point carries a normalized Gaussian
\(\rho_k=(\xi_k^2/\pi)^{3/2}\exp(-\xi_k^2|\mathbf r-\mathbf s_k|^2)\).
Its exposure decreases smoothly inside neighbouring spheres
([Lange and Herbert, 2010](https://doi.org/10.1063/1.3511297)).
Both nuclei and electrons interact with the same Gaussian.
With \(B_{k,\mu\nu}=(\mu\nu|\rho_k)\), the potential is
\(V=v_{\rm nuc}-B:P\). RHF or RKS already includes both spins in \(P\).
UHF or UKS uses \(P=P_\alpha+P_\beta\) and adds the same reaction field
\(-B^Tq\) to both Fock matrices before mixing.

C-PCM solves \(S q=-f V\) with \(f=(\varepsilon-1)/(\varepsilon+x)\)
and \(x=0\). COSMO uses \(x=1/2\). The symmetric Coulomb matrix
\(S\) needs one Cholesky factorization per geometry. For \(m\) surface
points and \(n\) orbitals, each density update then costs
\(O(m^2)\) for the solve and \(O(m n^2)\) for the two contractions.
IEF-PCM uses a double-layer operator and symmetrizes the direct and
adjoint solutions. The electrostatic contribution \(\Delta G_{\rm el}=q^T V/2\)
enters the total once. RHF forces combine the vacuum gradient at the polarized
density with a fixed-density difference of this contribution.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs};
cpu::scf::WithSolvent<cpu::scf::RHF> sol{std::move(rhf), cpu::scf::SolventModel::CPCM,
                                          /*eps=*/78.4};
sol.set_radii_scale(1.2);  // Bondi-radius multiplier
sol.calc_energy(frame);
double dg_kcal = sol.e_solvent() * 627.509474;
// forces of G = E_HF + ΔG_el:
auto g = sol.calc_forces(frame); // eV/Å on frame fx/fy/fz
```

In Python, compare gas and solvated closed-shell molecular RHF at the
same geometry in Å. Use positive finite values for the dielectric and
modified Bondi radius scale. C-PCM fixes x at zero. Each sphere has 302
Lebedev points, which switch off smoothly inside another sphere, so the energy
is smooth in the coordinates. `sol.calc_forces(frame)` returns the forces of the
free energy in eV/Å. A unit dielectric gives zero reaction field.

Check both the cavity radii and the basis set for every element in your
molecule. The cavity has radii only for H, He, C, N, O, F, Ne, P, S, Cl and Br.
For example, STO-3G covers lithium, but `CPCM.calc_energy(frame)` raises `ValueError`
for LiH because the cavity has no radius for lithium.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

gas = atv.scf.RHF("6-31G*", tol=1e-10, max_iter=100)
sol = atv.scf.CPCM("6-31G*", eps=78.4, tol=1e-10, max_iter=100)
sol.set_radii_scale(1.2)  # the default
gas.calc_energy(frame)
sol.calc_energy(frame)
if not (gas.converged() and sol.converged()):
    raise RuntimeError("RHF did not converge")
print("Electrostatic contribution (kcal/mol)", sol.e_solvent() * 627.5094740631)
print("Total energy change (Ha)", sol.energy() - gas.energy())
print("Solvated total (eV)", frame.meta["energy"])
```

`e_solvent()` gives the electrostatic charging energy in Hartree.
The difference between the two totals also includes the cost of polarizing
the electronic density. Neither quantity includes cavitation or dispersion.

Use the same water geometry for the doublet cation. Removing one electron
leaves five alpha and four beta electrons. Both counts must be nonnegative
and sum to the number of electrons after accounting for the charge.
`UHFCPCM` provides energies only and uses the same element limits as `CPCM`.

```python
ion = atv.scf.UHFCPCM("6-31G*", n_alpha=5, n_beta=4, charge=1)
ion.set_convergence(ion.tol, residual=1e-9)
ion.set_damping(0.0)
ion.set_diis(8, start=1)
result = ion.calc_energy(frame)
if not result.converged:
    raise RuntimeError("Water cation did not converge")
print("Cation total (Ha)", result.energy_ha)
print("Electrostatic contribution (Ha)", ion.e_solvent())
```

For Kohn–Sham energies, use the same `frame` and choose a molecular
functional. Here PBE treats neutral water with doubly occupied orbitals
and the doublet cation with separate spin densities. The XC grid defaults
to `Fine`. Select `SG0` or `SG1` by name, or use `set_grid(50, 302)`
for 50 radial shells with 302 angular points each. This changes the XC
quadrature only. Both methods use the same cavity limits as `CPCM` and
provide energies only. With a partially occupied degenerate shell, UKS
orients the initial core orbitals consistently in vacuum and in solution.
Later iterations can relax freely. Compare the same orbital occupation
when several open-shell solutions exist.

```python
neutral = atv.scf.RKSCPCM("6-31G*", "PBE")
cation = atv.scf.UKSCPCM("6-31G*", 5, 4, "PBE", charge=1)
for method in (neutral, cation):
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-9)
    if not method.calc_energy(frame).converged:
        raise RuntimeError("Solvated PBE did not converge")
    print(method.charge, method.xc, method.grid)
    print("Total (Ha)", method.energy(), "Charging energy (Ha)", method.e_solvent())
```

Changing a setting or installing a frozen state clears the previous result. Then `converged()`
returns `False` and `iterations()` returns zero. Solve again before reading
`energy()` or `e_solvent()` or using an equilibrium calculation as a reference.

When reusing a C-PCM solver, check `converged()` after each run. Before the
first successful solve and after a failed or unconverged run, it returns
`False` and both energy accessors raise `RuntimeError`.

### Vertical C-PCM energies

Use the same water frame for vertical double ionization.

```python
# Vertical double ionization of the same water molecule.
reference = atv.scf.CPCM("STO-3G", eps=78.4, max_iter=150)
target = atv.scf.CPCM("STO-3G", eps=78.4, charge=2, max_iter=150)
for method in (reference, target):
    method.set_convergence(1e-11, residual=1e-11)
if not reference.calc_energy(frame).converged:
    raise RuntimeError("Equilibrium reference did not converge")
target.set_nonequilibrium(reference, eps_optical=1.78)
vertical = target.calc_energy(frame)
if not vertical.converged:
    raise RuntimeError("Vertical state did not converge")
print("Vertical gap (Ha)", vertical.energy_ha - reference.energy())
print("Vertical solvent contribution (Ha)", target.e_solvent())
```

The example freezes the slow solvent polarization of neutral water while
the fast part relaxes with the dication density. The vertical gap is about
1.09628 Hartree. The target owns the frozen charges and the work needed to
prepare them. Reusing or deleting the reference leaves the target unchanged.

Use distinct molecular RHF C-PCM objects with the same static dielectric
and radii scale. The optical dielectric must lie between one and the static
value, inclusive. The read-only `eps_optical` property gives that value
on the target and `None` at equilibrium. The charge or basis may change. Keep the ordered nuclei
and coordinates fixed, even if you pass a fresh Frame. To change the geometry,
solve the reference there and call `set_nonequilibrium` again. A change of
radii scale requires a fresh target. Vertical calculations return energies
only and reject force requests.

See the [free-energy derivation](methods/scf-solvation.md#vertical-cpcm)
for the preparation work and the limiting cases.

### Results

| System | Quantity | Engine | PySCF | Tol. |
|---|---|---:|---:|---|
| H₂O RHF/6-31G* C-PCM \(\varepsilon=78.4\) | \(\Delta G_{\mathrm{el}}\) / Ha | −0.01274510 | −0.01274510 | \(10^{-8}\) Ha |
| H₂O⁺ UHF/6-31G* C-PCM \(\varepsilon=78.4\) | \(\Delta G_{\mathrm{el}}\) / Ha | −0.14890590 | −0.14890590 | \(10^{-8}\) Ha |
| H₂O RHF/6-31G* IEF-PCM \(\varepsilon=78.4\) | \(\Delta G_{\mathrm{el}}\) / Ha | −0.01265803 | −0.01265803 | \(10^{-8}\) Ha |
| H₂O RHF/6-31G* C-PCM | forces vs FD of \(G\) | — | — | \(2\times10^{-5}\) eV/Å |

See the [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/solvation/REFERENCE.md).

---

## QM/MM mechanical embedding

Use `QmmmMechanical` when the QM region should see vacuum during SCF.
Classical charges on both sides contribute to the cross Coulomb energy.
The evaluator uses compensated summation for the cross forces on each QM
site to reduce roundoff when opposing MM forces nearly cancel.

This example evaluates a helium atom near a charged classical site in
metal units (Å, eV and elementary charges).

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
for key, values in {"x": [0.0, 3.0], "y": [0.0, 0.0], "z": [0.0, 0.0], "charge": [0.2, -0.2]}.items():
    atoms.insert(key, np.array(values))
atoms.insert("atomic_number", np.array([2, 2], dtype=np.uint64))
atoms.insert("type_id", np.array([1, 1], dtype=np.uint64))
atoms.insert("qm", np.array([1, 0], dtype=np.uint64))
frame["atoms"] = atoms

term = atv.scf.QmmmMechanical([atv.potentials.pair.LJTypeCoeff(1, 1, 0.001, 2.0)], lj_cutoff=5.0)
term.set_evaluator(atv.scf.RHF("STO-3G"))
driver = atv.Evaluate(units="metal").set_evaluator(term)
driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
print(term.last_qm_energy(), term.last_mm_energy(), term.last_coul_energy())
```

Supply a `uint64` mask with 1 for QM and 0 for MM, including at least one
QM atom. Use a single rank and build with HF, SEMIEMPIRICAL, EVALUATE,
POTENTIALS and PYTHON. The Python coupling borrows and retains an RHF or RKS method.
Use the frame's `atomic_number` for species and `type_id` for LJ coefficients.

For a closed-shell PBE calculation, replace the RHF line above with this
block before constructing the driver. Choose the charge and spin state for
the capped molecule. For this example it is a neutral singlet.

```python
ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=100)
ks.set_init_guess("minao")
ks.set_convergence(1e-11, residual=1e-8)
ks.set_grid("Fine")
term.set_evaluator(ks)
```

Mechanical embedding clears any point charges left on the method by an
earlier electrostatic calculation before each vacuum solve. The classical
cross terms use the original frame charges even when the density changes.
Use separate methods for concurrent evaluations. The coupling supplies
energy and forces only. Keep the cell fixed and omit pressure and stress
criteria.

The cross terms walk the neighbor list of the driver. `build()` fails without
one, or when it is shorter than `lj_cutoff`. A pair counts through its nearest image.

Coordinates and classical charges must be finite on both sides, even outside
the cutoff. A NaN or infinity raises `ValueError` with the field name and
zero-based row before the method prepares the molecule.

If a QM site and an MM site coincide, including after periodic wrapping,
the evaluator reports their zero-based frame rows and rejects the pair
when its LJ well depth is positive or both charges are nonzero. Sites
with neither interaction may coincide only if they are unbonded. A bond
crossing the QM/MM boundary must have nonzero length after minimum imaging.
The evaluator checks the displacement between the original frame rows,
even when the QM host moves to another periodic image. A zero-length bond
raises `ValueError` with both row numbers before the method prepares the capped molecule.

For a periodic frame, choose a compact QM region. Each real QM atom must
lie in its unique nearest image relative to the first QM row when the
molecule is whole. The evaluator reconstructs that geometry for vacuum SCF
and uses the nearest image of each MM bond partner relative to its QM host.
Extended regions that span multiple images are unsupported.

Each bond crossing the mask adds a hydrogen at fraction `term.link_scale`
(`term.set_link_scale(g)`, default 0.709, strictly between 0 and 1) from QM to MM. Supply zero-based
atom rows in `bonds.atomi` and `bonds.atomj` plus `bonds.type_id`.
Read the count with `term.last_n_links()`. The hydrogen force is divided
between the endpoints with weights 1 − g and g. The real cut pair still
interacts classically. The hydrogen has no classical site.

`last_mm_energy()` includes only cross LJ and Coulomb. Mount a separate
MM evaluator restricted to MM atoms for interactions within MM. A single
cutoff applies to both cross terms. LJ is shifted to zero there and
Coulomb is truncated without a shift. Diagonal LJ coefficients mix by
Lorentz–Berthelot unless a pair row overrides them. A pair without an
explicit or mixable coefficient contributes no LJ.

## QM/MM electrostatic embedding

### Python single-point evaluation

In a 10 Å cube the two hydrogen atoms below are 0.75 Å apart across the
cell face. Both are close to the positive point charge at 8 Å. The unsigned
`qm` column selects the molecule. Supply finite coordinates and explicit
charges in e on every row, with zero classical charge on each QM atom.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.25, 9.5, 8.0]))
atoms.insert("y", np.full(3, 5.0))
atoms.insert("z", np.full(3, 5.0))
atoms.insert("atomic_number", np.array([1, 1, 8], np.uint64))
atoms.insert("type_id", np.ones(3, np.uint64))
atoms.insert("qm", np.array([1, 1, 0], np.uint64))
atoms.insert("charge", np.array([0.0, 0.0, 0.25]))
frame["atoms"] = atoms

term = atv.scf.QmmmElectrostatic([], lj_cutoff=4.0, embed_cutoff=4.0)
term.set_evaluator(atv.scf.RHF("STO-3G"))
driver = atv.Evaluate(units="metal").set_evaluator(term)
driver.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
print(term.last_qm_energy(), term.last_vdw_energy())
print(term.last_n_links(), term.last_force_residual())
```

The engine places the second H at −0.5 Å and the charge at −2 Å in its
private frame. The charge enters once and its force returns to the original
MM row. This is a finite embedded molecule with no periodic electrostatic sum.

Use a dedicated `RHF`, `RKS`, `UHF` or `UKS` method for the relaxed calculation.
The coupling retains it and replaces its point charges each evaluation.
For just the bare interaction of nuclear charges with the selected sites,
use `term.set_evaluator(atv.scf.NuclearSiteEvaluator())` instead. This diagnostic
omits electrons and internal QM energy. All choices return reciprocal
forces on the selected sites and omit MM self-energy.

Run on one rank. Choose a compact region where the intended image of
each real QM atom is the nearest image to the first QM atom. Each link H
follows the minimum-image bond from its reconstructed host. Both cutoffs
must be positive and the neighbor list must cover the larger one. Each
non-link MM site at or within `embed_cutoff` of any real QM atom is placed
beside its closest real QM atom and interacts with the entire capped region.
The selected image can change discontinuously at a tie or cutoff crossing.
Supply a list of
`atv.potentials.pair.LJTypeCoeff` entries for shifted cross LJ or leave it empty as above.
With metal units distances are in Å, energies in eV and forces in eV/Å.
The residual sums all Frame forces immediately after embedding scatter,
before the cross LJ term. Use the coupling alone to check force balance.

### Polarize the MM sites

Use `QmmmPolarizable` for a finite cluster with one isotropic polarizability
per MM atom. Here the two MM sites respond to a helium nucleus and to each
other. The explicit nuclear evaluator places $Z$ in elementary charges on
the private QM frame. The classical charge of the helium stays zero.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 2.0, -1.0]))
atoms.insert("y", np.array([0.0, 0.0, 2.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("atomic_number", np.array([2, 8, 8], np.uint64))
atoms.insert("type_id", np.ones(3, np.uint64))
atoms.insert("qm", np.array([1, 0, 0], np.uint64))
atoms.insert("charge", np.array([0.0, 0.23, -0.31]))
frame["atoms"] = atoms

term = atv.scf.QmmmPolarizable([], lj_cutoff=4.0, embed_cutoff=4.0)
term.set_evaluator(atv.scf.NuclearSiteEvaluator())
term.set_polarization(alpha=0.85, thole_a=0.39)
term.set_convergence(1e-12)
term.set_max_iter(100)
driver = atv.Evaluate(units="metal").set_evaluator(term)
driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
driver.run(frame)
print(frame.meta["energy"], term.last_pol_energy(), term.last_pol_iters())
print(np.column_stack([frame["atoms"]["induced_dipole_" + k] for k in "xyz"]))
print(frame["atoms"]["fx"])
```

The permanent field $E$ uses the nearest images of the real QM charges
and all other MM charges, without damping or a cutoff. The neighbor list
must cover every such pair on one rank, excluding the skin. The two
constructor cutoffs apply only to shifted cross LJ and embedding sites.
The MM dipole tensor and any link bonds use the supplied images.
Link hydrogens contribute to the engine energy only as part of the capped
region and supply no separate polarization sources.

The Applequist equations are $\mu=\alpha(E+T\mu)$ with zero diagonal blocks
of $T$. For displacement $d$ of length $r$, the Thole tensor is
$T_{ij}=3[1-(1+t)e^{-t}]dd^T/r^5-(1-e^{-t})I/r^3$ with
$t=(a r)^3/\alpha$. Set `thole_a=0` for the bare tensor or `alpha=0` to
turn induction off. The iteration starts at zero and stops when every
component changes by less than the tolerance. Exhausting the budget raises
an error. In metal units $\alpha$ is in Å³ and both the tolerance and the
returned moments are in e·Å. QM rows have zero moments.

The total adds the embedded engine energy, cross LJ and
$-K\mu^T E/2$ once each. Read them with `last_qm_energy()`,
`last_mm_energy()` and `last_pol_energy()`. Polarization forces differentiate
the stationary energy at fixed source charges. With `RHF` or `RKS` the
sources are Mulliken charges from the embedded density. The dipoles do
not feed back into the density and their force contribution omits the
response of the Mulliken charges. Use the nuclear evaluator for a fixed
prescription without electrons.

### Relax a link partner in an electrostatic field

Use a local, fixed-cell `Minimize` run. The unsigned `atoms.qm` mask selects
the embedded region independently of the optional int32 `atoms.fixed` mask.
A fixed atom keeps its coordinates and reports its physical reaction force.
Cell optimizers and pressure or stress criteria require a cell virial that
this coupling cannot supply.

Here the first bond crosses the boundary. At every trial the coupling places
a hydrogen halfway from the first atom to the mobile partner, excludes that
partner's charge from the field and includes the last atom's charge once.
A cap at fraction \(g\) distributes its force to the QM and MM ends with
weights \(1-g\) and \(g\). The cap lives only in the electronic calculation.
Keep the molecule whole and choose the cutoff so that the set of embedding
sites stays constant during relaxation.

Register MM terms separately. Here the cut bond has zero spring constant
and the MM bond contributes \(10(r-2.99)^2\) eV for \(r\) in Å. Bond indices
and coefficient rows start at zero. There is no cross LJ term or MM charge
self-energy.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 1.45, 4.45]))
atoms.insert("y", np.zeros(3))
atoms.insert("z", np.zeros(3))
atoms.insert("atomic_number", np.ones(3, np.uint64))
atoms.insert("type_id", np.ones(3, np.uint64))
atoms.insert("charge", np.array([0.0, -0.2, 0.25]))
atoms.insert("qm", np.array([1, 0, 0], np.uint64))
atoms.insert("fixed", np.array([1, 0, 1], np.int32))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1], np.uint64))
bonds.insert("atomj", np.array([1, 2], np.uint64))
bonds.insert("type_id", np.array([0, 1], np.uint64))
frame["bonds"] = bonds

rhf = atv.scf.RHF("STO-3G", tol=1e-11)
rhf.set_convergence(1e-11, residual=1e-9)
term = atv.scf.QmmmElectrostatic([], lj_cutoff=6, embed_cutoff=6)
term.set_evaluator(rhf)
term.set_link_scale(0.5)
opt = atv.minimizer.Minimize(units="metal")
opt.set_neighbor(atv.neighbor.NeighborList(6, 0.3))
opt.set_evaluator(term)
opt.set_evaluator(atv.potentials.bond.Harmonic([0, 10], [1.45, 2.99]))
opt.set_optimizer(atv.minimizer.LBFGS(memory=5, max_ls=20))
opt.add_criterion(atv.minimizer.ForceConverged(2e-5, 1.2e-5, 1e-4, 1e-4, 1e-7))
result = opt.run(frame, 100)
if not result.converged:
    raise RuntimeError(result.stop_reason)
print(frame.meta["energy"], frame["atoms"]["x"], frame["atoms"]["fx"])
```

The first two thresholds bound maximum and RMS mobile force in eV/Å,
the next two bound maximum and RMS mobile displacement in Å, and the last
bounds the energy change in eV. Use `opt.run(frame, 0)` for the energy and
forces at the supplied geometry.

### Open-shell water ion

The water radical cation has nine electrons. For its doublet, assign five
alpha and four beta electrons. Count only the QM region, including any link
hydrogens, and set its charge on the engine. The two MM sites below enter
both spin Hamiltonians through the same electrostatic potential. Their
forces include the attraction to the total electron density and the
interaction with the QM nuclei. Analytic embedding forces require an
all-electron basis.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
xyz_bohr = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.43, 1.10, 0.08],
        [-1.36, 1.16, -0.12],
        [3.7, -1.4, 2.6],
        [-3.2, -2.1, -2.4],
    ]
)
for axis, values in zip("xyz", xyz_bohr.T / 1.8897261245650618):
    atoms.insert(axis, values.copy())
atoms.insert("atomic_number", np.array([8, 1, 1, 1, 1], np.uint64))
atoms.insert("type_id", np.ones(5, np.uint64))
atoms.insert("qm", np.array([1, 1, 1, 0, 0], np.uint64))
atoms.insert("charge", np.array([0.0, 0.0, 0.0, 0.37, -0.29]))
frame["atoms"] = atoms

engine = atv.scf.UKS("6-31G", 5, 4, xc="PBE", charge=1, tol=1e-11)
engine.set_grid("Fine")
engine.set_init_guess("minao")
engine.set_convergence(1e-11, 1e-8)
term = atv.scf.QmmmElectrostatic([], lj_cutoff=5.0, embed_cutoff=5.0)
term.set_evaluator(engine)
driver = atv.Evaluate(units="metal").set_evaluator(term)
driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
driver.run(frame)
forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
print(frame.meta["energy"], forces[:3], forces[3:])
```

The first three force rows belong to the QM atoms and the last two to the
point charges. For unrestricted Hartree–Fock, replace the UKS constructor
and grid selection with
`engine = atv.scf.UHF("6-31G", 5, 4, charge=1, tol=1e-11)`.
The coupling can be reused as sites move. Keep each site away from the
cutoff when checking energy derivatives because the site selection changes
discontinuously there.

### C++ composition

Same shape as AIMD: one outer `MD` (or `Evaluate` / `Minimize`) and plural
`set_evaluator`. Declare the QM region with the **`kAtomQm`** mask (0 = MM,
1 = QM); a QM atom's element is its species `kAtom_atomic_number`, and the MM
pair tables key on the force-field `kAtom_type` — a QM/MM frame carries both
columns. Hand any embedding-capable engine to
`QmmmElectrostatic` via **`set_evaluator`**. Covalent **link cuts** come from
mask × Frame bond topology (no `set_links`; no bonds ⇒ zero links). MM–MM
uses ordinary pair styles; the coupling owns QM–MM cross terms and third-law
site forces.

For `MD`, use fixed-cell NVE or NVT dynamics. `QmmmElectrostatic` supplies
no cell virial, so the driver rejects integrators and barostats that require
system stress, such as `ParrinelloRahmanNPT`, at setup.

```cpp
frame.block("atoms").insert("qm",
    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
auto qm = frame.span(cpu::kAtomQm);
qm[0] = qm[1] = qm[2] = 1;                  // water QM
auto z = frame.span(kAtom_atomic_number);
z[0] = 8; z[1] = 1; z[2] = 1;               // its species
// optional: frame.add_bond(...) across QM–MM for link H

cpu::QmmmElectrostatic qmmm{{{2, 2, 0.0065, 3.15}}, 10.0, 12.0};
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_predictor(3);
qmmm.set_evaluator(std::move(rhf));
// Optional MC posture: qmmm.set_reset_history_each_launch(true);

sim.set_evaluator(cpu::PairLJCut{0.0065, 3.15, 10.0});  // MM–MM
sim.set_neighbor(cpu::NeighborList<>{12.0, 2.0}); // covers both cutoffs
sim.set_evaluator(std::move(qmmm));                     // QM + cross (+ auto links)
```

With these numbers the driver needs `sim.set_units("metal")`. The
[linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/qmmm/REFERENCE.md) compares water in point
charges with PySCF and checks a link atom and an MD run.

### Geometry checks for other QM/MM couplings

`QmmmMechanical`, `QmmmElectrostatic` and `QmmmOniom` reconstruct each compact
molecule and reject cut bonds of zero minimum-image length. In a fixed cell,
[mechanical ONIOM](methods/catalog.md#two-layer-mechanical-oniom) treats
the capped molecule in vacuum and uses periodic images for both classical
terms. For `QmmmPolarizable`, supply the cut endpoints in the intended
images. This coupling rejects coincident endpoints.

`QmmmElectrostatic` and `QmmmPolarizable` also reject a QM–MM pair with
positive Lennard–Jones well depth if the sites coincide after minimum
imaging. Both geometry checks report the zero-based QM and MM row numbers
in a `std::invalid_argument` exception.

With induction enabled (`alpha > 0`), each MM site in `QmmmPolarizable`
must have a positive, finite nearest-image distance to every other atom.
This includes uncharged sites, even with an empty LJ table. Each MM–MM
pair must also have a positive, finite distance in the supplied images
used for the dipole tensor.

## Relax a mechanically embedded molecule

For a local, fixed-cell relaxation, pass the same coupling to `Minimize`.
The unsigned `qm` mask selects the quantum atoms. The independent int32
`fixed` mask holds atoms still. Here a helium site stays fixed while water
relaxes in metal units (Å, eV, eV/Å and elementary charges).

```python
import atomiverse as atv
from atomiverse.minimizer import ForceConverged, LBFGS, Minimize
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
for name, values in dict(
    x=[0.0, 0.0, 0.0, 4.0], y=[0.0, 0.76, -0.76, 0.2], z=[0.12, -0.47, -0.47, 0.1], charge=[-0.6, 0.3, 0.3, 0.0]
).items():
    atoms.insert(name, np.array(values))
atoms.insert("atomic_number", np.array([8, 1, 1, 2], np.uint64))
atoms.insert("type_id", np.array([1, 2, 2, 3], np.uint64))
atoms.insert("qm", np.array([1, 1, 1, 0], np.uint64))
atoms.insert("fixed", np.array([0, 0, 0, 1], np.int32))
frame["atoms"] = atoms
term = atv.scf.QmmmMechanical([atv.potentials.pair.LJTypeCoeff(1, 3, 0.001, 2.5)], 6.0)
term.set_evaluator(atv.scf.RHF("STO-3G", tol=1e-12))
opt = Minimize(units="metal", convergence=ForceConverged())
opt.set_optimizer(LBFGS())
opt.set_evaluator(term)
opt.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
result = opt.run(frame, 100)
print(result.stop_reason, frame.meta["energy"], frame["atoms"]["fx"])
```

Use `run(frame, 0)` to evaluate the starting geometry. A bond across the
mask adds a hydrogen a fraction `term.link_scale` along the bond. Its force
returns to the host and partner with weights one minus that fraction and
the fraction itself. Add MM internal terms separately. Because the coupling
provides no cell virial, `run` rejects cell optimizers, `PressureConverged`
and `StressConverged` before evaluating forces. Use `ForceConverged` and a
fixed cell. This calculation cannot be sent to an MPI launcher.

## Further reading

- Barone & Cossi, *J. Phys. Chem. A* **102**, 1995 (1998).
- Jensen, *Introduction to Computational Chemistry*, environmental models.
- [Reference provenance](appendix-pyscf-oracle.md) describes how to compare with
  other programs.

## Questions for reflection

Why does the induced reaction field carry a one-half charging factor? Which additional terms are needed before an electrostatic solvent energy can be compared with an experimental solvation free energy?
