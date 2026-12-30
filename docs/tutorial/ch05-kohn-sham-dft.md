# Density Functional Theory

Status tables: [DFT roadmap](../roadmap/dft.md).

The many-electron wavefunction depends on all electron coordinates. The
electron density depends on just one position. Density functional theory
asks how much of the ground-state problem can be formulated using this
simpler variable without pretending that electron interactions disappear.

**Learning goals.** Explain a functional, identify the role of the density
theorems, and distinguish basis, grid, and functional errors.

**Before you begin.** [Hartree–Fock Theory](ch02-rhf.md) and the spin densities
of [Open-Shell Systems](ch03-open-shell.md).

## What the density theorems establish

A functional maps a whole function to a number. An energy functional thus
assigns energy to a density, not merely to a scalar density value. For the
usual nonrelativistic scalar-potential ground-state problem, the
Hohenberg–Kohn result relates ground-state density to external potential up
to a constant. The simplest argument assumes a nondegenerate ground state;
degeneracy and representability require additional care. The theorem does
not provide a practical approximate exchange–correlation functional.

The Kohn–Sham construction introduces auxiliary noninteracting orbitals to
reproduce the density. Its energy is

$$E=T_s+\int v_{\mathrm{ext}}(\mathbf r)\rho(\mathbf r)\,d\mathbf r
+E_H+E_{\mathrm{xc}}+E_{\mathrm{nuc}}.$$

$T_s$ is the auxiliary kinetic energy and $E_H$ the classical Coulomb energy.
$E_{\mathrm{xc}}$ includes exchange, correlation, and the kinetic-energy
difference from the interacting system. Functional differentiation produces
the potential $v_{\mathrm{xc}}=\delta E_{\mathrm{xc}}/\delta\rho$.
An energy and its derivative are not interchangeable:
$E_{\mathrm{xc}}$ is generally not $\operatorname{Tr}(PV_{\mathrm{xc}})$.

Local approximations use density at each point; gradient approximations
also use its spatial variation. Numerical quadrature replaces integrals
by weighted point samples. Refining that grid cannot supply a missing
diffuse orbital or remove a functional's self-interaction error.

## Kohn–Sham equations

Hartree-Fock builds an explicit exchange operator from the occupied orbitals.
Kohn-Sham DFT takes a different route. It says that a large part of the missing
many-electron physics can be captured more economically through a density
functional. Instead of carrying an explicit exchange matrix
$K(P^\sigma)$, the method asks for the exchange-correlation energy
$E_{\mathrm{xc}}[\rho_\alpha, \rho_\beta]$ and for the corresponding
potentials obtained by functional differentiation with respect to the spin
densities.

This means that the UHF pair of Fock matrices

$$
F^\alpha = H_{\mathrm{core}} + J(P) - K(P^\alpha),
\qquad
F^\beta = H_{\mathrm{core}} + J(P) - K(P^\beta)
$$

becomes, in UKS,

$$
F^\alpha = H_{\mathrm{core}} + J(P) + V_{\mathrm{xc}}^\alpha,
\qquad
F^\beta = H_{\mathrm{core}} + J(P) + V_{\mathrm{xc}}^\beta.
$$

The SCF choreography is unchanged. You still guess densities, build effective
matrices, diagonalize, rebuild densities, and test convergence. The difference
is that one of the matrix-building steps now happens in real space on a
numerical grid rather than purely through analytic four-index exchange
contractions.

## Real-space density

The bridge between matrix algebra and DFT is the real-space density. In the
atomic-orbital basis, the spin densities at a point $\mathbf{r}$ are

$$
\rho_\sigma(\mathbf{r}) =
\sum_{\mu\nu} P^\sigma_{\mu\nu}\chi_\mu(\mathbf{r})\chi_\nu(\mathbf{r}),
\qquad \sigma \in \{\alpha,\beta\}.
$$

The total density is $\rho = \rho_\alpha + \rho_\beta$. For gradient-based
functionals such as PBE, the calculation also needs derivatives of the density
with respect to space. That is why UKS needs more than the quantities used in
Hartree-Fock alone. It must also evaluate basis functions and their gradients
at many quadrature points.

The important conceptual point is that UKS does not abandon the basis-set
picture you learned in the RHF and UHF chapters. It adds a second numerical
layer on top of it. The density matrices still live in the AO basis. The
exchange-correlation functional is simply evaluated in real space and then
projected back into matrix form.

## Total energy

A common beginner mistake is to treat the exchange-correlation energy as if it
were recoverable from a matrix trace, in exact analogy with Hartree-Fock
exchange. In general it is not. The UKS total energy used in Atomiverse is

$$
E_{\mathrm{KS}} =
\sum_\sigma \mathrm{Tr}\!\left(H_{\mathrm{core}} P^\sigma\right)
+ \frac{1}{2}\mathrm{Tr}\!\left(J(P) P\right)
+ E_{\mathrm{xc}}
+ V_{\mathrm{nuc}}.
$$

The scalar $E_{\mathrm{xc}}$ is accumulated separately from the grid energy
density. It is not, in general, equal to
$\mathrm{Tr}(V_{\mathrm{xc}} P)$. That point is easy to miss if you think only
in terms of matrix formulas, but it is central to understanding why DFT is not
just Hartree-Fock with a different label.

## Calculation settings

The helium atom shows that a closed-shell singlet fits the same framework.
Hydrogen and lithium show open-shell occupations. The H₂ scan compares
UKS-LSDA against UHF on the same minimal-basis problem. When a total energy
looks surprising, inspect the one-electron, Coulomb, and exchange-correlation
pieces separately, and check that grid-integrated electron counts match the
intended occupations.

## Diagnostics and limitations

The first failure mode is numerical rather than conceptual. If the grid is too
coarse, the integrated electron counts drift and the exchange-correlation
contribution becomes noisy. The second failure mode is conceptual: carrying over
Hartree-Fock intuitions too literally and trying to reconstruct
$E_{\mathrm{xc}}$ from the matrix potential. The third is familiar from UHF:
the wrong `n_alpha` and `n_beta` values quietly define the wrong physical
problem.

If you keep the structure of this chapter in mind, UKS stops looking like an
entirely new field. It is still the same SCF loop you learned in the
introductory chapter, RHF,
and UHF chapters. The new ingredient is simply that one part of the effective
field is no longer an analytic exchange matrix but a numerically integrated
functional of the density.

## Practice plan

Use helium before a molecular scan: one alpha and one beta electron make
the electron count transparent. At fixed basis refine the radial and angular
grid, then tighten SCF. Only afterward compare functionals or enlarge the basis.

The runnable `examples/cpp/02_open_shell.cpp` solves the hydrogen
atom with the UHF and UKS (LSDA) methods. Start from that complete
example.

## Live Atomic and H₂ Numbers

| System | Method | \(E_\mathrm{total}\) (Ha) |
|--------|--------|--------------------------:|
| He | UKS-LSDA | **−2.771886** |
| He | UHF (same geometry) | −2.807784 |
| H | UKS-LSDA | **−0.435670** |
| Li | UKS-LSDA | **−7.221302** |

H₂ scan: UHF vs UKS-LSDA, STO-3G.

```molplot preset="molplot" theme="auto" width="100%" aspect="16:10"
mark: {type: line, point: true, tooltip: true, strokeWidth: 2}
data:
  values:
    - {R: 0.50, method: UHF, E: -1.042996}
    - {R: 0.60, method: UHF, E: -1.101128}
    - {R: 0.74, method: UHF, E: -1.116759}
    - {R: 1.00, method: UHF, E: -1.066109}
    - {R: 1.50, method: UHF, E: -0.957707}
    - {R: 2.00, method: UHF, E: -0.937213}
    - {R: 2.50, method: UHF, E: -0.933867}
    - {R: 3.00, method: UHF, E: -0.933285}
    - {R: 0.50, method: UKS-LSDA, E: -1.038469}
    - {R: 0.60, method: UKS-LSDA, E: -1.099776}
    - {R: 0.74, method: UKS-LSDA, E: -1.121207}
    - {R: 1.00, method: UKS-LSDA, E: -1.084898}
    - {R: 1.50, method: UKS-LSDA, E: -0.965796}
    - {R: 2.00, method: UKS-LSDA, E: -0.874831}
    - {R: 2.50, method: UKS-LSDA, E: -0.822541}
    - {R: 3.00, method: UKS-LSDA, E: -0.796166}
encoding:
  x: {field: R, type: quantitative, title: "R (Å)", scale: {zero: false}}
  y: {field: E, type: quantitative, title: "E (Hartree)", scale: {zero: false, nice: true}}
  color: {field: method, type: nominal, title: null}
  tooltip:
    - {field: method, type: nominal}
    - {field: R, type: quantitative, format: ".2f"}
    - {field: E, type: quantitative, format: ".6f"}
```

In this small-basis comparison, LSDA lies slightly below UHF near
equilibrium. The difference reflects a change of functional and density,
not an independently measured exact correlation energy. At large separation,
the approximate local functional does not recover the same separated-atom
limit as UHF. UHF's broken-symmetry energy must also be distinguished from
an exact spin-pure molecular wavefunction. Tightening SCF does not remove
either model limitation.

The move from RHF to UHF changed the spin structure of the SCF problem but kept
the Hartree-Fock mean field. The move from UHF to UKS changes something deeper:
it keeps the same spin-resolved SCF skeleton, but it replaces explicit
Hartree-Fock exchange with an exchange-correlation functional of the density.

## Numerical quadrature

Analytic Hartree-Fock exchange can be expressed directly in terms of the ERI
tensor. General exchange-correlation functionals cannot. UKS therefore replaces
the formal real-space integral

$$
\int f(\mathbf{r})\, d\mathbf{r}
$$

with a quadrature sum over grid points $\mathbf{r}_g$ and weights
$w_g$:

$$
\int f(\mathbf{r})\, d\mathbf{r}
\approx
\sum_g w_g f(\mathbf{r}_g).
$$

At each grid point the code evaluates the basis, reconstructs
$\rho_\alpha$ and $\rho_\beta$, asks the chosen functional for
$\varepsilon_{\mathrm{xc}}$ and its derivatives, accumulates the scalar
$E_{\mathrm{xc}}$, and assembles the matrices
$V_{\mathrm{xc}}^\alpha$ and $V_{\mathrm{xc}}^\beta$.

## Molecular XDM dispersion

The exchange-hole dipole moment (XDM) model estimates dispersion from the
occupied orbitals. For isolated neutral closed-shell molecules containing
only H and O, evaluate the two-body Becke–Johnson correction after a
converged STO-3G calculation. The example uses PBE and illustrative damping
parameters $a_1$ (dimensionless) and $a_2$ (Å). The read-only properties
`basis`, `a1` and `a2` report the RKS basis and damping parameters in the same units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
ks.calc_energy(frame)
xdm = atv.scf.XDM(ks, a1=0.754, a2=1.102)
print(xdm.basis, xdm.a1, xdm.a2)
correction = xdm.calc_energy(frame)
print(correction, xdm.atoms[0].volume, xdm.pair(0, 1).c6)
forces = xdm.fixed_forces  # (N, 3), Ha/Bohr, in Frame order
print(forces[0])  # explicit dispersion force on oxygen
```

The return value is the dispersion correction alone in Hartree. The Frame
retains its SCF energy and any force columns. XDM keeps the RKS object alive
and reads its latest result. It checks that the unwrapped geometry and atom
order match the RKS solve and rejects ghost atoms.

The read-only property `fixed_forces` returns an independent copy of the
forces from the last successful `calc_energy` call. Reading it before the
first success raises `RuntimeError`. Each row is the negative derivative of
the pair energy with respect to that atom's position, holding $C_6$, $C_8$,
$C_{10}$ and the BJ radius fixed. These forces exclude the SCF forces and
the response of the orbitals, density and Hirshfeld partition. Repeating
the SCF solve at displaced positions changes those parameters, so the
resulting energy differences measure a different derivative.

To supply the reference at evaluation time, construct
`xdm = atv.scf.XDM("STO-3G", 0.754, 1.102)` and call `xdm.calc_energy(frame, ks)`.
For a saved determinant, use `xdm.calc_energy(frame, occupied, energies)` with
one column per doubly occupied spatial orbital and its energy in Hartree.
Use the raw STO-3G contractions in Frame order, with O rows 1s, 2s, 2px,
2py, 2pz and one H 1s row. Each column must be normalized and orthogonal
to the others in the AO overlap metric. The arrays carry no geometry.
Supply the same coordinates and atom order used to generate them.

The atomic snapshots give squared moments (`m1`, `m2`, `m3` in Bohr², Bohr⁴,
Bohr⁶), volume and polarizability (`alpha`) in Bohr³ and population in
electrons. Pair indices start at zero. Each pair reports `c6`, `c8`, `c10`
in Ha Bohrⁿ and the damping `radius` in Bohr. Only distinct pairs contribute
to the energy and explicit forces.

Hirshfeld partitioning uses natural cubic interpolation of $r^2 \rho^0$
on a compact radial mesh. The H and O shell populations come from the
[numerical neutral-atom observations](https://github.com/aoterodelaroza/postg/blob/1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5/atomicdata.f90)
of Otero de la Roza and collaborators (source distributed under GPL-3.0-or-later).
The [PBE free volumes](https://github.com/aoterodelaroza/postg/blob/1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5/param.f90#L267-L269)
scale the CRC Handbook (88th ed.) polarizabilities independently of that mesh.
See Becke and Roussel, *Phys. Rev. A* **39**, 3761 (1989), and Becke and
Johnson, *J. Chem. Phys.* **127**, 154108 (2007).

## Example configuration

The basic call looks like this:

```cpp
cpu::scf::UKS uks{cpu::scf::BasisSet::STO3G, n_alpha, n_beta,
                  cpu::xc::XCType::LSDA};
uks.set_max_iter(max_iter);
uks.calc_energy(frame);
const double energy = frame.meta.get(kEnergy);
```

> **Element coverage:** like the other Gaussian-basis tutorials, STO-3G here
> supports elements **H through O (Z = 1–8)**; heavier atoms throw in
> `calc_energy` rather than returning a wrong number.

The spin counts play the same role they did in UHF. The new ingredient is the
choice of exchange-correlation functional and the numerical grid used to
evaluate it. The example uses LSDA because it is the clearest first step.

## Noncollinear spin with molecular GKS

A spinor can point in any direction. This hydrogen atom starts with its
spin along $+y$, so the off-diagonal density is imaginary.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.zeros(1))
atoms.insert("atomic_number", np.array([1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

ks = atv.scf.GKS("STO-3G", xc="LSDA")
spinor = np.array([1.0, 1.0j]) / np.sqrt(2)
ks.set_initial_density(np.outer(spinor, spinor.conj()))
print(ks.calc_fixed_energy(frame), ks.vxc[0, 1])
result = ks.calc_energy(frame)
print(result.energy_ha, ks.exc_ha, ks.veff)
```

The optional `xc` keyword defaults to `"LSDA"`. Use `"PBE"` for multi-collinear PBE.
Other names raise `ValueError` with the two choices GKS accepts.

Use a Hermitian complex matrix of shape $(2N,2N)$ for $N$ spatial AOs.
All alpha AOs precede all beta AOs. The trace with the spinor overlap
must equal the electron count. The method copies the seed and reuses
it on each call. Without a seed, SCF starts from the core Hamiltonian.
`calc_fixed_energy` requires a seed and leaves the Frame unchanged.
Both calls expose independent NumPy copies of `density`, `vxc` and
`veff` at the evaluated density. Energies and potentials are in Hartree.
SCF also writes the total energy in Frame units.

At a grid point write the spin density as
$(nI+\mathbf m\cdot\boldsymbol\sigma)/2$. The lower-left element is
$(m_x+i m_y)/2$. Contracting four real symmetric AO matrices suffices
because the antisymmetric part cancels between real basis functions.
Each block of $g$ points and $b$ active AOs costs $O(gb^2)$.
Slater exchange and VWN5 correlation on the Fine grid use the eigenvalues
$(n\pm |\mathbf m|)/2$. For a fully polarized spinor, $|\mathbf m|=n$.
LSDA treats a minority eigenvalue within roundoff of zero as empty so
that rotating the spin rotates the potential without changing its eigenvalues.
With $v_\pm$ the two density derivatives,

$$
V_{\rm xc}=\tfrac12(v_++v_-)I+
\tfrac12(v_+-v_-)\,\hat{\mathbf m}\cdot\boldsymbol\sigma.
$$

The spin term vanishes for $|\mathbf m|<10^{-20}$ in atomic units.
The effective potential adds the same Coulomb matrix to both diagonal
blocks. The energy includes half the Hartree trace and the full integrated
XC energy. The method occupies one spinor per electron and checks both
the energy change (default $10^{-11}$ Ha) and the occupied–virtual
gradient norm ($10^{-8}$ Ha). It raises an error after `max_iter`
unsuccessful steps (default 200). This nonrelativistic method
uses normalized STO-3G contractions when that basis is selected.
It supplies no analytic nuclear forces.

### Multi-collinear PBE

Project the magnetization and all three of its spatial derivatives onto
a spin direction $u$. Call the resulting four-vector $s$ and write
$t=(n,\nabla n)$. For the polarized PBE energy density $f(t,s)$,
[Pu et al.](https://doi.org/10.1103/PhysRevResearch.5.013036) average
$h=f+s\cdot f_s$ over the spin sphere. Differentiating along
$s\mapsto\lambda s$ at $\lambda=1$ gives $h_t=f_t+\dot f_t$ and
$h_s=2 f_s+\dot f_s$. This gives all potential terms without forming
the full Hessian. Interchanging spins pairs opposite directions, so a
rule of size $L$ adds $O(gL)$ work per spatial block with $L/2$ projections
per point. The AO product rule includes gradients on both orbitals.

Use the hydrogen Frame above with a partially polarized density to
compare two angular resolutions at the same geometry.

```python
density = np.array([[0.6, 0.1 - 0.2j], [0.1 + 0.2j, 0.4]])
for count in (50, 770):
    ks = atv.scf.GKS("STO-3G", xc="PBE", spin_samples=count)
    ks.set_initial_density(density)
    print(ks.spin_samples, ks.calc_fixed_energy(frame), ks.vxc[0, 1])
```

`spin_samples` counts the full Lebedev sphere and defaults to 770 for PBE.
The available sizes are 6, 38, 50, 86, 110, 194, 266, 302, 350, 434, 590,
770 and 1454. The read-only properties `xc` and `spin_samples` report the
resolved choices. Omit `spin_samples` for LSDA.

For a common spin axis, continuous averaging recovers collinear PBE by
integrating $d[z f(t,zs)]/dz$ from zero to one. Finite rules can retain
orientation dependence. Check convergence of both energy and potential,
especially near full polarization where a sampled direction can leave
an empty minority channel and a large response.

## Questions for reflection

How can a density theorem be exact while an LSDA result is approximate? Which study distinguishes functional error from an inadequate integration grid?
