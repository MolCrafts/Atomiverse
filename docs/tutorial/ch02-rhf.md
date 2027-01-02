# Hartree–Fock Theory

Status tables: [Hartree–Fock roadmap](../roadmap/hartree-fock.md).

Why do two hydrogen atoms bind? This small system contains the essential
competition between electronic motion, nuclear attraction, and electron
repulsion. Hartree–Fock gives a first organized approximation to that
competition, not an exact description of a two-electron molecule.

**Learning goals.** Interpret an electronic Hamiltonian, understand the
single-determinant restriction, and explain why an orbital solve must iterate.

**Before you begin.** Read [Basis Sets](ch04-basis-sets.md) and the variational
principle in [Mathematical Tools](mathematical-tools.md).

## The fixed-nuclei electronic problem

In the Born–Oppenheimer picture we solve for electrons at fixed nuclear
positions and use the resulting energy as a potential for slower nuclear
motion. This neglects nonadiabatic coupling and needs special care when
electronic states approach one another. In atomic units,

$$\hat H_e=\sum_i\left[-\frac12\nabla_i^2-
\sum_A\frac{Z_A}{|\mathbf r_i-\mathbf R_A|}\right]
+\sum_{i<j}\frac1{|\mathbf r_i-\mathbf r_j|}.$$

The terms represent electronic kinetic energy, electron–nucleus attraction,
and electron repulsion. Add nuclear repulsion
$E_{\mathrm{nuc}}=\sum_{A<B}Z_AZ_B/R_{AB}$ to obtain a total fixed-geometry
energy. An orbital energy sum is not this total energy.

Electrons are fermions: exchanging two electron labels changes the sign of
the wavefunction. A Slater determinant enforces this antisymmetry. HF
minimizes within single determinants rather than within all many-electron
states. Restricted HF additionally pairs alpha and beta electrons in common
spatial orbitals. That is useful near many closed-shell equilibrium
geometries, but can fail badly in bond dissociation.

## Self-consistency and stationarity

In a real AO basis, the closed-shell density is
$P=2C_{\mathrm{occ}}C_{\mathrm{occ}}^{T}$ and $\operatorname{Tr}(PS)=N_e$.
The Fock matrix depends on that density, while solving its generalized
eigenproblem determines the next density. Self-consistency makes these two
descriptions agree. A small density change should be considered together
with energy and orbital residuals; a stalled iteration is not a proof of
stationarity or of electronic stability.

## Theory

### Why SCF has to iterate

Suppose there is a fixed symmetric matrix $H_0$, a current density-like matrix
$P$, and a scalar coupling strength $\alpha$. A stripped-down model of the
self-consistent field (SCF) problem says the matrix we solve at iteration $k$ is

$$ H^{(k)} = H_0 + \alpha P^{(k)}. $$

Once $H^{(k)}$ is available, we diagonalize it,

$$ H^{(k)} C^{(k)} = C^{(k)} \varepsilon^{(k)}, $$

take the occupied columns of $C^{(k)}$, and rebuild the next density as

$$ P^{(k+1)} = C_{\mathrm{occ}}^{(k)} \left(C_{\mathrm{occ}}^{(k)}\right)^T. $$

This algebraic model isolates the fixed-point structure before introducing
molecular integrals. The current density changes the next matrix, the
matrix changes the occupied subspace, and that subspace determines the next
density. One convergence diagnostic asks whether the density changes little:

$$ \left\|P^{(k+1)} - P^{(k)}\right\|_F < \mathrm{tol}. $$

If you keep only one picture from the first half of this chapter, keep this one:
**SCF is an attempt to make the matrix used for the solve consistent with the
orbitals that the solve itself produces.**

## Molecular orbital equations

Now keep the loop and replace the introductory matrix with real physics: H₂ in
the minimal STO-3G basis — tiny enough to inspect by eye, rich enough to
introduce every central object in closed-shell Hartree-Fock.

We are no longer solving for eigenvectors of an arbitrary symmetric matrix. We
solve for molecular orbitals expanded in a finite atomic-orbital basis
$\{\chi_\mu\}$. Because those basis functions overlap, the eigenproblem is not
the ordinary $FC = C\varepsilon$ form. It is the **generalized** eigenproblem

$$ F C = S C \varepsilon, $$

where $S$ is the overlap matrix — a measure of how far the basis is from being
orthonormal. The matrix $H_{\mathrm{core}}$ collects the one-electron physics
(kinetic energy plus electron-nucleus attraction). The four-index tensor
$(\mu\nu|\lambda\sigma)$ stores the electron-electron repulsion integrals. These
fixed quantities come entirely from the geometry and the basis set; once they
are available, the SCF loop can begin.

Closed-shell RHF assumes electrons come in pairs sharing the same spatial
orbital. Near the equilibrium geometry of H₂ this is a useful approximation: two
electrons share one occupied spatial orbital, giving the density matrix

$$ P = 2\, C_{\mathrm{occ}} C_{\mathrm{occ}}^T. $$

The factor of $2$ is the signature of the closed-shell model — each occupied
spatial orbital carries one $\alpha$ and one $\beta$ electron. The effective
matrix is now the Fock matrix,

$$ F_{\mu\nu} = H_{\mathrm{core},\mu\nu} +
\sum_{\lambda\sigma} P_{\lambda\sigma}
\left[(\mu\nu|\lambda\sigma) - \tfrac{1}{2}(\mu\lambda|\nu\sigma)\right]. $$

This is the RHF version of the introductory update $H = H_0 + \alpha P$. The
form is more elaborate, but the logic is identical: the current density
determines the next Fock matrix, which determines the next occupied orbitals,
which determine the next density.

The `[exact_jk]` preparation log reports integral storage in `cache_bytes`.
When the full eightfold tensor exceeds the memory budget, the direct solver
can retain selected shell quartets. The reported size then includes their
values, row descriptors and readiness flags. Zero means all quartets are
evaluated on demand without retention.

## Overlap and conditioning

**Concept.** The generalized eigenproblem $FC = SC\varepsilon$ exists because
atomic-orbital basis functions overlap. Usually that overlap is benign. But
nothing stops a basis from becoming *nearly redundant* — diffuse functions on
neighboring atoms describing the same region of space, or two centers drifting
close together during a scan or optimization. Then some linear combination of
basis functions is almost the zero function, the overlap matrix $S$ acquires
an eigenvalue near zero, and every solver that implicitly divides by those
eigenvalues starts amplifying noise instead of describing physics.

**Math.** Diagonalize the overlap, $S = U s U^\mathrm{T}$. Löwdin's symmetric
orthogonalization $X = U s^{-1/2} U^\mathrm{T}$ turns Roothaan–Hall into an
ordinary eigenproblem $F' C' = C' \varepsilon$ with $F' = X^\mathrm{T} F X$
and $C = X C'$ — but $s^{-1/2}$ blows up exactly when $s_i \to 0$.
*Canonical* orthogonalization instead **drops** the offending directions:
keep only the eigenpairs with $s_i \ge \tau$ and form the rectangular

$$ X = \tilde U \tilde s^{-1/2} \in \mathbb{R}^{n \times m}, \qquad
   X^\mathrm{T} S X = I_m, \quad m \le n. $$

The molecular-orbital count shrinks to $n_\mathrm{mo} = m$: the coefficient
matrix $C = XC'$ becomes $n \times m$, while the density
$P = 2 C_\mathrm{occ} C_\mathrm{occ}^\mathrm{T}$ stays $n \times n$. An exactly redundant direction contains no independent information. A
direction with a small but nonzero overlap eigenvalue is only approximately
redundant; removing it changes the trial space and requires a threshold
convergence test.

**Algorithm.** Set the threshold with
`set_linear_dependency_threshold` (default $\tau = 10^{-8}$ on the raw $S$
eigenvalues; PySCF ≥ 2.13 applies $10^{-6}$ by default). Each `calc_energy()` builds
the orthogonalizer once: if nothing falls below $\tau$ the solver keeps its
LAPACK `dsygvd` path, and only when columns are actually dropped does
diagonalization switch to the two-step $X^\mathrm{T} F X$ path. The
threshold 0 disables filtering entirely.

A worked pathological case: H₂ at $0.7414$ Å plus a bare proton placed
$10^{-5}$ Å from the first hydrogen (charge $+1$, 6-31G, $n_\mathrm{ao} = 6$).
The two near-coincident centers make two overlap eigenvalues collapse to
$\approx 3.5 \times 10^{-12}$ and $\approx 1.1 \times 10^{-10}$ — the next one
up is a healthy $0.126$. With the default threshold the solver drops exactly
those 2 directions ($n_\mathrm{mo} = 4$ of $6$), converges cleanly, and its
electronic energy matches a PySCF 2.13.1 reference for the identical system
to better than $10^{-6}$ Hartree. The clean H₂/6-31G energy
($-1.1267339671$ Hartree) is untouched to within $10^{-8}$ Hartree.

**Limitations.** Dropping directions makes the *energy* well-defined but the
orbital count basis-dependent: downstream consumers must read
$n_\mathrm{mo}$ from the result
(`determinant().orbital_energies(Spin::alpha).size()`), not assume
$n_\mathrm{ao}$. The threshold acts on raw eigenvalues, a
simpler convention than PySCF's normalized-overlap variant.

## Convergence diagnostics

**Concept.** The SCF fixed-point iteration has no built-in guarantee of
convergence. When the HOMO–LUMO gap is small — stretched bonds, transition
metals, radicals — the bare iteration tends to *oscillate*: the occupied and
virtual subspaces swap character between iterations, each density undoing the
previous one. Convergence acceleration is therefore not a luxury bolted onto
Hartree–Fock; it is part of what makes the method usable. Three tools cover
most of practice: damping, DIIS, and the level shift.

**Damping** mixes the new density with the old one,
$P \leftarrow (1-\alpha) P_\mathrm{new} + \alpha P_\mathrm{old}$, trading
speed for stability. Atomiverse applies this mix after diagonalization
until DIIS has two vectors. `rhf.set_damping(0.4)` sets the old
density fraction. The energy uses the
incoming density, so this change first affects the second reported energy.

PySCF 2.15.1 mixes the current and previous Fock matrices before
diagonalization. With `set_diis(8, start=5)` and damping 0.4 it mixes on
zero-based cycles 1 through 3. Cycle 0 has no previous Fock. With a start
cycle of 1 the mixing window is empty. Compare converged energies for the
same state across programs. Intermediate energies and iteration counts
can differ.

**DIIS** (Pulay's Direct Inversion in the Iterative Subspace) extrapolates
the Fock matrix from its recent history, choosing the combination that
minimizes the commutator error $e = X^\mathrm{T}(FPS - SPF)X$ — zero exactly
at self-consistency. It is the default accelerator (`set_diis(0)` turns it off)
and usually converges equilibrium molecules in 10–20 iterations.

The `start` argument of `set_diis` counts from zero. With a start of 4 the
mixer ignores cycles 0 through 3, stores the first Fock and residual at
cycle 4 and can first extrapolate at cycle 5. `history` sets the
maximum number of pairs independently. A full history replaces its oldest
pair. A depth of 1 leaves no second pair for extrapolation.

Each call to `calc_energy` starts with an empty history and reads the current
controls. A compatible converged density can still seed the next run.
To compare iteration counts from the same initial guess, construct a fresh
method for each schedule. This example shows how to change the schedule
on an existing method.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

rhf = scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
rhf.set_init_guess("hcore")
rhf.set_damping(0.0)
rhf.set_convergence(rhf.tol, residual=1e-8)
for depth, start in [(2, 1), (8, 4)]:
    rhf.set_diis(depth, start=start)
    rhf.calc_energy(frame)
    print(depth, start, rhf.converged(), rhf.iterations(), rhf.energy())  # Ha
```

For a converged molecular RHF ground state, damping can change the number
of cycles. The force at the same occupied subspace should stay the same.
DIIS can still change the orbital energies used in the last diagonalization.
For the overlap derivative, Atomiverse projects the physical Fock matrix
into the occupied subspace. This keeps the force consistent with the
converged density.

Using the water Frame above, compare the signed forces in eV/Å. Each
call also writes the three force columns `fx`, `fy`, and `fz` on the Frame.

```python
for damping in (0.0, 0.1):
    method = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    method.set_init_guess("hcore")
    method.set_damping(damping)
    method.set_diis(8, start=5)
    method.set_convergence(method.tol, residual=1e-8)
    forces = method.calc_forces(frame)
    assert method.converged()
    print(damping, method.iterations(), forces)
```

**Level shift** (Saunders & Hillier, *Int. J. Quantum Chem.* **7**, 699
(1973), DOI [10.1002/qua.560070407](https://doi.org/10.1002/qua.560070407))
attacks the oscillation mechanism directly. Shifting the Fock matrix by

$$ F' = F + \lambda\,(S - S\,D_\mathrm{occ}\,S), \qquad
   D_\mathrm{occ} = P/2, $$

uses the spin-summed RHF density $P$. For $S$-orthonormal occupied orbitals,
$P/2 = C_\mathrm{occ} C_\mathrm{occ}^\mathrm{T}$. The correction vanishes on
those orbitals and acts as $\lambda S$ on their virtual complement.
**Only when the occupied space is invariant under the Fock operator** does
this leave occupied eigenvalues unchanged and raise every virtual eigenvalue
by exactly $\lambda$. Earlier in SCF it can change which orbitals are occupied.

When DIIS is active, it extrapolates the unshifted Fock matrix. Atomiverse
then applies the level shift before diagonalization. While DIIS is inactive,
damping mixes the density obtained from diagonalization with the previous
density. RHF skips shifts with $|\lambda| \le 10^{-4}$ Ha.
A positive shift can suppress oscillations but can also slow convergence.
Try 0.5 Ha on water with a core Hamiltonian guess.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

rhf = scf.RHF("6-31G", tol=1e-12, max_iter=200)
rhf.set_init_guess("hcore")
rhf.set_convergence(rhf.tol, residual=1e-8)
rhf.set_damping(0.0)
rhf.set_diis(8, start=1)
rhf.set_level_shift(0.5)  # Hartree
rhf.calc_energy(frame)
assert rhf.converged()
print(rhf.iterations(), rhf.energy())  # total energy in Hartree
```

For this geometry, shifts of 0, 0.5 and 2 Ha converge to the same state
within $10^{-9}$ Ha (about $-75.98397447$ Ha). Different initial guesses
or shifts can lead to different stationary states. After convergence the
solver diagonalizes the physical Fock again to report unshifted orbital
energies. The first update is a better way to see the shift in action.
With `max_iter=2`, the 6-31G energies for the three shifts are approximately
$-70.8278$, $-73.5396$ and $-74.9856$ Ha respectively. These are
unconverged energies.

## Fix occupations by molecular symmetry

Use `set_symmetry` to follow a closed-shell state through orbital crossings.
For example, this water molecule lies in the yz plane. The twofold axis
is z, so the out-of-plane p orbital belongs to B1. Leave B1 empty and
put eight electrons in A1. The last pair goes into B2.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

rhf = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
rhf.set_convergence(1e-11, residual=1e-8)
rhf.set_symmetry("C2v", {"A1": 8, "B1": 0})
result = rhf.calc_energy(frame)
assert result.converged
assert rhf.irrep_populations == {"A1": 8, "B1": 0, "B2": 2}
print(result.energy_ha, rhf.orbital_irreps)
occupied = rhf.irrep_projector("A1", occupied_only=True)
rhf.calc_forces(frame)
rhf.clear_symmetry()
```

The group must be one of C1, Ci, Cs, C2, C2h, C2v, D2 or D2h.
The calculation tries the supplied axes about the molecular centre first.
For Cs the mirror is xy. For C2, C2h and C2v the twofold axis is z.
When reorientation is needed, the calculation tests principal axes and
candidate directions from equivalent sites. It prefers yz for planar
C2v and xy for planar D2h. Align the input yourself if a higher-symmetry
molecule admits several choices. A distorted geometry raises an error.

With `rhf.set_symmetry("C2v")`, every pair can choose its irrep.
A specified count must be even and nonnegative, including zero.
Each constrained irrep fills its lowest levels first. Remaining pairs
fill the lowest energies across *unspecified* irreps only. Energy ties
at nine decimal places in Hartree retain group table order.
The solver projects each orbit of basis functions with the group
characters and removes linearly dependent directions within each block.
It rejects absent irreps or insufficient capacity after filtering.

`symmetry_group` and `irrep_electrons` describe the request.
`irrep_populations` and `orbital_irreps` report a converged determinant,
with occupied columns first. The projector acts on AO coefficient vectors
as $C C^\mathsf{T} S$ for the selected columns, so it need not be symmetric.
By default it includes virtual orbitals. Changing or clearing the symmetry
discards the solution and density history. In C++, either operation keeps
the ASPC settings from `set_predictor()` and starts a new sample history.

Use isolated all-electron RHF with exact Coulomb and exchange and a MINAO
or Hcore guess. Periodic cells in periodic mode, ECPs, X2C, dispersion,
embedding, fields, solvent, MOM, SOSCF and Car–Parrinello propagation are
incompatible. Forces describe the chosen stationary state. A displacement
that breaks the group cannot be evaluated with the same constraint.

## Practice plan

Use H₂ in STO-3G at an explicit separation. Check the two-electron count,
one occupied spatial orbital, energy units, nuclear repulsion convention,
and successful convergence. Compare a reference energy only at the same
geometry and numerical problem.

Then scan the bond length and compare consistently defined separated-atom
limits. An RHF dissociation error is not repaired by more SCF iterations.
Use [Open-Shell Systems](ch03-open-shell.md) and
[Electron Correlation](ch07-correlation.md) to investigate which restriction
is responsible. Small unexpected results are useful diagnostics, not a
reason to abandon the calculation or simply loosen its acceptance criteria.

## Practice

```cpp
cpu::Frame frame(2);
frame.span(kAtom_x)[0] = 0;    frame.span(kAtom_y)[0] = 0; frame.span(kAtom_z)[0] = 0;
frame.span(kAtom_x)[1] = 0.74; frame.span(kAtom_y)[1] = 0; frame.span(kAtom_z)[1] = 0;
frame.span(kAtom_atomic_number)[0] = 1;
frame.span(kAtom_atomic_number)[1] = 1;
frame.box = cpu::Box::cubic(100.0);

cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10,
                  /*max_iter=*/100};
rhf.calc_energy(frame);                        // eV on frame.meta.get(kEnergy)
double e_ha = rhf.energy();            // total energy [Hartree]
```

Two nuclei at the equilibrium bond length, each of charge \(+1\), give two
electrons for one occupied spatial orbital under RHF. STO-3G here covers
**H–O (Z = 1–8)**; heavier nuclei throw rather than invent a basis row.

The electronic energy is the usual closed-shell trace form:

$$ E_{\mathrm{RHF}} =
\tfrac{1}{2}\mathrm{Tr}\!\left[P(H_{\mathrm{core}} + F)\right] + V_{\mathrm{nuc}}. $$

## Beside the mean field

`MeanFieldMethod` keeps the SCF. `calc_energy` writes the energy onto the Frame.
`calc_forces` writes that energy and the nuclear forces. Correlation, continuum
solvent, and the closed-shell CPHF Hessian and polarizability are other
types. They take an `RHF`; they are not members of it.

```cpp
cpu::Frame frame(2);
frame.span(kAtom_x)[0] = 0;
frame.span(kAtom_y)[0] = 0;
frame.span(kAtom_z)[0] = 0;
frame.span(kAtom_x)[1] = 0.74;
frame.span(kAtom_y)[1] = 0;
frame.span(kAtom_z)[1] = 0;
frame.span(kAtom_atomic_number)[0] = 1;
frame.span(kAtom_atomic_number)[1] = 1;
frame.box = cpu::Box::cubic(100.0);

cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10};
rhf.calc_energy(frame);   // frame.meta.get(kEnergy) [eV]; rhf.energy() [Hartree]
cpu::scf::GradientResult g = rhf.calc_forces(frame); // kAtom_fx/fy/fz [eV/Å]

cpu::scf::MP2Result mp2 = cpu::scf::MP2<cpu::scf::RHF>{rhf}.calc_energy(frame);
cpu::vib::HessianResult H =
    cpu::scf::Hessian<cpu::scf::RHF>{rhf}.run(frame); // [eV/Å²]
```

`Polarizability<RHF>::run()` does not take a Frame: call `rhf.calc_energy(frame)`
first, then read the 3×3 tensor [a.u.]. Continuum solvent is
`WithSolvent<RHF>{std::move(rhf), SolventModel::CPCM, eps}.calc_energy(frame)`.

Orbital stability and CIS/TDA read that same converged determinant. They are
not members of `RHF` (`pyscf.scf.stability.rhf_stability`,
`pyscf.tdscf.rhf.TDA`). Singlet EOM-EE-CCSD is a method of the CC object
(`pyscf.cc.ccsd.CCSD.eomee_ccsd_singlet`), not of `RHF`.

```cpp
cpu::scf::StabilityResult st = cpu::scf::Stability<cpu::scf::RHF>{rhf}.run();
cpu::scf::ExcitedStatesResult ex = cpu::scf::TDA<cpu::scf::RHF>{rhf}.solve(1);
cpu::scf::EOMEECCSDResult eom =
    cpu::scf::CCSD<cpu::scf::RHF>{rhf}.eom_ee_ccsd(frame, /*n_states=*/1);
```

## Check whether a converged RHF state is stable

Stretching H₂ can make a converged RHF solution unstable to spin separation.
This example uses a bond length of 1.5 Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.5]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = atv.scf.RHF("STO-3G", tol=1e-12)
rhf.calc_energy(frame)
result = atv.scf.Stability(rhf).run()
print(result.internal_stable, result.external_stable)  # True False
print(result.internal_eigenvalue, result.external_eigenvalue)  # Hartree
```

`Stability` reads the latest converged determinant without repeating SCF or
writing the Frame. It requires real closed-shell RHF with integer occupations
and at least one occupied and one virtual orbital. The lowest singlet and
triplet $A+B$ eigenvalues measure stability within RHF and toward UHF,
respectively. A value below −1e−8 Ha signals instability. This analysis
excludes complex orbital rotations.

`result.rotated_C` returns an independent NumPy matrix with AO rows and MO
columns. For an external instability it gives an alpha orbital seed for UHF.
The largest generator component has magnitude 20 degrees. Keep the original
beta orbitals. For an externally stable state the matrix contains the
original RHF coefficients. The mode sign is arbitrary.

## Static dipole response

For a closed-shell molecule at fixed geometry, column $b$ of the static
polarizability gives the dipole change per unit field along axis $b$.
The Python method solves RHF once and returns an independent 3 × 3 array
in atomic units. A successful call writes the energy in the Frame's units
and preserves forces. A failed reference or response leaves the Frame
unchanged. The dense response solve needs at least one virtual orbital
and stores a matrix of dimension $n_{\rm occ} n_{\rm virt}$.

```python
import molpy
import numpy as np
from atomiverse.scf import RHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
rhf = RHF("STO-3G", tol=1e-13, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-11)
alpha = rhf.polarizability(frame)
print(alpha[2, 2])  # About 3.0663 a.u. along the bond
```

For the device call, import `CudaRHF` from `atomiverse.scf` and use
`CudaRHF("STO-3G", tol=1e-13, max_iter=200).polarizability(frame)`.
CUDA sets the orbital threshold internally. Use standalone, unembedded
closed-shell RHF with at least one virtual orbital and shells through f.
The dense AO integrals and two copies of the occupied–virtual Hessian
must fit in device memory. For `n` atomic orbitals, the reference SCF also
uses two Fock buffers of `n² × ceil(n/2)` elements each, even for STO-3G.
The response uses double precision in every CUDA precision mode.

## TDHF, CIS(D), and G0W0

Full TDHF, CIS(D), and spectral G0W0 are not members of `RHF`.
`TDHF<RHF>::solve`, `CISD<RHF>::solve`, and `G0W0<RHF>::run` read the
determinant from a finished `calc_energy` and do not write the Frame.
`Hessian<RHF>::run` writes the energy and returns the nuclear Hessian.
Open-shell Hessians use the same shape: `Hessian<UHF>::run(frame)` and
`Hessian<ROHF>::run(frame)`.

```cpp
cpu::Frame frame(2);
frame.span(kAtom_x)[0] = 0;
frame.span(kAtom_y)[0] = 0;
frame.span(kAtom_z)[0] = 0;
frame.span(kAtom_x)[1] = 0;
frame.span(kAtom_y)[1] = 0;
frame.span(kAtom_z)[1] = 0.74;
frame.span(kAtom_atomic_number)[0] = 1;
frame.span(kAtom_atomic_number)[1] = 1;
frame.box = cpu::Box::cubic(20.0);

cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-12};
rhf.calc_energy(frame); // frame.meta.get(kEnergy) [eV]
cpu::scf::GradientResult g = rhf.calc_forces(frame); // kAtom_fx/fy/fz [eV/Å]

cpu::scf::ExcitedStatesResult tdhf =
    cpu::scf::TDHF<cpu::scf::RHF>{rhf}.solve(1); // pyscf.tdscf.rhf.TDHF
cpu::scf::CISDResult cisd =
    cpu::scf::CISD<cpu::scf::RHF>{rhf}.solve(1); // not pyscf.ci.cisd.CISD
cpu::scf::G0W0Result gw =
    cpu::scf::G0W0<cpu::scf::RHF>{rhf}.run(); // pyscf.gw.gw_exact.GWExact
cpu::vib::HessianResult H =
    cpu::scf::Hessian<cpu::scf::RHF>{rhf}.run(frame); // [eV/Å²]
```

## Closed-shell limits

**Concept.** RHF is not a general-purpose method with occasional failures — it
is a method whose derivation *assumes* a specific electronic structure: every
occupied spatial orbital holds exactly two electrons of opposite spin. That
assumption has two immediate consequences. The electron count $N_e$ must be
even, and the spin multiplicity must be $M = 1$ (a singlet). Feed RHF anything
else and the failure is not numerical noise; the ansatz itself no longer
describes the state you asked for.

**Math.** The closed-shell density is built from $N_e/2$ doubly-occupied
orbitals:

$$ P_{\mu\nu} = 2 \sum_{i=1}^{N_e/2} C_{\mu i} C_{\nu i}. $$

For odd $N_e$, integer division silently truncates: $\lfloor 9/2 \rfloor = 4$
doubly-occupied orbitals describe $8$ electrons — one electron simply
disappears from the calculation. The resulting energy is perfectly convergent
and perfectly meaningless.

**Algorithm.** Atomiverse guards against this at the single choke point every
Gaussian-SCF path passes through: the occupation resolution inside
`MeanFieldMethod<D>::calc_energy`, before any allocation or iteration. It checks that
$n_\alpha \ge 0$, $n_\beta \ge 0$, $n_\alpha + n_\beta = N_e$, and
$n_\alpha = n_\beta$ for a restricted spin treatment, and throws
`std::invalid_argument` otherwise. The classic trap now fails loudly: the water
cation ($\mathrm{H_2O^+}$, $N_e = 9$) run through `RHF` yields
$n_\alpha = n_\beta = 4$, the sum $8 \ne 9$ trips the guard, and no SCF
iteration ever runs.

```cpp
// H2O+, 9 electrons — integrals stay private inside the method.
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/1};
rhf.calc_energy(frame);               // throws std::invalid_argument — not silence
```

**Limitations.** The guard validates bookkeeping, not physics. A biradical
singlet passes every check and still breaks the RHF ansatz; that failure mode
needs the unrestricted treatment of
[Open-Shell Systems](ch03-open-shell.md), where the section
[Charge and spin conventions](ch03-open-shell.md#charge-and-spin-conventions) gives the full $(N_e, M) \to (n_\alpha, n_\beta)$
resolution rules.

## Koopmans’ approximation

**Concept.** So far the orbital energies $\varepsilon_i$ have been internal
bookkeeping — the diagonal of the Fock matrix in the MO basis. Koopmans'
theorem (T. Koopmans, *Physica* **1**, 104 (1934),
DOI [10.1016/S0031-8914(34)90011-2](https://doi.org/10.1016/S0031-8914(34)90011-2))
turns one of them into a measurable quantity. Ionizing a molecule means
removing one electron; the energy it costs is the ionization potential (IP).
Koopmans says the *vertical* IP — removal fast enough that the nuclei and the
other electrons do not move — is simply the negative of the highest-occupied
orbital energy:

$$\mathrm{IP} \;\approx\; -\varepsilon_{\mathrm{HOMO}}.$$

**The frozen-orbital math.** Why should a diagonal Fock element equal an
ionization energy? Take a closed-shell RHF determinant with $N$ electrons and
total energy

$$E(N) \;=\; \sum_i 2 h_{ii} \;+\; \sum_{ij} \left(2 J_{ij} - K_{ij}\right),$$

where $h_{ii}$ is the core (kinetic + nuclear-attraction) integral of orbital
$i$, and $J_{ij}$, $K_{ij}$ are the Coulomb and exchange integrals between
occupied orbitals $i$ and $j$. Now remove the electron in orbital $i$ **without
letting any other orbital change** — the frozen-orbital approximation. The
cation's energy $E_{\mathrm{frozen}}(N-1;\,\text{hole }i)$ loses exactly the
terms that involved that one electron, and the difference telescopes into a
single canonical orbital energy:

$$E(N) - E_{\mathrm{frozen}}(N-1;\,\text{hole }i)
  \;=\; h_{ii} + \sum_j \left(2 J_{ij} - K_{ij}\right)
  \;=\; \varepsilon_i.$$

That last equality is just the definition of the canonical Fock eigenvalue.
Ionizing from the HOMO therefore costs $-\varepsilon_{\mathrm{HOMO}}$, and the
same algebra gives $-\varepsilon_i$ for any occupied orbital.

**The approximation — and why it works better than it should.** The derivation
made two silent assumptions, and both introduce error:

1. **No orbital relaxation.** The remaining $N-1$ electrons *do* relax inward
   toward the extra positive charge, lowering the cation's true energy below
   $E_{\mathrm{frozen}}$. Koopmans therefore **overestimates** the IP.
2. **No electron correlation.** RHF misses correlation energy, and the neutral
   (more electrons, more correlation) loses more of it than the cation. This
   pushes the neutral up relative to the cation and **underestimates** the IP.

The two errors have opposite sign. Near the Hartree-Fock basis-set limit they
partially cancel, which is why $-\varepsilon_{\mathrm{HOMO}}$ lands within an eV
or so of experiment for many small closed-shell molecules — better than either
error term alone would suggest. In a minimal basis, basis-set incompleteness
dominates and the cancellation argument no longer holds.

**The algorithm.** Nothing new is required. A single RHF solve already returns
the sorted orbital energies; the HOMO is the last occupied one:

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10,
                  /*max_iter=*/100};
rhf.calc_energy(frame);
using Spin = cpu::scf::SlaterDeterminant::Spin;
double eps_homo = rhf.determinant().homo(Spin::alpha);    // (Hartree)
double ip_eV    = -eps_homo * 27.211386245988;            // 1 Ha = 27.211386245988 eV
```

For a component-based workflow, `cpu::scf::OrbitalInfoObserver` (bound at the
`finalize` phase of a `cpu::Evaluate` driver and sharing the SCF state via
`scf.result_handle()`) exposes `homo_eV()` / `lumo_eV()` directly.

**The property.** Running RHF single points on five closed-shell systems in two
basis sets gives the Koopmans IP $= -\varepsilon_{\mathrm{HOMO}}$
(eV column $= -\varepsilon_{\mathrm{HOMO}} \times 27.211386245988$):

| system | STO-3G $-\varepsilon_{\mathrm{HOMO}}$ (Ha) | STO-3G IP (eV) | 6-31G $-\varepsilon_{\mathrm{HOMO}}$ (Ha) | 6-31G IP (eV) | exp. IP (eV) |
|---|---|---|---|---|---|
| He  | 0.87603551 | 23.84 | 0.91412663 | 24.87 | 24.59 (vertical) |
| H₂  | 0.57797481 | 15.73 | 0.59539276 | 16.20 | 15.43 (adiabatic) |
| H₂O | 0.39123677 | 10.65 | 0.50136813 | 13.64 | 12.62 (vertical) |
| NH₃ | 0.35252132 |  9.59 | 0.41503216 | 11.29 | 10.8 (vertical) |
| CH₄ | 0.51931445 | 14.13 | 0.54404220 | 14.80 | 13.6 (vertical, Jahn-Teller) |

**Basis sensitivity.** Read the H₂O row across: the Koopmans IP moves from
**10.65 eV** in STO-3G to **13.64 eV** in 6-31G — nearly 3 eV from a basis-set
change alone (0.39123677 Ha → 0.50136813 Ha). The minimal STO-3G basis places
the HOMO far too high; adding the split-valence flexibility of 6-31G pulls it
down and *overshoots* experiment (12.62 eV). This is the error cancellation
failing in the minimal basis and then over-correcting once relaxation is still
neglected — a concrete reminder that a single Koopmans number without a basis
qualifier is meaningless.

**Adiabatic vs vertical.** Koopmans approximates the *vertical* IP: the nuclei
are frozen at the neutral geometry. Experiments often report the *adiabatic*
IP, measured to the relaxed cation minimum, which is lower. For He the two
coincide (an atom has no geometry to relax). For H₂ the tabulated 15.43 eV is
adiabatic; the vertical value is higher (~16 eV), closer to what Koopmans
targets. For CH₄ the cation is Jahn-Teller distorted, so the vertical and
adiabatic IPs differ substantially — comparison with the ~13.6 eV vertical
value can only ever be qualitative.

**Limitations.** Koopmans is a first estimate, not a converged property.
Orbital relaxation and correlation are neglected; the error cancellation is
fortuitous and fails in small bases and for core ionizations (deep orbitals
relax the most). The theorem is derived for *canonical* Hartree-Fock orbitals —
it does **not** transfer cleanly to Kohn-Sham DFT orbital energies (where
$-\varepsilon_{\mathrm{HOMO}}$ is contaminated by the exchange-correlation
derivative discontinuity) nor to open-shell / spin-unrestricted references.
The electron affinity from $-\varepsilon_{\mathrm{LUMO}}$ is a far worse
approximation still, because there the relaxation and correlation errors add
instead of cancelling. For quantitative IPs, use $\Delta$SCF (separate neutral and
cation solves) or a correlated method — but as a zero-extra-cost readout of a
number you already computed, Koopmans is hard to beat.

### Hands-on: Koopmans vs ΔSCF

Koopmans froze the orbitals; ΔSCF lets them relax. The ΔSCF ionization
potential is simply the difference of **two independently converged SCF
solutions** — the neutral and the cation — at the same (vertical) geometry:

$$\mathrm{IP}_{\Delta\mathrm{SCF}} \;=\; E_{\mathrm{SCF}}(N-1) - E_{\mathrm{SCF}}(N).$$

No new machinery is needed: the cation is configured entirely through the
constructor arguments that already exist — `charge` on any method, and the explicit
`n_alpha` / `n_beta` electron counts on `UHF` (removing one electron leaves
an open shell, so the cation is a UHF run):

```cpp
// Neutral N2 at the experimental bond length (1.0977 Å): RHF/6-31G*.
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs, /*charge=*/0, /*tol=*/1e-12};
rhf.calc_energy(frame);
double e_n2 = rhf.energy();                              // [Hartree]

// Koopmans, read straight off the converged determinant (zero extra cost) —
// or via cpu::scf::OrbitalInfoObserver::ip_koopmans_eV().
double ip_koopmans =
    -rhf.determinant().homo(cpu::scf::SlaterDeterminant::Spin::alpha)
    * 27.211386245988;                                   // [eV]

// Cation N2+: one β electron removed.
cpu::scf::UHF uhf{cpu::scf::BasisSet::Pople631Gs, /*n_alpha=*/7, /*n_beta=*/6, /*charge=*/1};   // 13 electrons: doublet
uhf.set_convergence(1e-12);
uhf.calc_energy(frame);
double ip_delta = (uhf.energy() - e_n2) * 27.211386245988;   // [eV]
```

The N₂ numbers (RHF and UHF, 6-31G* Cartesian) agree with PySCF 2.14.0 to
≤1e-3 eV ([record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uhf)):

| quantity | value (eV) | comment |
|---|---|---|
| −ε_HOMO (Koopmans) | 16.65 | frozen orbitals; HF-limit literature value ≈ 17.3 (Szabo-Ostlund §3.3) |
| ΔSCF IP | 15.69 | orbital relaxation lowers the cation |
| experiment (vertical) | 15.58 | NIST WebBook |

Two things to read out of the table. First, ΔSCF < Koopmans **always** for
the same solution — relaxation is variational, the cation energy can only go
down. Second, ΔSCF lands within ~0.1 eV of experiment here while Koopmans
overshoots by ~1 eV; part of that improvement is honest relaxation physics
and part is the correlation-error cancellation shifting between the two
recipes, so do not expect 0.1 eV routinely.

> **Warning — electron affinities.** Do **not** compute an EA from
> $-\varepsilon_{\mathrm{LUMO}}$. Koopmans' EA is a *basis-set artifact*: the
> virtual orbitals of the neutral feel the $N$-electron potential rather than
> the $(N{+}1)$-electron one, and as the basis grows the extra electron can
> spread into ever-more-diffuse functions, so $-\varepsilon_{\mathrm{LUMO}}$
> drifts toward 0 (a free electron) instead of converging to the physical
> EA. If you need an affinity, run it as ΔSCF — a separate converged anion
> (`charge = -1`, one more β or α electron) against the neutral — with a
> basis containing diffuse functions, and be suspicious even then when the
> anion is not bound (Jensen §3.4).

ΔSCF here means the *ground-state* cation/anion. Non-Aufbau occupations
(excited-state or core-hole ΔSCF) are a different tool, `UHF::delta_scf`; see
the [UHF page](methods/scf-uhf.md#delta-scf-n2).

## Results

| Quantity | Atomiverse | Reference |
|---|---:|---:|
| \(E_\mathrm{total}\) (Ha) | **−1.1167593074** | −1.1168 (Szabo & Ostlund, Table 3.7) |
| \(E_\mathrm{electronic}\) (Ha) | −1.8318636465 | — |
| \(V_\mathrm{nuc}\) (Ha) | 0.7151043391 | — |
| SCF iterations (\(\mathrm{tol}=10^{-10}\)) | 3 | — |
| \(\varepsilon_0\) (occupied) (Ha) | −0.578554 | — |
| \(\mathrm{Tr}(PS)\) | 2.000000 | 2 |

The absolute error is \(\approx 4\times 10^{-5}\) Ha — well inside the
textbook table's four-decimal rounding. The comparison of RHF energies with
PySCF is kept as a [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf).
After convergence, \(\mathrm{Tr}(PS)=N_e\) must still hold: the density
represents two electrons in a closed-shell state.

To follow the same RHF solution across a bond scan, try the
[hydrogen chains and diazene example](https://github.com/MolCrafts/Atomiverse/tree/master/examples/literature/hf-hydrogen-diazene).
It shows how fixing the two lowest orbitals after two canonical updates
changes the energy relative to relaxing all eight occupied pairs in diazene.

### Density and HOMO

Both cube writers take the same `result_handle()`. The grid coordinates and
spacing are in Bohr. The basis may use Cartesian functions (six per d shell)
or real spherical harmonics (five per d shell, as in def2-SVP). For spherical
orbitals the handle supplies a matrix $T$ with one row per Cartesian
function and one column per spatial atomic orbital. The writers use
$T P T^\mathsf{T}$ for the total density matrix and $T c_i$ for orbital
$i$. With a Cartesian basis the transform is empty. A mismatch between
these dimensions raises an error before the file is opened.

Density includes both spins and is in electrons per Bohr³. Orbital values
are in Bohr$^{-3/2}$. Choose `OrbitalSpin::Alpha` or `OrbitalSpin::Beta`
for an unrestricted determinant. The writer reverses the sign of the
entire orbital if its most negative sample exceeds the positive peak in
magnitude. This leaves the density unchanged.

Isosurfaces from the same H₂ / STO-3G RHF via `DensityCubeWriter` /
`OrbitalCubeWriter`. On a 0.3 Bohr mesh the grid-integrated density is
**1.99945** electrons (target 2.0).

```cpp
cpu::Evaluate eval;
eval.set_units("metal");
rhf.set_compute_force(false);
auto handle = rhf.result_handle(); // take it before the move
eval.on(evaluate::Phase::evaluate).add(std::move(rhf));
eval.on(evaluate::Phase::finalize)
    .add(cpu::recorder::DensityCubeWriter{handle, "h2_density.cube", 4.0, 0.30});
eval.on(evaluate::Phase::finalize)
    .add(cpu::recorder::OrbitalCubeWriter{
        handle, "h2_homo.cube", /*mo=*/0, cpu::recorder::OrbitalSpin::Alpha,
        4.0, 0.30});
eval.build();
eval.run(frame);
```

<div class="molcrafts-figure-grid" markdown>

<figure class="molcrafts-figure" id="fig-h2-density">
  <div class="molcrafts-figure__body">
    <molvis-viewer
      format="cube"
      src="../../assets/structures/h2_density.cube"
      controls="view"
      height="320px"
    ></molvis-viewer>
  </div>
  <figcaption>
    <span class="molcrafts-figure__label">Figure.</span>
    <strong>Total density</strong>
    — isosurface from <code>h2_density.cube</code>, RHF/STO-3G.
  </figcaption>
</figure>

<figure class="molcrafts-figure" id="fig-h2-homo">
  <div class="molcrafts-figure__body">
    <molvis-viewer
      format="cube"
      src="../../assets/structures/h2_homo.cube"
      controls="view"
      height="320px"
    ></molvis-viewer>
  </div>
  <figcaption>
    <span class="molcrafts-figure__label">Figure.</span>
    <strong>HOMO</strong>
    — bonding \(\sigma\) isosurface from <code>h2_homo.cube</code>.
  </figcaption>
</figure>

</div>

## Beyond closed shells

The mental shift is now complete. The iteration still has the same shape it had
in the bare loop, but every object in it has become physical: the density is an
electronic density matrix, the effective matrix is a Fock matrix, and the final
scalar is a real molecular energy. The next chapter keeps this machinery but
drops the closed-shell restriction — where RHF stops being enough and
unrestricted Hartree-Fock begins:
[Open-Shell Systems](ch03-open-shell.md).

## Questions for reflection

Why is the density spin-summed with a factor of two? Why does a converged RHF energy not prove that the exact electronic ground state was found?
