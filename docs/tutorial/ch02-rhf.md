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

**Algorithm.** Atomiverse exposes the threshold as
`RHF::lindep_threshold` (or the mean-field member) (default $\tau = 10^{-8}$ on the raw $S$
eigenvalues; PySCF ≥ 2.13 applies $10^{-6}$ by default). Each `run()` builds
the orthogonalizer once: if nothing falls below $\tau$ the solver keeps its
LAPACK `dsygvd` fast path — pre-existing results are bit-identical by
construction — and only when columns are actually dropped does
diagonalization switch to the two-step $X^\mathrm{T} F X$ path. Setting
`lindep_threshold = 0` disables filtering entirely.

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
$n_\mathrm{mo}$ from the result (`eigenvalues_alpha.size()`), not assume
$n_\mathrm{ao}$. The threshold acts on raw eigenvalues — a deliberately
simpler convention than PySCF's normalized-overlap variant — and analytic
nuclear gradients through the filtered subspace are not yet validated.

<!-- Every number quoted in this section (3.5e-12, 1.1e-10, 0.126, 2 dropped
     columns, n_mo = 4 of 6, the 1e-6 Ha PySCF agreement, and the pinned
     clean-H2 energy -1.1267339671 Ha) is regression-locked by
     tests/cpu/scf/test_scf_lindep.cpp (test_cpu_scf_lindep) and
     tests/cpu/linalg/test_eigensolve_canonical_orthogonalization.cpp
     (test_cpu_linalg_canonical_orth). Change one side only in lockstep. -->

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
until DIIS has two vectors. In Python, `rhf.damping = 0.4` sets the old
density fraction (`RHF::damping_factor` in C++). The energy uses the
incoming density, so this change first affects the second reported energy.

PySCF 2.15.1 mixes the current and previous Fock matrices before
diagonalization. With `diis_start_cycle = 5` and damping 0.4 it mixes on
zero-based cycles 1 through 3. Cycle 0 has no previous Fock. With a start
cycle of 1 the mixing window is empty. Compare converged energies for the
same state across programs. Intermediate energies and iteration counts
can differ.

**DIIS** (Pulay's Direct Inversion in the Iterative Subspace) extrapolates
the Fock matrix from its recent history, choosing the combination that
minimizes the commutator error $e = X^\mathrm{T}(FPS - SPF)X$ — zero exactly
at self-consistency. It is the default accelerator (`RHF::use_diis`)
and usually converges equilibrium molecules in 10–20 iterations.

In Python, `diis_start_cycle` counts from zero. With a start of 4 the
mixer ignores cycles 0 through 3, stores the first Fock and residual at
cycle 4 and can first extrapolate at cycle 5. `diis_space` sets the
maximum number of pairs independently. A full history replaces its oldest
pair. A depth of 1 leaves no second pair for extrapolation.

Each call to `run` starts with an empty history and reads the current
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
rhf.init_guess = "hcore"
rhf.damping = 0.0
rhf.conv_tol_grad = 1e-8
for depth, start in [(2, 1), (8, 4)]:
    rhf.diis_space = depth
    rhf.diis_start_cycle = start
    rhf.run(frame)
    print(depth, start, rhf.converged(), rhf.iterations(), rhf.energy())  # Ha
```

**Checking the density change.** In a chain of parallel waters, changes
in the total energy can become small while the orbitals still change.
Set `conv_tol_dm` to require the Frobenius norm of the change in the
spin-summed AO density to fall below a chosen limit. Zero disables this
additional check. The energy and orbital residual checks still apply.

```python
import molpy
import numpy as np
from atomiverse import scf

waters = 2
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(max(40.0, 4.0 * waters + 20.0))
frame["atoms"] = molpy.Block({
    "atomic_number": np.tile(np.array([8, 1, 1], dtype=np.uint32), waters),
    "mass": np.tile([15.999, 1.008, 1.008], waters),
    "x": np.repeat(4.0 * np.arange(waters), 3),
    "y": np.tile([0.0, 0.7572, -0.7572], waters),
    "z": np.tile([0.1173, -0.4692, -0.4692], waters),
})
rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.conv_tol_grad = 1e-6
rhf.conv_tol_dm = 1e-12
forces = rhf.forces(frame)  # eV/Å
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
print(rhf.iterations(), rhf.energy(), forces[0])  # cycles, Ha, eV/Å
```

Convergence alone does not guarantee relative accuracy for tiny force
components. In longer chains the forces along the chain nearly cancel
near the midpoint.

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
rhf.init_guess = "hcore"
rhf.conv_tol_grad = 1e-8
rhf.damping = 0.0
rhf.diis_space = 8
rhf.diis_start_cycle = 1
rhf.level_shift = 0.5  # Hartree
rhf.run(frame)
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
rhf.run(frame);                        // eV on frame.meta.get(kEnergy)
double e_ha = rhf.energy();            // total energy [Hartree]
```

Two nuclei at the equilibrium bond length, each of charge \(+1\), give two
electrons for one occupied spatial orbital under RHF. STO-3G here covers
**H–O (Z = 1–8)**; heavier nuclei throw rather than invent a basis row.

The electronic energy is the usual closed-shell trace form:

$$ E_{\mathrm{RHF}} =
\tfrac{1}{2}\mathrm{Tr}\!\left[P(H_{\mathrm{core}} + F)\right] + V_{\mathrm{nuc}}. $$

## Beside the mean field

`MeanFieldMethod` keeps the SCF. `run` writes the energy onto the Frame.
`forces` writes that energy and the nuclear forces. Correlation, continuum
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
rhf.run(frame);   // frame.meta.get(kEnergy) [eV]; rhf.energy() [Hartree]
cpu::scf::GradientResult g = rhf.forces(frame); // kAtom_fx/fy/fz [eV/Å]

cpu::scf::MP2Result mp2 = cpu::scf::MP2<cpu::scf::RHF>{rhf}.run(frame);
cpu::vib::HessianResult H =
    cpu::scf::Hessian<cpu::scf::RHF>{rhf}.run(frame); // [eV/Å²]
```

`Polarizability<RHF>::run()` does not take a Frame: call `rhf.run(frame)`
first, then read the 3×3 tensor [a.u.]. Continuum solvent is
`WithSolvent<RHF>{std::move(rhf), SolventModel::CPCM, eps}.run(frame)`.

Orbital stability and CIS/TDA read that same converged determinant. They are
not members of `RHF` (`pyscf.scf.stability.rhf_stability`,
`pyscf.tdscf.rhf.TDA`). Singlet EOM-EE-CCSD is a method of the CC object
(`pyscf.cc.ccsd.CCSD.eomee_ccsd_singlet`), not of `RHF`.

```cpp
cpu::scf::StabilityResult st = cpu::scf::Stability<cpu::scf::RHF>{rhf}.run();
cpu::scf::ExcitedStatesResult ex = cpu::scf::TDA<cpu::scf::RHF>{rhf}.run(1);
cpu::scf::EOMEECCSDResult eom =
    cpu::scf::CCSD<cpu::scf::RHF>{rhf}.eom_ee_ccsd(frame, /*n_states=*/1);
```

## Check whether a converged RHF state is stable

Stretching H₂ can make a converged RHF solution unstable to spin separation.
This example uses a bond length of 1.5 Å.

```python
import atomiverse as av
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

rhf = av.RHF("STO-3G", tol=1e-12)
rhf.run(frame)
result = av.Stability(rhf).run()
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
rhf.conv_tol_grad = 1e-11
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
`TDHF<RHF>::run`, `CISD<RHF>::run`, and `G0W0<RHF>::run` read the
determinant from a finished `run` and do not write the Frame. `run` writes
the energy. `forces` writes the energy and the nuclear forces.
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
rhf.run(frame); // frame.meta.get(kEnergy) [eV]
cpu::scf::GradientResult g = rhf.forces(frame); // kAtom_fx/fy/fz [eV/Å]

cpu::scf::ExcitedStatesResult tdhf =
    cpu::scf::TDHF<cpu::scf::RHF>{rhf}.run(1); // pyscf.tdscf.rhf.TDHF
cpu::scf::CISDResult cisd =
    cpu::scf::CISD<cpu::scf::RHF>{rhf}.run(1); // not pyscf.ci.cisd.CISD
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
`MeanFieldMethod<D>::run`, before any allocation or iteration. It checks that
$n_\alpha \ge 0$, $n_\beta \ge 0$, $n_\alpha + n_\beta = N_e$, and
$n_\alpha = n_\beta$ for a restricted spin treatment, and throws
`std::invalid_argument` otherwise. The classic trap now fails loudly: the water
cation ($\mathrm{H_2O^+}$, $N_e = 9$) run through `RHF` yields
$n_\alpha = n_\beta = 4$, the sum $8 \ne 9$ trips the guard, and no SCF
iteration ever runs.

```cpp
// H2O+, 9 electrons — integrals stay private inside the method.
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/1};
rhf.run(frame);               // throws std::invalid_argument — not silence
```

Because the guard is read-only and runs before any work, valid closed-shell
runs take exactly the same code path as the unguarded solver — the
neutral-water energy in this chapter is pinned to the pre-guard baseline at
$10^{-8}$ Ha by the regression test. (The bar is not zero: the same source
reassociates its BLAS reductions differently on x86_64 and aarch64, which
moves the last digits by ~$10^{-12}$ Ha.)

**Limitations.** The guard validates bookkeeping, not physics. A biradical
singlet passes every check and still breaks the RHF ansatz; that failure mode
needs the unrestricted treatment of
[Open-Shell Systems](ch03-open-shell.md), where the companion section "Charge and
Multiplicity Conventions" gives the full $(N_e, M) \to (n_\alpha, n_\beta)$
resolution rules.

<!-- Every number and thrown case in this section is regression-locked by
     tests/cpu/scf/test_methods_spin_resolution.cpp (test_cpu_scf_spin_resolution):
     H2O+ via RHF throws (OddElectronRhfThrows); the neutral-H2O
     baseline pin (1e-8 Ha) is NeutralH2ORhfEnergyMatchesBaseline. Change one
     side only in lockstep with the other. -->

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
rhf.run(frame);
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
approximation still, because the virtual orbitals of a neutral RHF calculation
feel the full $N$-electron potential rather than the $N$-electron one the extra
electron would see. For quantitative IPs, use $\Delta$SCF (separate neutral and
cation solves) or a correlated method — but as a zero-extra-cost readout of a
number you already computed, Koopmans is hard to beat.

<!-- Every −ε_HOMO value quoted in this section is transcribed from the pinned
     PySCF 2.13.1 (cart=True, conv_tol=1e-12) table that is the single source
     of truth in tests (Koopmans unit) / literature tables; the
     eV columns are those Ha values × 27.211386245988. The anchors in
     tests/cpu/scf/test_koopmans.cpp lock He/H2/H2O @ STO-3G + He @ 6-31G in
     the default gate. Change one side only in lockstep with the others. -->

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
rhf.run(frame);
double e_n2 = rhf.energy();                              // [Hartree]

// Koopmans, read straight off the converged determinant (zero extra cost) —
// or via cpu::scf::OrbitalInfoObserver::ip_koopmans_eV().
double ip_koopmans =
    -rhf.determinant().homo(cpu::scf::SlaterDeterminant::Spin::alpha)
    * 27.211386245988;                                   // [eV]

// Cation N2+: one α electron removed — members only, no new API.
cpu::scf::UHF uhf{cpu::scf::BasisSet::Pople631Gs, /*n_alpha=*/7, /*n_beta=*/6, /*charge=*/1};   // 13 electrons: doublet
uhf.tol = 1e-12;
uhf.run(frame);
double ip_delta = (uhf.energy() - e_n2) * 27.211386245988;   // [eV]
```

The N₂ numbers (RHF//UHF 6-31G*, cart, PySCF 2.14.0 cross-checked to
≤1e-3 eV — `n2_ionization`):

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
(excited-state or core-hole ΔSCF) are a different tool —
`SlaterDeterminant::with_occupation` — and come with their own collapse
problems (MOM); they are out of scope for this chapter.

The following numerical material is retained from the source snapshot.
It was not rerun for this editorial revision; match its input and provenance
before using it as a validation target.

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
textbook table's four-decimal rounding. SCF benchmarks pin Atomiverse RHF
energies against PySCF to \(10^{-7}\) Ha (see
[benchmark validation](https://github.com/MolCrafts/Atomiverse/blob/master/benchmarks/README.md)).
After convergence, \(\mathrm{Tr}(PS)=N_e\) must still hold: the density
represents two electrons in a closed-shell state.

### Density and HOMO

Isosurfaces from the same H₂ / STO-3G RHF via `DensityCubeWriter` /
`OrbitalCubeWriter`. On a 0.3 Bohr mesh the grid-integrated density is
**1.99945** electrons (target 2.0).

```cpp
cpu::Evaluate eval;
eval.on(evaluate::Phase::evaluate).add(std::move(rhf).with_gradient(false));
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
