# Self-Consistency

Status tables: [Hartree–Fock roadmap](../roadmap/hartree-fock.md).

An electronic iteration can fail even when the underlying physical model is
reasonable. Oscillations and slow convergence are information about the
nonlinear solve. Understanding that information is more productive than
changing several numerical controls at once.

**Learning goals.** Read residuals, distinguish damping from DIIS, and separate
convergence, stability, and state selection.

**Before you begin.** The SCF loop in [Hartree–Fock Theory](ch02-rhf.md) and
fixed points in [Mathematical Tools](mathematical-tools.md).

## A nonlinear fixed point

SCF maps an input density into an output density. Near a fixed point,
the Jacobian of this map determines whether small errors shrink or grow.
The contraction theorem guarantees convergence only under its contraction
and domain assumptions; a generic molecular SCF map need not satisfy them.
Small gaps and competing occupations can make a density highly sensitive
to potential changes.

For real AO matrices a commutator residual is $R=FPS-SPF$. It vanishes at
the corresponding self-consistent occupied solution. A small energy change
alone does not imply a small residual, and a small residual alone does not
prove that the solution is the intended electronic minimum.

Damping combines old and new densities:
$P_{k+1}=(1-\alpha)P_{\mathrm{out}}+\alpha P_k$.
Here $\alpha$ is the retained fraction of the *old* density. Level shifting
reduces mixing into virtual orbitals during iteration, but the final
unshifted equations still need verification.

DIIS seeks coefficients whose combined residual is small, with
$\sum_i c_i=1$. Minimizing
$\sum_{ij}c_i\langle R_i,R_j\rangle c_j$ is a constrained least-squares
problem. Nearly dependent history vectors make it ill-conditioned.
Energy-based mixing can help away from stationarity, while orbital-rotation
methods use gradient and curvature information locally. None bypasses
correct electron counts, basis conditioning, or state selection.

## Practice plan

Stretch a hydrogen bond with a fixed basis and log energy, density change,
residual, and iteration count. Change one remedy at a time and compare runs
at the same final accuracy, not merely at the same iteration budget.
Continuation from a neighboring geometry is useful, but independent guesses
help reveal branch trapping.

If a run reaches its budget, report nonconvergence. Do not pass an
unconverged last iterate to a correlated calculation, Hessian, or nuclear
time step as though it were a validated reference.

## Setup fragments

The fragments may omit initialization.

> **Build flag.** Everything in this chapter lives behind `ATV_BUILD_HF`, which
> is **OFF by default**; with it off the `cpu::scf::…` sources and tests are
> not built.
>
> ```bash
> cmake -B build -DCMAKE_BUILD_TYPE=Release \
>       -DATV_BUILD_HF=ON -DBLA_VENDOR=OpenBLAS
> cmake --build build -j$(nproc)
> ```

## Why iterations fail

### Theory

Two common failure modes:

1. **Charge oscillation.** For nearly degenerate configurations \(A\) and \(B\),
   \(F[P_A]\) prefers \(B\) and \(F[P_B]\) prefers \(A\). Density flips every
   step. Small HOMO–LUMO gaps and stretched bonds favour this.
2. **Overshoot.** Updates are too large; a bare-nuclear (Hcore) first step often
   pushes charge too hard toward the nuclei.

Classical remedies:

- **Damping** \(P\leftarrow(1-\alpha)P_{\mathrm{new}}+\alpha P_{\mathrm{old}}\)
  (`set_damping`; \(\alpha\) = fraction of *old* density kept).
- **Level shift** (Saunders–Hillier): raise virtual levels by \(\lambda\). After
  convergence the engine re-diagonalises the unshifted Fock matrix.

A useful strategy to test is a physically informed initial guess, followed
by energy-based mixing away from stationarity and residual-based DIIS or
second-order orbital optimization nearby. Compare alternatives at the same
final convergence criteria rather than treating this sequence as universal.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_damping(0.5); // retain half the previous density
rhf.set_level_shift(0.2);     // Hartree; 0 disables
rhf.calc_energy(frame);
```

### Results

No single universal number: damping and shift trade stability for speed. Use
them when the residual oscillates or diverges; turn them off (or reduce them)
once the iteration is stable enough for CDIIS.

---

## Initial guesses

RHF, RKS and ROKS default to `"auto"`: MINAO where it is supported, Hcore elsewhere. UHF, UKS, ROHF and GHF default to Hcore. To inspect the energy of a MINAO start, run one
iteration with zero damping. The first energy uses the input density.
The orbitals have already advanced when the call returns.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.zeros(1))
atoms.insert("atomic_number", np.array([11], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

method = atv.scf.UHF("6-31G", n_alpha=6, n_beta=5, max_iter=1)
method.set_init_guess("minao")
alpha, beta, overlap = method.initial_density(frame, with_overlap=True)
print(np.trace((alpha + beta) @ overlap))  # about 10.99944 electrons
method.set_damping(0.0)
method.calc_energy(frame)
print(method.energy())  # about -161.78346344 Ha for neutral Na
```

By default, `alpha, beta = method.initial_density(frame)` returns two
independent arrays in native AO order. Add `with_overlap=True` to get
the metric for electron counts. Like `calc_energy`, `initial_density` reads the
geometry in the Frame’s declared units. It ignores previous densities and
leaves the Frame and any previous SCF result unchanged.

For RHF, `method.initial_density(frame)` returns one array containing the total
density. To compare the two guesses on the same geometry, use the sodium
Frame above with charge +1 (ten electrons).

```python
ion = atv.scf.RHF("def2-SVP", charge=1)
for guess in ("minao", "hcore"):
    ion.set_init_guess(guess)
    density, overlap = ion.initial_density(frame, with_overlap=True)
    print(guess, np.trace(density @ overlap))
```

Hcore fills the lowest eigenvectors of \(H C = S C \varepsilon\) with two
electrons each for RHF. UHF fills the two spin populations separately and
rotates the alpha frontier pair by 20 degrees for equal populations when
a virtual orbital is available.

Molecular RHF and UHF project occupied MINAO (ANO-RCC) orbitals onto a full-rank
Cartesian or spherical all-electron basis. Each populated UHF spin
channel starts with half the
projected density. Ghosts contribute only target orbitals. Projection can
lose norm, and changing the molecular charge leaves the neutral atomic
occupations unchanged. ECP targets, spherical targets with discarded overlap
modes and elements without auxiliary data are not supported: `"minao"` raises an
error that names the reason, and `"auto"` uses Hcore. The
orbital basis must independently cover every atom. See the
[HF roadmap](../roadmap/hartree-fock.md) for element coverage.

### Selecting an open-shell state

A chain of parallel OH radicals can converge to different determinants at
the same spin projection. Start with a fresh method and match the guess,
damping and DIIS history when comparing populations. This five-OH example
uses spherical def2-SVP and the equal-spin MINAO start of PySCF UHF with
`init_guess_breaksym = 0`. The first orbital filling sets the requested
25 alpha and 20 beta electrons.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1] * 5, dtype=np.uint32))
atoms.insert("x", np.repeat(1.5 * np.arange(5), 2))
atoms.insert("y", np.zeros(10))
atoms.insert("z", np.tile([0.0, 0.96966], 5))
frame["atoms"] = atoms

method = atv.scf.UHF("def2-SVP", 25, 20, tol=1e-12, max_iter=200)
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(6, start=1)
method.set_convergence(method.tol, residual=1e-10)
method.calc_energy(frame)
if not method.converged():
    raise RuntimeError("OH chain did not converge")
charges, spins = method.mulliken()
print(method.energy(), method.spin_square())  # about -375.933213 Ha and 8.804105
print(charges, spins)
```

### Theory

SCF is local. The guess chooses the basin and the starting distance to a
stationary point.

| Guess | Idea |
|---|---|
| Hcore | Diagonalise \(T+V_{ne}\). Always available; poorest. |
| MINAO / SAD | Projection of neutral atomic densities. |
| Extended Hückel | Empirical \(F\); one diagonalisation → orbitals (H–Ar tables). |
| SAP | Superposition of atomic potentials on the molecular grid (\(Z \le 86\)). |

Open-shell spin polarisation still needs mixing/occupation after a
spin-symmetric guess.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2SVP, /*charge=*/0, /*tol=*/1e-9};
rhf.set_init_guess(cpu::scf::InitGuess::Hueckel); // or SAP, MINAO, Hcore
rhf.calc_energy(frame);
```

### Comparing guesses

With `set_init_guess("huckel")`, each atomic orbital has a tabulated
valence ionization energy \(d_i\) with a negative sign. In the full AO basis,
\(F_{ii}=d_i\) and \(F_{ij}=0.875(d_i+d_j)S_{ij}\) for distinct orbitals
(Hoffmann, *J. Chem. Phys.* **39**, 1397, 1963). This model covers H through Ar
and angular momenta through d. A Hückel model built in an occupied atomic
orbital subspace can yield a different density.

With `set_init_guess("sap")`, the guess matrix adds the
[atomic potentials](https://doi.org/10.1063/5.0004046) to the kinetic energy.
Each potential already includes nuclear attraction. The molecular grid
integrates this matrix in blocks as \(\Phi^T \operatorname{diag}(w V) \Phi\),
where \(\Phi\) holds the AO values. The default Fine grid prunes angular
points. Use `set_grid(150, 770)` to check sensitivity to quadrature.

Both guesses require real all-electron centers. GHF requires Hcore.
The occupied orbitals supply the initial density only. The first energy
uses the physical Hamiltonian. See the [Python water example](../user-guide/python.md).

For a water calculation, start a fresh RHF object for each
guess. A compatible converged density can otherwise take priority.
Compare the initial energy with zero damping and one iteration, then
check convergence with the same thresholds and DIIS settings. Different
initial densities can lead to different stationary states.

---

## Mixing: CDIIS, EDIIS, ADIIS

### Theory

**CDIIS** (Pulay) extrapolates Fock matrices from commutator errors
\(e_i=X^\top(F_iP_iS-SP_iF_i)X\). Near SCF, convergence is nearly quadratic.
Far from SCF, large coefficients can overshoot.

**EDIIS** / **ADIIS** minimise a model on the simplex \(c_i\ge 0\),
\(\sum c_i=1\) (convex combinations). They are **far-region** tools and stall
near \(10^{-4}\) residual. Intended use: ADIIS/EDIIS first, then **permanent**
switch to CDIIS when \(\max|e|\) falls below a threshold.

### Checking the RHF residual

For RHF, `residual_tol` bounds the Frobenius norm of $e_i$ above.
Both the threshold and `diis_error` use Hartree regardless of the Frame unit style.
The read-only property `diis_error` gives the value measured at the last
accepted convergence check, before the final density update is reflected
in a new Fock matrix. Reading it before a solve or after a failed or
unconverged call raises `RuntimeError`.

For a closed-shell projector the occupied–virtual and virtual–occupied
blocks contribute equally, so $\|e_i\|_F = \sqrt{2}\,\|2 C_{\rm vir}^T F_i C_{\rm occ}\|_F$.
Use this factor when comparing to an orbital gradient at the same density.
A further diagonalization can change that density.

This example moves the second oxygen of eight parallel waters by
$10^{-4}$ Bohr along $z$. The energy should be about −599.694935923 Ha.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(52.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1] * 8, dtype=np.uint32))
atoms.insert("mass", np.tile([15.999, 1.008, 1.008], 8))
atoms.insert("x", np.repeat(4.0 * np.arange(8), 3))
atoms.insert("y", np.tile([0.0, 0.7572, -0.7572], 8))
z = np.tile([0.1173, -0.4692, -0.4692], 8)
z[3] += 1e-4 / 1.8897261245650618
atoms.insert("z", z)
frame["atoms"] = atoms

mf = atv.scf.RHF("STO-3G", charge=0, tol=1e-11, max_iter=200)
mf.set_init_guess("minao")
mf.set_diis(8, start=1)
mf.set_damping(0.0)
mf.set_level_shift(0.0)
mf.set_convergence(mf.tol, residual=1e-8)
result = mf.calc_energy(frame)
if not result.converged:
    raise RuntimeError("Water chain did not converge")
print(result.energy_ha, result.iterations, mf.diis_error)
```

### Practice

```cpp
cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/5};
uhf.set_mixer(cpu::scf::MixerKind::ADIIS_CDIIS, 1e-2);
uhf.calc_energy(frame);
```

The default is `MixerKind::CDIIS`.

### Results

Water stretched \(\times 2.6\), def2-SVP, UHF, Hcore guess (broken-symmetry
diradical target, \(\langle S^2\rangle\approx 1.97\)):

| Path | Outcome | \(E\) / Ha vs PySCF |
|---|---|---|
| Pure CDIIS | stalls / oscillates within 60 steps | — |
| ADIIS→CDIIS | converges ~38 steps | \(-75.718966\) within \(10^{-6}\) |

---

## Second-Order SCF

### Theory

Minimise energy on the orbital manifold:
\(C(\kappa)=C\,e^{\kappa}\), \(\kappa^\top=-\kappa\), with independent
parameters only in the occupied–virtual block. Newton steps use the orbital
Hessian \({}^1(A+B)\) (same operator as stability analysis). **CIAH** solves
an augmented eigenproblem with matrix-free \(\sigma\)-products (Sun). Trust
radius and energy backtracking stabilise the macro-iterations.

Cost per Newton step exceeds one CDIIS extrapolation. Staging: DIIS until
\(\max|e|\) falls below the `start` argument of `set_soscf`, then SOSCF. Implemented for RHF/UHF only
(not KS).

### Practice

```cpp
cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/5};
uhf.set_soscf(true, 0.25);
uhf.calc_energy(frame);
// uhf.soscf_iterations() — Newton macro-steps (diagnostic)
```

### Results

| System | Quantity | Engine | PySCF `mf.newton()` |
|---|---|---:|---:|
| 2.6× H₂O def2-SVP UHF + SOSCF | \(E\) / Ha | −75.71896632262 | −75.71896632262 |
| 2.6× H₂O def2-SVP UHF + SOSCF | Newton macros | ~9 | ~8 (comparable seed) |
| N₂ \(R=2.5\) Å 6-31G RHF + SOSCF | \(E\) / Ha | −108.211223079 | −108.211223079 |
| N₂ \(R=2.5\) Å 6-31G RHF + SOSCF | Newton macros | 4 | 4 |

---

## Further reading

- Jensen, *Introduction to Computational Chemistry*, SCF techniques.
- Pulay, *Chem. Phys. Lett.* **73**, 393 (1980); Kudin et al., *J. Chem. Phys.*
  **116**, 8255 (2002); Hu & Yang, *J. Chem. Phys.* **132**, 054109 (2010).
- Sun, arXiv:1610.08423 (CIAH).
- Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory*, Ch. 10.

## Questions for reflection

Why can adding more DIIS history make convergence worse? What does an orbital-stability test ask that a residual threshold does not?
