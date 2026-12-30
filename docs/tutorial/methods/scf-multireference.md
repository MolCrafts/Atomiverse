# Configuration interaction and multireference methods

Single-root CASSCF accepts RHF and ROHF. The following RHF examples cover
Head–Gordon CIS(D) excitation energies, complete active-space CI
(CASCI), complete active-space SCF (CASSCF) and strongly contracted NEVPT2 on
state-specific or shared CASSCF orbitals. Each C++ class template borrows its
reference as in `cpu::scf::CISD<RHF>{rhf}.solve(n_states)` (after `rhf.calc_energy(frame)`),
`cpu::scf::CASCI<RHF>{rhf}.calc_energy(frame, ncas, nelecas)` and
[analytic CASCI forces](#analytic-casci-forces),
`cpu::scf::CASSCF<RHF>{rhf, ncas, nelecas}` —
`cpu::Driver<mc::Phase>` (`rotate → casci → gradient → check`;
[Call](#call)),
`cpu::scf::NEVPT2<RHF>{rhf}.calc_energy(frame, ncas, nelecas)`,
`cpu::scf::QDNEVPT2<RHF>{rhf, ncas, nelecas, weights}.calc_energy(frame)` and
`cpu::scf::FCI<RHF>{rhf}.calc_energy(frame)`. The active-space entries drive their own
SCF; CASCI, CASSCF and FCI share one dense determinant-CI engine.

The examples cover energies for CIS(D) on formaldehyde, the
full-valence CAS(2e,2o) family on H₂, and CASSCF(2,2) on H₂O (core and one
virtual, so the orbital step runs), all in STO-3G.

### Full CI from Python

This example computes the three lowest total energies and spin multiplicities of H₂ at 0.74 Å.

```python
import molpy
import numpy as np
import atomiverse as atv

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

rhf = atv.scf.RHF("STO-3G", charge=0, tol=1e-12)
ci = atv.scf.FCI(rhf)
ci.set_n_states(3)
result = ci.calc_energy(frame)
for energy, multiplicity in zip(result.root_energies, result.multiplicities):
    print(energy, multiplicity)  # total in Ha, 2S+1
print(result.root_energies[1] - result.e_fci)  # first excitation in Ha
print(result.e_fci, result.e_corr)  # about -1.137284 and -0.020525 Ha
print(rhf.energy(), frame.meta["energy"])  # RHF in Ha and eV
```

`atv.scf.FCI` uses the backend of its reference. For CUDA, pass a `CudaRHF`
reference or use `atv.scf.CudaFCI(cuda_rhf)` to require one explicitly.

```python
cuda_rhf = atv.scf.CudaRHF("STO-3G", tol=1e-12)
cuda_ci = atv.scf.FCI(cuda_rhf)
result = cuda_ci.calc_energy(frame)
print(result.e_fci, result.e_corr, cuda_rhf.energy())  # Hartree
```

The CI object borrows the reference and keeps it alive. Each call solves
RHF afresh at the supplied geometry and preserves the force columns.
Read the total from `FCIResult.e_fci` and the difference from RHF from `FCIResult.e_corr`. Both are read-only and
in Hartree. The Frame retains the RHF energy in the Frame's units.

For FCI and CASCI, `ci.set_n_states(3)` requests the three lowest roots
on each `calc_energy` call, including the ground state. The read-only `ci.n_states`
defaults to one. Passing `n_states=1` to `calc_energy` requests just the
ground state for that call and leaves the configured count unchanged.
The setter accepts 1 through 2,000. At calculation time the count must
also fit the determinant space. The two
read-only lists include root zero even for a single state. The scalar
fields always describe that lowest root. Equal alpha and beta populations
fix \(M_S=0\), so the spectrum includes triplets and higher integer spins.
Energies are in ascending order. When roundoff can mix nearby states,
the solver includes their partners even beyond the requested cutoff.
It resolves total spin within this group, then diagonalizes the Hamiltonian
in each spin sector. This separates singlets and quintets even though they
share the same symmetry under exchange of alpha and beta electrons.
A resolvable exchange splitting keeps the lower state first, even if it
has higher spin. Only ties at eigensolver precision are
ordered by increasing spin, before truncation to `n_states`. See the [configuration interaction roadmap](../../roadmap/post-hf.md)
for backend coverage.

FCI uses every orbital and electron of a closed-shell RHF reference.
For M spatial orbitals and a electrons of each spin, there are
`comb(M, a) ** 2` determinants. H₂ here has four. More than 14 spatial orbitals or
2,000 determinants raises `ValueError`. If RHF fails to converge,
the CPU method raises `ValueError` and the CUDA method raises `RuntimeError`. Neither
publishes a failed solve to the Frame. For a smaller active space see
CASCI below.

### CASSCF from Python

For water in STO-3G, optimize two electrons in two spatial orbitals.
Four lower orbitals stay doubly occupied and one higher orbital is external.
The optimization can rotate orbitals between these groups.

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

rhf = scf.RHF("STO-3G", tol=1e-12)
method = scf.CASSCF(rhf, ncas=2, nelecas=2)
result = method.calc_energy(frame)
print(result.e_casscf, result.e_corr)  # about -74.964277 and -0.001254 Ha
print(result.ncore, result.iterations, result.converged)
print(result.density.shape)  # (7, 7) in the original AO basis
print(frame.meta["energy"])  # optimized total in eV
forces = method.calc_forces(frame)  # fresh optimization, shape (3, 3), eV/Å
print(forces)
```

The standalone `calc_forces(frame)` call returns the negative analytic energy gradient
in eV/Å and writes the total energy and force columns in Frame units. It
requires an isolated, nonrelativistic all-electron molecule, Cartesian
RHF orbitals and one unweighted ground-state CI root. A residual above 1e-8 Ha
raises `ValueError` even with a looser orbital tolerance. Tighten it with
`set_convergence` and raise the limit with `set_max_iter` if needed. Nested evaluation remains energy-only.

Python keeps the closed-shell RHF reference alive. Each call solves RHF
again. When RHF caches Coulomb integrals, CASSCF reuses them with the
same screening threshold. Otherwise it builds the dense integral tensor.
After success, `rhf.lowdin_charge(frame)` uses the new RHF
determinant. If the run fails, Löwdin analysis remains unavailable
until the next successful solve.

The read-only result gives the total including nuclear repulsion
and its difference from RHF in Hartree. The Frame receives the optimized
total in its own units. `result.density` returns an independent NumPy copy
of the spin-summed one-particle density in the original atomic orbital
(AO) basis. It includes the doubly occupied core. With the AO overlap
matrix \(S\), `np.trace(result.density @ S)` counts electrons. Match AO
order and contraction normalization before comparing densities across codes.

The optimizer follows a stationary state from the canonical RHF orbitals.
When a small rotation reveals negative curvature, a signed orbital update
can raise the energy to reach that state. Convergence alone does not
guarantee a minimum. `result.lowest_curvature` classifies the point: it is
the lowest eigenvalue of the orbital Hessian with the CI relaxed, in
Ha/rad². A negative value is a saddle point, which also logs a warning, and
different starting orbitals can lead to a lower energy. Water with
CAS(4,4)/6-31G, for example, converges to −75.99985 Ha with a curvature of
−0.075 from the symmetric orbitals, but reaches −76.03704 Ha with +0.019 after
one hydrogen atom moves by 0.001 Å. A positive value is a local minimum, not
necessarily the global one. A size below 1e-4 does not decide the sign. `None` means that no orbital rotation changes the
energy. The value costs about twice as many orbital gradients as its eigenvalue
solve has iterations, and is computed only by the standalone `calc_energy`.
For an example with two waters, see the
[CAS(4,4) reference](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/multireference/REFERENCE.md#water-dimer-cas44).

For RHF choose a positive `ncas` and an even, nonnegative `nelecas` that fits
both the molecule and the active space. The core and active orbitals must
fit in the basis. Dense CI allows at most 14 active orbitals and 2,000
determinants. After RHF, `calc_energy(frame)` raises `ValueError` if the space exceeds
the available orbitals or either dense CI limit, before allocating orbital
optimization buffers. A full space such as H₂/STO-3G with two active electrons
and both orbitals needs just one CI pass.

The orbital gradient threshold defaults to `max(rhf.tol, 1e-8)` Ha and
the limit to 50 macroiterations. Change them with `set_convergence(1e-9)`
and `set_max_iter(80)`. Invalid dimensions or exhaustion of the macroiteration
budget raise `ValueError` and leave the Python Frame unchanged.

### Single-root CASSCF from ROHF

For OH at 0.9697 Å, ROHF gives five alpha and four beta electrons.
Leaving one doubly occupied orbital inactive gives four alpha and three
beta electrons in five active orbitals. The inactive orbital can still rotate.

```python
import atomiverse as atv
import molpy
import numpy as np

oh = molpy.Frame()
oh.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.9697]))
oh["atoms"] = atoms
oh.box = molpy.Box.cube(20.0)

ref = atv.scf.ROHF("STO-3G", n_alpha=5, n_beta=4)
ref.set_init_guess("minao")
ref.set_convergence(1e-12, 1e-8)
ref.set_diis(12, 1)
ref.set_damping(0)
mc = atv.scf.CASSCF(ref, ncas=5, nelecas=7)
mc.set_max_iter(200)
state = mc.calc_energy(oh)
print(state.e_casscf, state.ncore, state.density.shape)  # about -74.387122 Ha, 1, (6, 6)
```

Each call solves ROHF and uses its common spatial orbitals in closed,
open, then virtual order. With `delta = ref.n_alpha - ref.n_beta`,
`nelecas - delta` must be even and nonnegative. Half that difference
is the active beta count. The remaining active electrons are alpha.
Each count must fit both the reference population and `ncas`.
The determinant count is the product of the two spin string counts,
`comb(ncas, alpha) * comb(ncas, beta)`. The same dense CI limits apply.

At each rotation the lowest CI root has fixed spin projection
`delta / 2`. Its total spin can vary. When `delta > 0`, the convergence threshold bounds
`orbital_gradient_norm`, the Euclidean norm of the independent entries
of the antisymmetric generalized Fock matrix, in Hartree.
When `n_alpha == n_beta`, ROHF uses the same convergence test as unweighted
RHF, the maximum absolute orbital derivative \(2\max_{pq}|F_{pq}-F_{qp}|\).
The result still reports the packed norm in `orbital_gradient_norm`.
`e_corr` is relative to ROHF. The spin-summed density includes the core.
For a degenerate state such as OH the transverse density axes may rotate
without changing the energy. Displacing orbitals can switch components,
so `lowest_curvature` is `None`. Weights and `calc_forces` require RHF.

### State-averaged CASSCF

Use the same water Frame and RHF object from the Python example above to
optimize one set of orbitals for two states.

```python
sa = scf.CASSCF(rhf, 2, 2, weights=[0.75, 0.25])
ensemble = sa.calc_energy(frame)
print(ensemble.root_energies)  # total energies in Hartree, lowest first
print(ensemble.e_casscf, ensemble.orbital_gradient_norm)
```

The C++ overload is `CASSCF{rhf, 2, 2, std::vector<double>{0.75, 0.25}}`.
The length of the weight list selects the lowest roots with equal alpha and
beta electron counts. These can include different total spins. Roots are
ordered by energy at each orbital step, without tracking state character
through crossings. Within a numerical tie, the solver aligns CI vectors with
the last accepted vectors. If the selected roots split a degenerate group,
individual state densities can depend on the initial orbitals. Supply one finite nonnegative weight per root, summing
to one within 1e-12. Zero weights and a single weight of one are valid.
The number of roots cannot exceed the number of active determinants.

The objective is \(\bar E=\sum_r w_r E_r\). The same weights combine
the individual density matrices. `e_casscf` and the Frame energy report
the weighted total in Hartree and Frame units respectively. `e_corr` is
the weighted total minus RHF in Hartree. `density` includes the common core.
With weights the defaults are 500 macroiterations and a tolerance of 1e-8 Ha.
When there are nonredundant orbital rotations, convergence also requires
an energy change below 1e-12 Ha and a density change below three times
the orbital tolerance.
The optimizer retries uphill steps with a smaller rotation. Omitting
`weights` keeps the single-state algorithm and its original defaults.

### Call

`cpu::scf::CASSCF<RHF>` is `cpu::Driver<mc::Phase>`, the same preset shape as
`cpu::md::MD`. The constructor mounts `rotate`, `casci`, `gradient`, and
`check` with `on(phase).add`. `OrbitalGradientConverged` requires
`ConvergenceMetrics::residual` to be below `tol()` in Hartree.

- Without `weights`, the residual is the largest absolute orbital gradient
  component, \(\max_{pq}|g_{pq}|\), where \(g_{pq}=2(F_{pq}-F_{qp})\).
- With `weights`, the residual is `orbital_gradient_norm`, the Euclidean norm
  of the packed antisymmetric generalized Fock matrix \(F-F^T\). Each
  nonredundant orbital pair contributes once.

`ncas`, `nelecas` and `weights` are fixed at construction.
For active spaces with multiple electrons of the same spin, the orbital
gradient includes both orderings of each electron pair in the two-electron
density matrix. This affects CASSCF orbital optimization and the NEVPT2
reference energy.

Until `set_convergence(tol)` is called, the tolerance follows the reference
as the larger of its tolerance and 1e-8 Ha. The reference is not owned
and must outlive the CASSCF object.
Closed-shell RHF only. The standalone `calc_forces(Frame&)` returns a `GradientResult`.

Frame in is positions [Å] and species in `kAtom_atomic_number`. `calc_energy(Frame&)` drives
the reference SCF, then overwrites `kEnergy` with the correlated total [eV].
Hartree stays on `CASSCFResult` (`e_casscf`, `e_corr`), as does `lowest_curvature`. `calc_energy(const Frame&)`
writes nothing. `provides_energy()` and `requires_full_frame()` are true;
`provides_force()` is false, so `kAtom_f*` are not written. An outer driver
that mounts CASSCF with `on(phase).add` accumulates `kEnergy` and refuses a
force request.

```cpp
cpu::Frame frame(2);  // positions [Å], species in kAtom_atomic_number
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-12};
cpu::scf::CASSCF<cpu::scf::RHF> cas{rhf, /*ncas=*/2, /*nelecas=*/2};
// orbital gradient below 1e-8 Hartree, at most 50 macroiterations
const cpu::scf::CASSCFResult energy = cas.calc_energy(frame); // overwrite kEnergy [eV]
double e_ev = frame.meta.get(kEnergy);                 // correlated total [eV]
double e_ha = energy.e_casscf;                         // Hartree
bool ok = cas.converged();                             // Criterion verdict
```

Record of the comparison with the reference program: [`regressions/scf/multireference/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/multireference).

## Common setup

### Active-space conventions

Spatial MOs are partitioned into a doubly occupied inactive core, an active
space of `ncas` orbitals holding `nelecas` electrons, and external virtuals.
The active-space CI is dense (full determinant basis, same Slater–Condon /
FCI kernel as `FCI<RHF>`, with a frozen-core energy shift). RHF gives equal active α and β counts.
Single-root CASSCF also accepts ROHF. UHF and spinor references are excluded. Results are in Hartree.

The H₂ sections use H(0,0,0), H(0,0,0.74) Å (Z=1;
`Box::cubic(20)`), 2 AO, full-valence CAS(2e,2o) with `ncore=0`. On this
system CASCI, CASSCF, NEVPT2, FCI and CCSD all coincide to \(\sim 10^{-14}\) Ha
in the basis:

```cpp
cpu::Frame frame(2);   // H(0,0,0), H(0,0,0.74) Å; Z=1; Box::cubic(20)
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(100);

const cpu::scf::CASSCFResult cas =
    cpu::scf::CASSCF<cpu::scf::RHF>{rhf, /*ncas=*/2, /*nelecas=*/2}.calc_energy(frame);
// cas.e_casscf, cas.e_corr [Ha]; cas.ncas, cas.nelecas, cas.ncore
// cas.iterations, cas.converged; rhf.energy() = E_RHF [Ha]
```

Atomiverse needs a CPU build with `-DATV_BUILD_HF=ON`.

### Oracle

PySCF 2.14.0; see [External References](../appendix-pyscf-oracle.md). Common settings: STO-3G with
`cart=True` (engine-neutral), RHF `conv_tol=1e-12`. Shared H₂ pins:
\(E_{\mathrm{RHF}}\) = −1.116759307396426 Ha and
the full-valence total −1.137283834488502 Ha.

The performance tables give medians on one thread with
\(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\). Startup dominates the H₂ timings, so
they do not predict the cost of a large active space.

### Shared limitations

- **Restricted references**. CASCI, NEVPT2, CASSCF state averages and
  single-root forces require RHF. CASSCF returns the AO one-particle
  density for RHF and ROHF. The two-particle density stays internal.
- **Dense FCI** active-space kernel only — exponential in active size; no
  RAS/GAS or DMRG. For an adaptive product of spin strings in the full
  canonical orbital basis, use `SelectedCI{rhf}.calc_energy(frame)`. Its variational
  energy excludes perturbative corrections.
- Canonical MO integrals; no DF/CD/local CAS.
- No CASPT2, PC-NEVPT2 or NEVPT2 gradients.
- Backends: [post-HF roadmap](../../roadmap/post-hf.md).

### References

- B. O. Roos, *The Complete Active Space Self-Consistent Field Method and
  its Applications in Electronic Structure Calculations*, Adv. Chem. Phys.
  **69**, 399 (1987). DOI
  [10.1002/9780470142943.ch7](https://doi.org/10.1002/9780470142943.ch7)

## Variational selected CI {#selected-ci}

Use `SelectedCI` for one ground state from a real, closed-shell molecular
RHF reference with explicit Coulomb integrals. Each call runs RHF afresh,
then selects alpha and beta occupation strings in the canonical orbital
basis. The total includes nuclear repulsion and any reference dispersion.
There is no perturbative correction.

```python
import molpy
import numpy as np
from atomiverse.scf import RHF, SelectedCI

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))  # angstrom
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

rhf = RHF("STO-3G", tol=1e-12)
ci = SelectedCI(rhf)
ci.set_selection(select_cutoff=1e-3, ci_coeff_cutoff=1e-4)  # the defaults
state = ci.calc_energy(frame)
print(state.e_tot, state.e_corr, state.residual)  # Hartree
print(state.alpha, state.beta, state.coefficients)
print(frame.meta["energy"])  # eV with electronic units
```

For this geometry the total is about −1.1372838345 Ha.
`e_corr` is the total minus `rhf.energy()`. The array properties return
independent copies. Entry `coefficients[i, j]` multiplies the determinant
with masks `alpha[i]` and `beta[j]`. Bit zero represents the lowest MO.

Selection compares weighted integrals to `select_cutoff` in Hartree.
Pruning compares the row or column norm to `ci_coeff_cutoff`. Lowering
both can enlarge the space. The limit is 56 spatial orbitals and
`set_max_strings(n)` per spin (default 512, range 1–4096). Increasing this
capacity costs quadratic storage. Exceeding it raises an error.

The adaptive tolerance starts at 3e-4 Ha and decays by a factor 0.3
(`set_start_tolerance`). The final Davidson solve uses 1e-12 Ha
(`set_convergence`), with a residual target of its square root. Each solve
uses up to 12 basis vectors and a denominator shift of 0.001 Ha
(`set_davidson`), and at most 100 iterations (`set_max_iter`). Inspect
`macrocycles`, `matvecs` and `workspace_bytes` to track the work.

## cisd-h2co-sto3g — CIS(D), H₂CO / STO-3G {#cisd-h2co-sto3g}

CIS (RHF-TDA) is \(O(N^4)\) but misses dynamical correlation in the excited
state. Head–Gordon CIS(D) adds a second-order doubles correction \(U+V\) on
each closed-shell CIS root (Head–Gordon et al., *Chem. Phys. Lett.* **219**, 21
(1994)). `CISD<RHF>` returns `CISDResult` with `cis_energy_ev`,
`doubles_correction_ev` and `energy_ev` (CIS + correction) per root [eV]:

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(200);
rhf.calc_energy(frame);   // C(0,0,0), O(0,0,1.21), H(0,±0.943,−0.587) Å; Box::cubic(30)
const cpu::scf::CISDResult cisd = cpu::scf::CISD<cpu::scf::RHF>{rhf}.solve(/*n_states=*/1);
```

### Oracle

PySCF has no built-in CIS(D); PySCF supplies RHF + TDA amplitudes and
integrals, and the pin is the same spin-orbital Head–Gordon \(U+V\) formula
evaluated on that reference (not experiment).

| Quantity | Pin | Tol |
| -------- | --: | --- |
| CIS S₁ | 4.278299 eV | 1e-4 eV |
| **CIS(D) S₁** | **4.544577 eV** | **1e-4 eV** |

Strict ADC(2) S1 on the same geometry/basis is 4.535 eV
([adc2-h2co-sto3g](scf-adc.md#adc2-h2co-sto3g)).

### Performance

| PySCF calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r\) |
| ---- | ---------------------: | -------------------: | ----: |
| `tda` (CIS) | 0.89 s | 0.22 s | **0.24** |

The ATV time includes the CIS(D) correction; the PySCF time is TDA only.

## casscf-h2-sto3g — CASSCF, H₂ / STO-3G {#casscf-h2-sto3g}

CASSCF optimizes the orbitals as well as the active-space CI coefficients
(unlike CASCI, which freezes them at RHF):

\[
\lvert\Psi_{\mathrm{CAS}}\rangle
  = \sum_{I \in \mathrm{CAS}} c_I \lvert\Phi_I(\mathbf{C})\rangle,\qquad
E_{\mathrm{CASSCF}}
  = \min_{\mathbf{c},\mathbf{C}}
  \frac{\mathbf{c}^\dagger H(\mathbf{C})\,\mathbf{c}}
       {\mathbf{c}^\dagger\mathbf{c}},
\quad
E_{\mathrm{corr}} = E_{\mathrm{CASSCF}} - E_{\mathrm{RHF}}.
\]

CI coefficients \(\mathbf{c}\) come from the dense active-space FCI kernel;
orbital coefficients \(\mathbf{C}\) are updated by a bounded quasi-Newton
macro-loop on the orbital gradient built from spin-summed 1- and 2-RDMs until
the generalized Fock is symmetric to tolerance (Roos 1987). The macro iteration is `cpu::Driver<mc::Phase>` (`rotate →
casci → gradient → check`); `OrbitalGradientConverged` decides.
The first step checks for negative core–active curvature even when symmetry
zeros a gradient component. Inverse BFGS retries uphill trials at half
the rotation. Every trial counts against `max_iter()`. When a rotation
of norm at most 0.02 rad resolves negative curvature, the optimizer
switches to symmetric rank-one updates. These allow uphill steps and
limit each rotation component to 0.02 rad. Different starting orbitals
can lead to different stationary states.

`CASSCF{rhf, ncas, nelecas}.calc_energy(frame)` overwrites `kEnergy` [eV] and returns
`CASSCFResult{e_casscf, e_corr, ncas, nelecas, ncore, iterations, converged, density}`
with energies in Hartree (`casscf.h`, `post_hf.h`; implementation `src/cpu/scf/casscf.cpp`). Reference:
`pyscf.mcscf.CASSCF(mf, ncas=2, nelecas=2)`, `conv_tol=1e-12`.

On full-valence CAS(2,2) there are no non-redundant orbital rotations
(`ncas = n_mo`), so CASSCF equals CASCI / FCI to \(\sim 10^{-14}\) Ha and one
CI-only macro pass reports `converged`.

### Pins

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CASSCF) | **−0.020524527092077 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CASSCF) | **−1.137283834488502 Ha** | **\(10^{-6}\) Ha** | |
| Bookkeeping | `ncas=2`, `nelecas=2`, `ncore=0`, `converged` | exact | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |
| CASSCF ≡ CASCI | \(\lvert E_{\mathrm{CASSCF}} - E_{\mathrm{CASCI}}\rvert\) | \(10^{-10}\) Ha | Full-valence identity |

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `casscf` (H₂/STO-3G) | 0.2112 | 0.0092 | **0.0435** |

## casscf-h2o-sto3g — CASSCF, H₂O / STO-3G {#casscf-h2o-sto3g}

Same method as [casscf-h2-sto3g](#casscf-h2-sto3g), on water. STO-3G has 7
MOs and RHF has 5 occupied spatial orbitals, so CAS(2,2) freezes `ncore = 4`
and leaves `nvirt = 1`. Core–active, active–virtual and core–virtual pairs
are non-redundant: the macro iteration applies an orbital step, and the
CASSCF energy lies below CASCI on the RHF orbitals. `iterations >= 2`.

Reference: `pyscf.mcscf.CASSCF(mf, ncas=2, nelecas=2)`, `conv_tol=1e-12`; the
geometry is that of the [Python example](#casscf-from-python).

### Pins

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −74.96302313846292 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CASSCF) | **−0.0012536321488170188 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CASSCF) | **−74.96427677061173 Ha** | **\(10^{-6}\) Ha** | |
| Bookkeeping | `ncas=2`, `nelecas=2`, `ncore=4`, `iterations >= 2`, `converged` | exact | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |
| Frame | `kEnergy` [eV] equals \(E_{\mathrm{tot}}\times\) Ha→eV | \(10^{-8}\) eV | `calc_energy(Frame&)` overwrite |

## nevpt2-h2-sto3g — SC-NEVPT2, H₂ / STO-3G {#nevpt2-h2-sto3g}

`NEVPT2<RHF>::calc_energy` drives RHF → state-specific CASSCF → strongly contracted
NEVPT2 (Angeli et al. 2001, 2002): second-order *n*-electron valence
perturbation theory with a Dyall zeroth-order Hamiltonian on
\(\lvert\Psi^{(0)}\rangle = \lvert\Psi_{\mathrm{CAS}}\rangle\), with core
\(i,j\), active \(t,u\) and external \(r,s\) indices. Each of the eight
excitation classes (Sr, Si, Sij, Srs, Sir, Sijr, Srsi, Sijrs) contributes one
contracted function per class label:

\[
E_{\mathrm{corr}}^{\mathrm{SC\text{-}NEVPT2}}
  = \sum_{\mu}
  \frac{
    \lvert\langle\Psi^{(0)}\lvert H \rvert \Psi_{\mu}^{(1)}\rangle\rvert^{2}
  }{
    E^{(0)} - E_{\mu}^{(0)}
  },
\qquad
E_{\mathrm{NEVPT2}}
  = E_{\mathrm{CASSCF}} + E_{\mathrm{corr}}^{\mathrm{SC\text{-}NEVPT2}}.
\]

`e_corr` is the PT2 correction **vs CASSCF** (PySCF `mrpt.NEVPT.e_corr`), not
vs HF. Result: `NEVPT2Result{e_nevpt2, e_corr, e_casscf, ncas, nelecas,
ncore, nvirt, converged}` (`nevpt2.h`; private pack `internal/nevpt2_pack.h`;
class contributions in `src/cpu/scf/internal/nevpt2_contractions.cpp`). Reference:
`pyscf.mrpt.NEVPT(mc).kernel()` (SC default) on
`pyscf.mcscf.CASSCF(mf, ncas=2, nelecas=2)`, `conv_tol=1e-12`. For several
interacting roots, see [QD-NEVPT2](#qd-nevpt2).

Strong contraction assigns a separate energy denominator to each spatial
occupation pattern. Rotating degenerate core or virtual orbitals can therefore
change the correction even when the CASSCF energy is unchanged. Within each
block, Atomiverse resolves levels spanning at most \(10^{-10}\) Ha in atomic
orbital (AO) order. For comparisons use the same AO ordering and convention
in both programs. The PySCF participant in [`benchmarks/scf/hf.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/scf/hf.py) applies
this convention after canonicalization. A default PySCF calculation can pick
different axes for a linear molecule.

### Water with a nonempty external space

Choose two active orbitals and two active electrons. Four doubly occupied
orbitals remain below the active space and one virtual orbital above it.
The PT2 correction is about −0.032717 Ha.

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
rhf = scf.RHF("STO-3G", tol=1e-12)
result = scf.NEVPT2(rhf).calc_energy(frame, ncas=2, nelecas=2)
print(result.ncore, result.nvirt)
print(result.e_casscf, result.e_corr, result.e_nevpt2)
```

Each call starts a fresh RHF calculation. Read all three energies in Hartree
from the result. The Frame retains the RHF energy in its run units (eV here).
Subtract `rhf.energy()` from `result.e_nevpt2` for the total correlation.

Use an even active electron count. The initial active block starts after
`N_electrons / 2 - nelecas / 2` core orbitals. Orbital optimization can reach
different stationary states for different starting orbitals. The method
allows 50 macroiterations. It requires an energy change below `rhf.tol` Ha,
an orbital gradient norm below `max(rhf.tol, 1e-10)` Ha and an active density
change below three times that numerical gradient tolerance. A full CAS
needs only one CI solve. Failure to converge raises an exception. Dense CI limits each required
spin sector to 2000 determinants and the active space to 14 orbitals.
Determinant strings allow up to 64 spatial orbitals in total.

### Full-valence identity

With CAS(2e,2o) on H₂/STO-3G there are no core or virtual orbitals outside the
CAS:

\[
n_{\mathrm{core}} = 0,\quad n_{\mathrm{cas}} = 2,\quad n_{\mathrm{virt}} = 0.
\]

Every SC class needs at least one core or external index, so each class
contribution is zero by construction: \(E_{\mathrm{corr}} = 0\) and
\(E_{\mathrm{NEVPT2}} = E_{\mathrm{CASSCF}} = E_{\mathrm{FCI}}\). The water
example above has nonzero class contributions.

### Pins

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{CASSCF}}\) | −1.137283834488502 Ha | \(10^{-6}\) Ha | Zeroth-order reference |
| \(E_{\mathrm{corr}}\) (SC-NEVPT2 PT2) | **0.0** Ha | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (NEVPT2) | **−1.137283834488502 Ha** | **\(10^{-6}\) Ha** | |
| Bookkeeping | `ncas=2`, `nelecas=2`, `ncore=0`, `nvirt=0`, `converged` | exact | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{CASSCF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |
| NEVPT2 ≡ CASSCF | \(\lvert E_{\mathrm{NEVPT2}} - E_{\mathrm{CASSCF}}\rvert\) | \(10^{-10}\) Ha | Full-valence identity |

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `nevpt2` (H₂/STO-3G) | 0.1725 | 0.0125 | **0.0723** |

The PT2 correction is identically zero here.

### References

- C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu,
  *Introduction of n-electron valence states for multireference perturbation
  theory*, J. Chem. Phys. **114**, 10252 (2001). DOI
  [10.1063/1.1361246](https://doi.org/10.1063/1.1361246)
- C. Angeli, R. Cimiraglia, J.-P. Malrieu, *n-electron valence state
  perturbation theory: A spinless formulation and an efficient implementation
  of the strongly contracted and of the partially contracted variants*,
  J. Chem. Phys. **117**, 9138 (2002). DOI
  [10.1063/1.1515317](https://doi.org/10.1063/1.1515317)

## QD-NEVPT2 near the LiH avoided crossing {#qd-nevpt2}

Use Hermitian quasi-degenerate NEVPT2 to mix close CASSCF roots through
their shared external configurations (Angeli, Borini, Cestari and
Cimiraglia, *J. Chem. Phys.* **121**, 4043, 2004). In LiH at 2.78 Å the
lowest three \(M_S=0\) roots are a singlet, a triplet and a singlet.
A zero weight locates the intervening triplet and keeps it out of the
two-state model. Check the spin ordering when changing the geometry.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([3, 1], dtype=np.uint32))
atoms.insert("mass", np.array([6.94, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 2.78]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = atv.scf.RHF("STO-3G", tol=1e-12)
method = atv.scf.QDNEVPT2(rhf, ncas=2, nelecas=2, weights=[0.5, 0.0, 0.5])
print(method.ncas, method.nelecas, method.weights)
result = method.calc_energy(frame)
print(result.root_energies)
print(result.energies, abs(result.effective_hamiltonian[0, 1]))
```

All three result fields use Hartree and include nuclear repulsion in
the totals. The selected CAS roots retain their original order. The
mixed energies are sorted, approximately −7.77711405 and −7.70468147 Ha
here. The coupling magnitude is 0.00059632 Ha. Changing a CI vector's
sign reverses its off-diagonal couplings and preserves the spectrum.
The Frame retains the RHF energy in run units.

Use a closed-shell RHF reference and an even active electron count.
Nonnegative weights summing to one determine the common orbitals and
ensemble Fock matrix. Each positive weight selects one model root,
without scaling its perturbative contribution. The read-only properties
`ncas`, `nelecas` and `weights` retain the construction arguments, including
zeros in `weights` so you can identify the original roots. Use `[1.0]` for the
state-specific limit. The orbital gradient tolerance is \(10^{-10}\) Ha
with at most 200 macroiterations. The determinant representation allows
64 spatial orbitals in total, up to 14 active orbitals and at most 2,000
determinants in each required CI sector. For half-filled closed-shell
spaces, CAS(6,6) fits with 400 determinants. CAS(8,8) exceeds the limit
with 4,900 determinants. This method gives energies only.

### Effective Hamiltonian

Diagonalize the ensemble Fock matrix separately in the inactive and
virtual spaces, retaining the common active orbitals. For a spatial
hole and particle pattern \(p\), project \(X_{pI}=P_p H C_I\) and sum
over spin assignments before computing the quotient. With
\(G_{pIJ}=\langle X_{pI}|X_{pJ}\rangle\), the orbital energy shift
\(s_p=\sum_r\epsilon_r-\sum_i\epsilon_i\) and the core-dressed
active Hamiltonian \(H_a\), define

\[
 b_{pI}=\left(s_p+
 \frac{\langle X_{pI}|H_a+E_{\rm core}-E_I|X_{pI}\rangle}
 {G_{pII}}\right)^{-1},\qquad
 H^{\rm eff}_{IJ}=E_I\delta_{IJ}
 -\tfrac12\sum_p G_{pIJ}(b_{pI}+b_{pJ}).
\]

Here \(E_{\rm core}\) includes nuclear repulsion. Set \(b_{pI}=0\)
for \(G_{pII}\le 10^{-14}\). The two-hole, two-particle class leaves the
active vector unchanged and shifts every diagonal equally. The other
classes share integrals and Slater–Condon elements across roots. For
\(R\) model roots and sector dimension \(D\), applying the dense sector
Hamiltonian costs \(O(RD^2)\) per pattern and the overlaps cost
\(O(R^2D)\). Classes with three external indices reuse the projected
one-electron creation or annihilation matrices across patterns.

## casci-h2-sto3g — CASCI, H₂ / STO-3G {#casci-h2-sto3g}

For H₂ the two active spatial orbitals span the whole STO-3G basis.
Run a fresh RHF calculation and keep its orbitals fixed during CI.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
rhf = atv.scf.RHF("STO-3G", max_iter=200)
rhf.set_convergence(1e-12, residual=1e-10)
ci = atv.scf.CASCI(rhf)
ci.set_n_states(3)
result = ci.calc_energy(frame, ncas=2, nelecas=2)
print(result.root_energies, result.multiplicities)
print(result.e_cas, result.e_casci, result.e_corr, result.ncore)
```

Each `root_energies` value is a total in Hartree with the same nuclear and
frozen-core contribution. The `multiplicities` list follows the same order.
As for FCI, `n_states` defaults to one and cannot exceed
`comb(ncas, nelecas // 2) ** 2`. The scalar energies refer to root zero. Subtract nuclear repulsion and the
frozen-core energy from the total `e_casci` to obtain the active energy
`e_cas`. Subtract the RHF total instead to obtain `e_corr`.
The Frame retains the RHF energy in its own units (eV here).
For N electrons, the lowest `ncore = (N - nelecas) // 2` orbitals stay
doubly occupied. Choose an even `nelecas` from zero through N that fits
the next `ncas` orbitals. The window must fit the RHF basis. Dense CI
allows 1 to 14 active orbitals and at most 2000 determinants.

CASCI expands all determinants with `nelecas` active electrons in the active
orbitals, with orbitals frozen at RHF (no orbital optimization):

\[
\lvert\Psi_{\mathrm{CASCI}}\rangle
  = \sum_{I \in \mathrm{CAS}} c_I \lvert\Phi_I\rangle,\qquad
E_{\mathrm{CASCI}} = \min_{\mathbf{c}}
  \frac{\mathbf{c}^\dagger H \mathbf{c}}{\mathbf{c}^\dagger\mathbf{c}},
\quad
E_{\mathrm{corr}} = E_{\mathrm{CASCI}} - E_{\mathrm{RHF}}.
\]

`CASCI<RHF>{rhf}.calc_energy(frame, ncas, nelecas)` returns `CASCIResult{e_casci,
e_corr, ncas, nelecas, ncore, e_cas, root_energies, multiplicities}` (`casci.h`; private pack
`internal/casci_pack.h`; kernel `src/cpu/scf/fci.cpp`). Reference:
`pyscf.mcscf.CASCI(mf, ncas=2, nelecas=2)` on the same RHF orbitals.

With exact integrals, H₂/STO-3G `CASCI<RHF>(2,2)` spans the full space and equals `FCI<RHF>`.

### Density fitting for CASCI

Choose the fit on the RHF reference. The following example reuses the H₂
Frame and CI object above. The first call fits both Coulomb and exchange
during RHF. The second uses exact exchange during RHF.

```python
rhf.set_density_fitting("JK", aux_basis="def2-universal-jkfit")
fitted = ci.calc_energy(frame, ncas=2, nelecas=2)
print(fitted.root_energies, fitted.multiplicities)
rhf.set_density_fitting("J")
print(ci.calc_energy(frame, ncas=2, nelecas=2).e_corr)
rhf.set_density_fitting("none")  # Restore exact RHF and CASCI.
```

In either fitted mode, CASCI uses the reference's Coulomb-metric fit for
**both** Coulomb and exchange. It projects the factors onto the doubly
occupied core and the active window, then forms the active two-electron
integrals as dot products of fitted orbital pairs. There is no second fit
or orbital optimization. This saves the four-index AO transformation.
The active-space size and dense CI limits above still apply.

With `"J"`, the reference and CI use different exchange approximations.
The reported `e_corr` therefore includes that difference, even for a
single determinant. A missing auxiliary basis for any element raises
an error. The [roadmap](../../roadmap/post-hf.md) lists backend coverage.

### Analytic CASCI forces

Use the same method and Frame from the example above. The root count set by
`ci.set_n_states(3)` applies only to `calc_energy`. Forces always refer to
the ground state and leave the configured count unchanged.

```python
forces = ci.calc_forces(frame, ncas=2, nelecas=2)
print(frame.meta["energy"])  # CASCI total in eV for this Frame
print(forces)  # shape (2, 3), eV/Å
```

Each call converges RHF at the current geometry and solves the ground-state CI
once. The returned array always uses eV/Å. The Frame receives the correlated
total in both `energy` and `energy_electronic` and the `fx`, `fy`, `fz` columns
in its own units. For a displaced energy,
use `ci.calc_energy(frame, 2, 2).e_casci` in Hartree.

The CI coefficients are stationary. The canonical RHF orbitals still change
with nuclear position. Let \(I\) be the generalized Fock matrix, \(C_o,C_v\)
the occupied and virtual RHF coefficients, and \(G(D)=J(D)-K(D)/2\).
For occupied core–active and virtual active–external pairs in both orders,
set \(Z_{pq}=I_{pq}/(\epsilon_q-\epsilon_p)\), with other entries initially
zero. Write \(R=C(Z+Z^T)C^T\). Solve one coupled-perturbed RHF equation
for the virtual–occupied block, with \(R\) including that unknown block,

\[
(\epsilon_a-\epsilon_i) Z_{ai}
+2[C_v^T G(R) C_o]_{ai}=I_{ia}-I_{ai}.
\]

For nuclear coordinate \(x\), the gradient includes
\(\mathrm{Tr}[(D+R)h^x]-\mathrm{Tr}[W S^x]\) and
\(\mathrm{Tr}[R G^x(2C_oC_o^T)]\) alongside the CI two-electron and
nuclear derivatives. Here \(D\) is the unrelaxed CASCI density and \(W\)
the energy-weighted density including orbital response. The force is the
negative gradient. The H₂ example spans the full space, so the response
vanishes. Water in CAS(2,2) has four core and one external orbital and
requires the response.

Use isolated, all-electron, nonrelativistic Cartesian RHF with exact Coulomb
and exchange, integer Aufbau occupations and a stable singlet response.
Embedding, solvent, external fields, dispersion, ghost atoms, periodicity,
propagated orbitals and state averaging are unsupported. Degeneracy across
the active boundaries or a closed RHF gap (within \(10^{-12}\) Ha) raises
an error. The CI and orbital response residuals must each be at most
\(10^{-10}\) Ha.

### Pins

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CASCI) | **−0.020524527092077 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CASCI) | **−1.137283834488502 Ha** | **\(10^{-6}\) Ha** | |
| Bookkeeping | `ncas=2`, `nelecas=2`, `ncore=0` | exact | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `casci` (H₂/STO-3G) | 0.1427 | 0.0109 | **0.076** |

## One-shot density matrix embedding {#dmet}

For both `DMET` and `HubbardDMET`, assign each fragment a distinct power
of two from $1$ through $2^{30}$ and set `atoms.group_mask` on every atom
in that fragment to this value. The Frame accepts bits 0 through 30 even
when the input array uses `uint64`. This allows at most 31 fragments per
system, independently of the CI limits per fragment. All basis functions
on an atom belong to its fragment. Atoms can occur in any order.

The following example compares two one-atom fragments in a molecule and
in a half-filled Hubbard dimer. Both calls write the total energy to the
Frame in its own units. The returned values are in Hartree.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.4 / 1.8897261245650618]))
atoms.insert("group_mask", np.array([1, 4], dtype=np.uint64))
frame["atoms"] = atoms

molecule = atv.scf.DMET(atv.scf.RHF("STO-3G", tol=1e-12))
result = molecule.calc_energy(frame)
print(result.e_tot, result.bath_counts)  # about -1.137276 and [1, 1]
print(result.fragment_ids, result.fragment_energies, result.core_counts)

bonds = molpy.Block()
bonds.insert("atomi", np.array([0], dtype=np.uint32))
bonds.insert("atomj", np.array([1], dtype=np.uint32))
bonds.insert("type_id", np.array([0], dtype=np.uint32))
frame["bonds"] = bonds
sites = atv.scf.HubbardDMET(t=1.0, u=4.0)
result = sites.calc_energy(frame)
print(result.e_tot, result.max_residual)  # 2 - 2 sqrt(2), residual in Ha
```

Supply at least one atom. The molecular calculation converges isolated,
full-rank, all-electron RHF with exact integrals and integer occupations
on each call. Use the default
direct Coulomb algorithm without density fitting. DMET rejects the CFMM
multipole approximation. Omit ghost atoms, external fields, point charges,
solvent, dispersion and relativistic corrections.

The site calculation uses one undirected bond per edge with hopping $-t$
($t>0$), on-site repulsion or attraction $U$ and zero nuclear energy.
It requires an even number of sites and a gap above $10^{-12}t$ at half
filling. Its determinant occupies the lowest half of the hopping orbitals.
For two sites the covalent and symmetric ionic singlets couple by $-2t$,
so the ground energy is $(U-\sqrt{U^2+16t^2})/2$.

Both calculations follow the interacting-bath prescription of
[Wouters et al. (2016)](https://doi.org/10.1021/acs.jctc.6b00316).
The correlation and chemical potentials stay at zero. There is no
self-consistent density matching or adjustment of the fragment electron sum.
Only energies are available.

For $X=S^{-1/2}$ (identity on sites), restrict $Q=X^T S C_{\rm occ}$
to the rows outside a fragment. The squared singular values are per-spin
occupations. Discard values at most $10^{-12}$, freeze those at least
$1-10^{-12}$ as doubly occupied core, and use the remaining left singular
vectors as the bath. Each active space starts with the fragment orbitals
and includes at most one bath orbital per fragment orbital. Dense CI allows
14 active spatial orbitals and 2000 determinants per fragment. Each spin
has the reference population minus the core count. The normalized CI
residual must be at most $10^{-11}$ Ha.

With active columns $A$ and core columns $C$ in the original basis, form
$D_c=2CC^T$, $h_0=A^ThA$, $h_e=A^T(h+J[D_c]-K[D_c]/2)A$ and active
integrals $g_{pqrs}=(pq|rs)$. Solve with the full core field and use the
spin-summed densities to assign the electronic share

$$
E_F=\tfrac12\sum_{p\in F,q}(h_0+h_e)_{pq}\gamma_{pq}
   +\tfrac12\sum_{p\in F,qrs}g_{pqrs}\Gamma_{pqrs}.
$$

The first index assigns equal shares by integral and density symmetry.
The mixed core interaction contributes half its field to the active partner.
The result lists electronic shares and bath and core counts in increasing
mask order. Add nuclear repulsion once to the sum of shares to recover the
total. When every embedding spans the whole system and the ground state
is nondegenerate, this gives the full CI energy.
