# Electronic Excitations

Status tables: [Excited States roadmap](../roadmap/excited-states.md).

Absorbing light without changing electron count and removing an electron
are different experiments. An orbital gap does not generally equal either
measured energy. Defining the target quantity is therefore the first step
in an excited-state calculation.

**Learning goals.** Distinguish vertical excitation, adiabatic relaxation,
and ionization; interpret response eigenvectors and oscillator strengths.

**Before you begin.** [Hartree–Fock Theory](ch02-rhf.md),
[Density Functional Theory](ch05-kohn-sham-dft.md), and
[Charges and Multipoles](ch20-hf-properties-environment.md).

## Response to a weak field

A vertical excitation compares states at the same geometry. An adiabatic
energy difference allows nuclear relaxation; zero-point and thermal
contributions are additional choices. Linear-response methods find
resonances in the electronic response to a weak time-dependent field.
Occupied–virtual orbital pairs are coupled, so excitation energies are
not generally bare orbital-energy differences.

For real TDHF matrices, the response problem can be written

$$\begin{pmatrix}A&B\\-B&-A\end{pmatrix}
\begin{pmatrix}X\\Y\end{pmatrix}
=\Omega\begin{pmatrix}X\\Y\end{pmatrix}.$$

$A$ contains gaps and interaction terms; $B$ couples excitation and
de-excitation amplitudes. The Tamm–Dancoff approximation neglects $B$.
TDDFT uses the corresponding exchange–correlation response kernel.
An unstable reference can produce unphysical response even after its SCF
iterations have converged.

The electric-dipole oscillator strength in atomic units is
$f_{0n}=\tfrac23\Omega_{0n}|\langle0|\hat{\boldsymbol\mu}|n\rangle|^2$.
A transition may exist but be weak or dark. Applying line broadening to
energy sticks is a plotting model, not a computed lifetime unless a
separate lifetime calculation has been performed.

Ionization instead compares different electron counts. A vertical
state-specific value is $I=E_{N_e-1}(\mathbf R_0)-E_{N_e}(\mathbf R_0)$.
The frozen-orbital Koopmans estimate omits relaxation and correlation changes.

## Practice plan

Use formaldehyde at an explicit ground-state geometry. Compare TDA and TDHF
at the same basis, spin channel, and converged stable reference. Record
transition character and intensity where available, not only root number.
States can exchange energy order when numerical or model settings change.

Test polarization functions for valence states and diffuse functions for
Rydberg character. Do not expect basis refinement to repair missing
double-excitation physics.

## TDHF / TDA excitation energies

### Theory

Excitation energies are poles of the frequency-dependent polarisability.
**TDA** drops \(B\) (CIS on HF). \(\omega_{\mathrm{RPA}}\le\omega_{\mathrm{TDA}}\)
for corresponding roots. Triplet-unstable references make RPA \(\omega^2\)
non-physical; `TDHF<RHF>::solve` runs a stability check first. Oscillator strengths use
the length-gauge transition dipole.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs, 0, 1e-12};
rhf.calc_energy(frame);  // formaldehyde

auto tda  = cpu::scf::TDA<cpu::scf::RHF>{rhf}.solve(3);
auto tdhf = cpu::scf::TDHF<cpu::scf::RHF>{rhf}.solve(3);
```

### Run a closed-shell response on the GPU

Compile this CUDA translation unit with HF and CUDA enabled and link it
against `atomiverse`. It prints the first singlet energy (eV), its
dimensionless oscillator strength and the first triplet energy (eV).

```cpp
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/scf/tdhf.cuh"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(30);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = 0.74 * i;
    }
    ATV::cuda::scf::RHF mf{cpu::scf::BasisSet::STO3G, 0, 1e-12, 200};
    mf.set_compute_force(false);
    mf.calc_energy(frame);
    ATV::cuda::scf::TDHF<ATV::cuda::scf::RHF> response{mf};
    const auto s = response.solve(1);
    const auto t = response.solve(1, cpu::scf::ExcitationChannel::triplet);
    std::cout << s.energy_ev[0] << ' ' << s.oscillator_strength[0]
              << ' ' << t.energy_ev[0] << '\n';
}
```

Keep the standalone RHF object alive. Each response uses its latest
converged Cartesian reference. Singlet transition moments include all 15
Cartesian g components for bases such as `BasisSet::Def2TZVPPDCartesian`.
Request between one and the number of
occupied–virtual pairs. The molecular limit is 215 basis functions and
the response needs device memory quadratic in the pair count even for
one root. An unstable reference or failed solve raises an exception.
The rows of `transition_dipole_au` give x, y and z in e·Bohr. Triplets
have zero electric dipole and oscillator strength. Use debug logging to
inspect the normalization and coupled residuals.

### Python example

Use one converged reference for both spin channels. For H₂ in STO-3G there
is one occupied and one virtual orbital, so each channel has one root.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))  # angstrom
frame["atoms"] = atoms

rhf = atv.scf.RHF("STO-3G", tol=1e-12)
rhf.calc_energy(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
cis = atv.scf.TDA(rhf)
singlet = cis.solve(1)
triplet = cis.solve(1, atv.scf.ExcitationChannel.triplet)
print(singlet.energy_ev, singlet.oscillator_strength, singlet.transition_dipole_au)
print(triplet.energy_ev)
print(cis.calc_forces(frame, state=0))  # total singlet forces in eV/Å

response = atv.scf.TDHF(rhf)
full = response.solve(1)
metric = sum(np.sum(x[0] ** 2 - y[0] ** 2) for x, y in zip(full.x, full.y))
np.testing.assert_allclose(metric, 1, rtol=0, atol=1e-9)
print("CIS and TDHF singlet energies (eV)", singlet.energy_ev, full.energy_ev)
print("TDHF triplet (eV)", response.solve(1, atv.scf.ExcitationChannel.triplet).energy_ev)
```

Both `TDA` and `TDHF` keep the RHF reference alive and read its latest solve.
Full TDHF includes de-excitations and returns `tda=False` and `alda=False`.
If the selected channel has an unstable A+B block, `TDHF.solve` raises
`RuntimeError`. Check the reference with `atv.scf.Stability(rhf).run()`.

Request between one and the number of occupied times virtual orbitals.
For example, on a larger molecule with at least eight pairs, use
`cis.solve(8, atv.scf.ExcitationChannel.triplet)` for the eight lowest triplets.
In large spaces, CIS keeps the lowest states and nearby roots when it
restarts Davidson. Each requested residual must fall below 1e-9 Ha.
For a partial TDHF spectrum, `response.solve(1, atv.scf.ExcitationChannel.singlet)`
requests the lowest singlet. In large spaces, TDHF restarts with both
excitation and de-excitation amplitudes and nearby states. The initial space also includes nearby low-gap rotations to sample
other symmetry sectors. For one requested root, the solver expands up to
eight modes and retains up to 16 at restart. Both coupled
residual norms must fall below 1e-9 Ha. The trial space holds at most
`max(128, 12 * n_states)` vectors. A frontier seed block larger than that
raises `RuntimeError` to avoid splitting a near-degenerate group.
A stalled expansion or failure to converge in 300 iterations raises
`RuntimeError`.
Each `ExcitedStatesResult` returns independent NumPy arrays of ascending energies
(eV), dimensionless oscillator strengths and Cartesian dipoles (e·Bohr, one
row per root). Triplet strengths and dipoles vanish exactly. A dipole can
change sign with the eigenvector. For degenerate roots compare the summed
strength and `M.T @ M` for the group's dipole rows `M`.

The forward amplitudes `full.x` and backward amplitudes `full.y` obey
$\sum_{\sigma,i,a}(X_{ia,\sigma}^2-Y_{ia,\sigma}^2)=1$ for each root.
In a restricted reference each α amplitude is the spin-adapted amplitude
divided by $\sqrt{2}$. The β amplitudes equal α for a singlet and reverse
sign for the $M_s=0$ triplet. This gives the $\sqrt{2}$ factor in the
spin-adapted singlet dipole and cancels the triplet dipole. Unrestricted
response uses the two spin blocks directly. TDA sets Y to zero.

When comparing amplitudes, align orbital phases consistently across roots.
A root can change sign as a whole, including both spins and both directions.
For degenerate roots compare the subspace spanned by the stacked X and Y
vectors after aligning any degenerate orbital shells.

### Forces on an excited state

For a stable, closed-shell molecule, `cis.calc_forces(frame, state=0)` gives
$-\nabla(E_{\rm RHF}+\omega_0)$ on the **first excited singlet**.
Use `state=1` for the second singlet when there are at least two roots.
Check the nearby excitation energies and transition character first.
Root indices follow energy order, so they can switch at crossings.
Use isolated roots only.

The method runs fresh all-electron RHF in vacuum and returns an independent
NumPy array of shape `(N, 3)`. It leaves Frame energy and force columns
unchanged. The `electronic` style uses eV/Å and `electron` uses Ha/Bohr.
The analytic path needs memory for packed integrals and the occupied–virtual
response blocks. For a numerical check use
`cis.calc_forces(frame, analytic=False, h=1e-4)`. The displacement uses Frame
length units. Tighten the `residual` of
`rhf.set_convergence` when small displacements amplify
SCF error.

### Singlet derivative couplings

For distorted water, compute how the second excited singlet changes
along the first as the nuclei move. Each row gives the x, y and z
components for one atom in Å⁻¹.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
xyz = np.array([[0.0, 0.0, 0.0], [0.92, 0.12, 0.25], [-0.34, 0.81, 0.39]])
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms
rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-10)
cis = atv.scf.TDA(rhf)
d = cis.nac_vectors(frame, state_i=0, state_j=1)
print(d, cis.nac_strength(frame, 0, 1))
```

Each call recomputes the central and displaced states. If you already
have the vector, use `np.linalg.norm(d)` to avoid repeating the solves.
For increasing indices the first component larger than 1e-8 Å⁻¹ in
magnitude is positive. Swapping indices negates the entire vector.
The phase is fixed separately at each geometry.

Use molecular Aufbau RHF with exact integrals and isolated singlets.
The centered overlap stencil uses ±0.002 Å. Negative, equal or out-of-range
indices raise `ValueError`. Failed convergence, excitation energies at or
below 0.001 Ha, gaps at or below 1e-6 Ha in the tracked spectrum and
ambiguous overlaps (magnitude at most 0.8) raise `RuntimeError`.
Avoid crossings, where the individual roots lose their identity.

### Coherent amplitudes along a prescribed path

Use a series of Frames to evolve a superposition of excited singlets.
The example moves one hydrogen at 0.01 Å/fs. Each sample needs positions,
velocities and atomic numbers in the same atom order. Include stable tags
to distinguish atoms of the same element. Times are always in fs. The
`electronic` style uses Å/fs for velocity and `metal` uses Å/ps.

```python
import atomiverse as atv
import molpy
import numpy as np

times = np.linspace(0.0, 0.2, 5)
frames = []
for t in times:
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    xyz = np.array([[0.0, 0.0, 0.0], [0.92, 0.12, 0.25], [-0.34, 0.81, 0.39]])
    v = np.zeros_like(xyz)
    v[1, 0] = 0.01
    for key, x, speed in zip("xyz", (xyz + t * v).T, v.T):
        atoms.insert(key, x.copy())
        atoms.insert("v" + key, speed.copy())
    frame["atoms"] = atoms
    frames.append(frame)

rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-10)
path = atv.scf.AdiabaticPropagation(atv.scf.TDA(rhf), [1.0, 0.0])
c = path.run(frames, times)
populations = abs(c) ** 2
coherence = c[:, 0] * c[:, 1].conj()
print(populations[-1], coherence[-1])
```

The read-only property `path.evaluator` returns the supplied solver or callable.
`path.initial_amplitudes` returns a copy of the normalized input vector.
Editing the copy leaves the starting state of every run unchanged.
The vector length selects the lowest singlets, starting with the first
excitation. The returned complex array includes the initial row and owns
its data. The reference retains
its previous result. No forces feed back into the path and no hops occur.

For a model, replace `atv.scf.TDA(rhf)` with a function of a Frame copy.
Return a tuple \((E,\tau,Q)\) with \(n\) energies in eV, a real skew
\(n\times n\) velocity coupling in fs⁻¹ and \(n\) real orthonormal
state columns in one fixed basis. Use the same instantaneous root order
and signs for all three arrays.

We follow the [adiabatic amplitude equation](https://doi.org/10.1063/1.459170),
\(\dot c=(-i\,\mathrm{diag}(E)/\hbar-\tau)c\). For molecular TDA the common
ground energy is omitted. The velocity coupling comes from two centered
overlap displacements along the velocity, with largest displacement
0.002 Å. Zero velocity gives zero coupling. The singlet restrictions
above apply. At adjacent samples each tracked state needs a unique
absolute overlap above 0.8 in the same active set. A lost root raises
an error. Shorten the sampling interval if the states rotate too far.

Signs and permutations are transported from the first Frame before
averaging the endpoint generators. Exponentiating this Hermitian
Hamiltonian gives a second-order unitary update without renormalization.
Populations are insensitive to sign flips. Compare complex coherences
only in the same initial gauge, or transform the density to a common basis.

### Results

CH₂O RHF/6-31G* singlets (eV; \(f\) dimensionless):

| Root | Assignment | TDA \(E\) | TDHF \(E\) | TDHF \(f\) |
|---|---|---:|---:|---:|
| 1 | \(n\to\pi^*\) (dark) | 4.6690 | 4.4999 | 0 |
| 2 | \(\sigma\to\pi^*\) | 9.9505 | 9.7075 | ~0.001 |
| 3 | \(\pi\to\pi^*\) (bright) | 10.3002 | 9.7559 | 0.180 |

Matches PySCF TDA/TDHF to \(10^{-4}\) eV / \(10^{-3}\) in \(f\); the
[linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/REFERENCE.md) has the geometry. Single-excitation theories are semi-quantitative, not
spectroscopic standards.

---

## Following a dipole after an impulse

Configure with `-DATV_BUILD_HF=ON` to install the RTTDHF headers. The CUDA
example also requires `-DATV_BUILD_CUDA=ON` and CUDA 12.4 or newer for
conditional graphs. CUDA RT-TDHF supports shells through g. The dense
electron repulsion tensor must fit in device memory and uses 32-bit
indices, limiting the basis to 215 Cartesian functions before any
spherical transformation.

This C++ example kicks H₂ along its bond and prints the dipole after
one atomic time unit. The nuclei stay fixed. Use a closed-shell molecule
in vacuum and an unshifted RHF reference. The method runs RHF itself.

```cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = i ? .37 : -.37; // angstrom
    }
    frame.box = cpu::Box::cubic(40.);
    ATV::cuda::scf::RHF hf(cpu::scf::BasisSet::STO3G, 0, 1e-12, 200, 0., false);
    ATV::cuda::scf::RTTDHF rt(hf, .01, 100, {0., 0., 1e-4}, false, 10);
    auto trace = rt.run(frame);
    std::cout << trace.samples.back().dipole[2] << '\n';
}
```

The first two samples bracket the impulse at time zero. Each subsequent
sample reports the dipole in e Bohr, electron count and density defects.
The final argument saves a column-major complex AO density every ten
steps, at both zero times and at the last step. Increase the stride to
reduce memory use. Set the preceding flag to `true` to freeze the initial
orbital energies instead of rebuilding the Fock matrix at each midpoint.

### Choosing a CPU reference and memory budget

For `ATV::cpu::scf::RTTDHF`, use a converged, all-electron molecular RHF or UHF
reference with zero level shift and integral Aufbau occupations. Keep direct Coulomb and exact
exchange (`Coulomb::Direct`, `RI::None`). Omit X2C, effective core potentials,
ghost atoms, external fields, embedding charges and solvent. The impulse
enters through the kick argument. To prevent zero-field drift, `RTTDHF`
limits the combined commutator norm to 1e-12 Hartree during preparation. It
keeps tighter thresholds and restores the caller’s setting even on failure.

The default `max_memory_mb` is 4000 MB. The estimate includes every
sample, complex work matrices and 16 bytes per AO pair per saved density.
When HF caches the integrals, self-consistent propagation counts both
the packed cache and one expanded row of doubles per unordered AO pair.
Without a cache it uses dense electron repulsion integrals.
For 30 STO-3G waters, 210 Cartesian orbitals require about 15.6 GB for
the integral tensor alone (8 × 210⁴ bytes). Spherical transformation can
require up to six Cartesian tensors. Increasing the stride saves snapshot
space only. If the estimate exceeds the budget, `run` throws
`std::length_error`.

For the [water-chain replay](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rt-td),
allow 22000 MB on a host with enough free memory. With a populated CPU
`frame` and the CPU headers `atomiverse/cpu/scf/rhf.h` and
`atomiverse/cpu/scf/rt_td.h`, use

```cpp
using namespace ATV::cpu::scf;
RHF hf(BasisSet::STO3G, 0, 1e-10, 200);
hf.set_max_memory_mb(22000);
RTTDHF rt(hf, .01, 10, {0., 0., 1e-4}, false, 10);
auto trace = rt.run(frame);
```

### Sampling the H₂ dipole in Python

Use a molecular RHF reference with zero level shift and no embedding.
The following example places the nuclei 0.74 Å apart and applies a z kick.
For device propagation, replace both names in the last import with
`CudaRHF as RHF, CudaRTTDHF as RTTDHF`.

```python
import molpy
import numpy as np
from atomiverse.scf import RHF, RTTDHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
for axis in ("x", "y"):
    atoms.insert(axis, np.zeros(2))
atoms.insert("z", np.array([-0.37, 0.37]))
atoms.insert("mass", np.ones(2))
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = RHF("STO-3G", tol=1e-12, max_iter=200)
rt = RTTDHF(rhf, timestep=0.01, steps=100, kick=[0, 0, 1e-4], stride=10)
trace = rt.run(frame)
samples = trace.samples
print(samples[-1].time, samples[-1].dipole)
density = np.asarray(samples[-1].density).reshape((trace.nao, trace.nao), order="F")
```

The method retains the reference and solves it anew on each call. The Frame
keeps the ground-state energy. Set `frozen=True` to evolve with the initial
Fock operator. The default rebuilds it at each midpoint. The time step and
kick use atomic units. Each of the `steps + 2` samples reports time, the
three dipole components in e Bohr, electron count, Hermiticity defect and
idempotency defect. Both zero-time samples, stride boundaries and the final
sample contain the complex AO density in column order. Other samples return
an empty list. Increase the stride to reduce storage for long traces.

### Following the water cation after a kick

For the doublet H₂O⁺, start with five alpha and four beta electrons.
Keep the origin fixed when comparing dipoles of a charged molecule.
The positions here are in Å and the impulse and time step are in atomic units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
xyz = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
for axis, values in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, values.copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

hf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=500)
hf.set_init_guess("minao")
hf.set_diis(8, 1)
hf.set_damping(0.0)
rt = atv.scf.RTTDHF(hf, 0.02, 20, [0.003, -0.002, 0.004], stride=6)
samples = rt.run(frame).samples
print(samples[-1].time, samples[-1].dipole, samples[-1].spin_electrons)
```

With canonical coefficients \(C_\sigma\) and occupied columns \(Q_\sigma\)
in that basis, \(D_\sigma=Q_\sigma Q_\sigma^\dagger\) and
\(P_\sigma=C_\sigma D_\sigma C_\sigma^\dagger\). Both spins receive
the same impulse \(\exp[-i C_\sigma^\dagger(\boldsymbol\kappa\cdot\mathbf r)C_\sigma]\).
For a self-consistent step, use

\[
A_\sigma=C_\sigma^\dagger
\left(H_{\rm core}+J[P_\alpha+P_\beta]-K[P_\sigma]\right)C_\sigma.
\]

Apply \(\exp(-i A_\sigma\Delta t/2)\) to each occupied block.
Rebuild both generators from that pair of predicted densities, then apply
\(\exp(-i A_\sigma^{\rm mid}\Delta t)\) to the **original** columns.
Each step uses two shared integral traversals. The direct contraction takes
\(O(n^4)\) work for \(n\) dense basis functions. The two orbital workspaces
share one integral expansion. Setting `frozen=True` skips the expansion and
uses each spin’s initial orbital energies.

At every sample, `spin_electrons` gives the measured
\(\mathrm{Re}\,\mathrm{Tr}(S P_\sigma)\) in alpha, beta order
(`None` for RHF). The dipole in e Bohr is
\(\sum_A Z_A\mathbf R_A-\mathrm{Re}\,\mathrm{Tr}[\mathbf r(P_\alpha+P_\beta)]\).
Snapshots store the spin sum, here at both zero times and steps 6, 12, 18 and 20.
The Hermiticity and idempotency defects report the largest absolute entry
over either spin of \(P_\sigma-P_\sigma^\dagger\) and
\(D_\sigma^2-D_\sigma\), respectively. RHF uses \(D^2-2D\).

---

## Direct RPA correlation energy

Direct RPA keeps only the Coulomb response of a closed-shell RHF reference.
The ordered singlet roots give the correlation energy through
\(E_c=(\sum_s\Omega_s-\mathrm{Tr}\,A)/2\).
The result includes these roots (`omega_ha`), the trace (`tr_A`), `e_corr` and
the total energy (`e_tot`), all in Hartree. For H₂ at 0.74 Å with Cartesian
STO-3G, expect about −0.02063307 Ha of correlation.

For a standalone CUDA calculation, compile this example as a CUDA C++20
translation unit and link the HF-enabled Atomiverse library. Keep the RHF
object alive for every response call. A failed RHF run invalidates its
previous orbitals. The full spectrum requires dense storage for the AO
integrals and the occupied–virtual response matrix.

```cpp
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/scf/rpa.cuh"
#include <cstdio>

int main() {
    using namespace ATV;
    cpu::Frame h2(2);
    h2.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 2; ++i) {
        h2.span(kAtom_atomic_number)[i] = 1;
        h2.span(kAtom_x)[i] = h2.span(kAtom_y)[i] = 0.;
        h2.span(kAtom_z)[i] = 0.74 * i;
    }
    ATV::cuda::scf::RHF hf{cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
    hf.set_compute_force(false);
    hf.calc_energy(h2);
    const ATV::cuda::scf::DirectRPA<ATV::cuda::scf::RHF> response{hf};
    const auto result = response.run();
    std::printf("Ec = %.12f Ha\n", result.e_corr);
}
```

## sTDA-xTB singlets

The [Grimme–Bannwarth model](https://doi.org/10.1063/1.4959605) uses two
minimal-basis charge updates followed by a single extended-basis
diagonalization. Coordination shifts the valence exponents and onsite
levels. Each update subtracts the Mulliken population from the valence
count and adds the antisymmetric CM5 bond correction. The extended basis
projects diffuse s and p shells off matching valence functions on the same
atom. Raising virtual energies by 3.1 eV gives the gaps used below.

The pairwise damping and selection below depend on the choice of orbitals
within a degenerate space. For a fixed atom order, the first displacement
from atom one defines the molecular $z$ axis and the first nonparallel
displacement defines the $xz$ plane. Linear molecules use a common pair of
transverse p axes. Within each tied group (spread at most $10^{-12}$ Ha),
successive orthogonal rotations align an orbital with the largest remaining
atomic basis row projection. This keeps the same orbital convention when
the molecule rotates.

For an energy cutoff $E$, keep occupied orbitals above
$\epsilon_{\rm LUMO}-2.8E$ and virtuals below $\epsilon_{\rm HOMO}+2.8E$
up to 3 Ha. Apply this window to the eigenvalues before transforming the
orbital coefficients back to the atomic basis. This avoids forming diffuse
high-energy virtuals that cannot enter the response. If the diffuse spectrum
causes an orbital residual above $10^{-11}$ Ha, the solver repeats the
diagonalization with $S u=\lambda(H-\sigma S)u$ and $\sigma$ one hartree
below the lowest orbital energy. This maps high energies close to zero.
It recovers $\epsilon=\sigma+1/\lambda$ and $C=u/\sqrt{\lambda}$,
then checks the same residual in the original basis.

The Löwdin coefficients $L=S^{1/2}C$ give
$q_{A,pq}=\sum_{\mu\in A}L_{\mu p}L_{\mu q}$. With the mean $\bar\eta$
of the two doubled [Ghosh–Islam hardnesses](https://doi.org/10.1002/qua.22202),
use $K=(R^2+\bar\eta^{-2})^{-1/2}$ and
$J=(R^4+(0.5\bar\eta)^{-4})^{-1/4}$, including self terms.
The singlet matrix in atomic units is

$$
A_{ia,jb}=2q_{ia}^T K q_{jb}-q_{ij}^T J q_{ab}
+\delta_{ij}\delta_{ab}\left(\epsilon_a-\epsilon_i+
\frac{0.5\,\mathrm{eV}}{1+(q_{ia}^T K q_{ia}/(0.1\,\mathrm{eV}))^4}\right).
$$

Primary pairs have $d_p=A_{pp}\le E$. For each secondary $s$, sum
$t_{ps}=A_{ps}^2/(d_s-d_p+10^{-10}\,\mathrm{Ha})$ over the original
primaries. Promote it if the sum exceeds the threshold. Otherwise subtract
$t_{ps}$ from each primary diagonal. Retain all mutual couplings in the
selected matrix. Packing the symmetric orbital pairs and contracting the
atom kernels before selection avoids a full four-index orbital tensor.
For $AF_n=\omega_nF_n$, the length-gauge strength is
$f_n=\frac23\omega_n|\sqrt2\sum_{ia}F_{ia,n} C_i^T\mathbf r_{\rm AO}C_a|^2$.
The AO position integrals include on-site s–p terms. See the
[water calculation](../user-guide/methods.md#vertical-singlet-absorption-with-stda-xtb).

## Further reading

- Dreuw & Head-Gordon, *Chem. Rev.* **105**, 4009 (2005).
- Szabo & Ostlund, *Modern Quantum Chemistry*, chapter 7.
- [Reference provenance](appendix-pyscf-oracle.md) describes how to compare with
  other programs.

## Questions for reflection

Why is a neutral optical excitation not an ionization energy? What should be followed when two computed roots exchange their energy ordering?
