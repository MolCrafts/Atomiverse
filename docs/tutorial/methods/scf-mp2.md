# Møller–Plesset perturbation theory (MP2, MP3, MP4)

Møller–Plesset perturbation theory adds electron correlation to a converged
Hartree–Fock reference by Rayleigh–Schrödinger perturbation theory with
\(H_0=\sum_p \varepsilon_p a_p^\dagger a_p\). The public entry points are
post-HF objects that bind a concrete mean-field method and drive a fresh SCF
on it (`cpu/scf/post_hf.h`, mirroring `pyscf.mp.MP2(mf)`):

- `cpu::scf::MP2<Method>{mf}` — `set_frozen(n)`,
  `set_spin_scaling(opposite, same)`;
  `calc_energy(frame, guess)` → `MP2Result` (`e_corr_os`, `e_corr_ss`, `e_corr_singles`, `e_corr`,
  `e_tot` [Ha], `frozen`, `ri`); `calc_forces(frame, guess)` → `GradientResult`
  [eV/Å] on \(E_{\mathrm{HF}}+E_{\mathrm{corr}}\). `RHF`/`RKS` → RMP2,
  `UHF` → UMP2, `ROHF` → ROMP2, real `GHF` → GMP2 (energy only).
- `cpu::scf::MP3<RHF>{rhf}` / `cpu::scf::MP4<RHF>{rhf}` — `set_frozen(n)`;
  `calc_energy(frame)` → `MP3Result` / `MP4Result`.

See the [post-HF roadmap](../../roadmap/post-hf.md) for backend coverage.
Record of the comparison with the reference program: [`regressions/scf/mp2/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/mp2).
The double-hybrid use of `MP2<RKS>` is [`b2plyp-h2o`](scf-rks.md#b2plyp-h2o).
Background: [Ch. 7 Correlation](../ch07-correlation.md),
[Ch. 3 Open shell](../ch03-open-shell.md).

## GMP2 with noncollinear spins

Use `atv.scf.GMP2(ghf)` or `atv.scf.MP2(ghf)` for a real, canonical
GHF determinant. In an equilateral H₃ triangle, seed the local moments
120° apart to reach the noncollinear solution. A collinear guess can
converge to a different stationary point.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
atoms.insert("mass", np.full(3, 1.008))
atoms.insert("x", np.array([0.0, 1.0, 0.5]))
atoms.insert("y", np.array([0.0, 0.0, np.sqrt(3) / 2]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
ghf = atv.scf.GHF("STO-3G", 3, max_iter=2500, spin_rotation=2 * np.pi / 3)
ghf.set_damping(0.0)
ghf.set_diis(8, start=0)
ghf.set_convergence(1e-12, residual=1e-10)
result = atv.scf.MP2(ghf).calc_energy(frame)
print(ghf.energy(), result.e_corr, result.e_tot)  # Hartree
print(frame.meta["energy"])  # eV
```

For occupied spinors \(i,j\) and virtual spinors \(a,b\), sum both
spin components of each transition density before transforming the
spatial Coulomb integrals \(V\).

\[
X_{\mu\nu,ia}=\sum_{s=\alpha,\beta}C^s_{\mu i} C^s_{\nu a},\qquad
G=X^\mathsf{T} V X,\qquad
E_\mathrm{corr}=\sum_{i<j,\ a<b}
\frac{(G_{ia,jb}-G_{ib,ja})^2}
{\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b}.
\]

Each distinct double excitation occurs once. Canonical singles vanish.
The two half transformations include both cross-spin terms and take
\(O(n^5)\) work for \(n\) spatial basis functions. Keeping one occupied
index fixed during the second half avoids storing doubles amplitudes.
For collinear spinors the sum reduces to UMP2.

Each call solves GHF afresh and adds the correlation to its energy.
Use integer Aufbau occupations, all electrons, exact integrals and unit
spin scales. GMP2 provides energies only. The `e_corr_os` and `e_corr_ss`
fields remain zero because mixed spinors have no fixed spin labels.
Read the full correction from `e_corr`.

## Unrelaxed MP2 densities

Use `calc_density(frame)` for the one-particle density. Pass `order=2` to
obtain both densities from one fresh SCF and one doubles calculation.
Use a molecular RHF or UHF reference with integer Aufbau occupations,
all electrons, exact integrals and unit spin scales. A failed SCF raises
an exception. The reference retains its HF energy, and the Frame receives
the correlated total in its own units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
mf = atv.scf.RHF("STO-3G", tol=1e-12)
result = atv.scf.MP2(mf).calc_density(frame, order=2)
print(result.energy.e_tot, result.energy.e_corr)  # Hartree
print(result.rdm1.shape, result.rdm2.shape)  # (2, 2) and (2, 2, 2, 2)
```

`MP2DensityResult` stores dimensionless coefficients in the reference AO
basis. Each Python array is an independent copy. RHF gives spin sums.
UHF gives `da, db = result.rdm1` and `aa, ab, bb = result.rdm2` in that order.
Add `aa + ab + ab.transpose(2, 3, 0, 1) + bb` for the spin sum. Each dense
pair block takes \(8 n_{\rm AO}^4\) bytes, plus transformation workspace and
the Python copy. At order 1, `rdm2` is `None`. Both orders may need dense integrals if the SCF cache cannot bound the doubles error.

With chemists’ pair order, the spin sums reproduce the electronic energy
plus nuclear repulsion as
\(E = E_{\rm nuc}+\mathrm{tr}(hD)+\tfrac12\sum_{pqrs}(pq|rs)\Gamma_{pqrs}\).
The one-body correction \(d=D-P\) to the HF density \(P\) contracts the
first-order doubles with themselves. The pair density keeps the reference
direct and exchange products and their linear changes in \(d\). Only the
reference–double transitions need a four-index transformation, costing
\(O(n^5)\). They contribute both \(ia,jb\) and \(ai,bj\), with no separate
symmetrization within either pair.

These energy densities omit orbital response, the product \(d\otimes d\)
and the complete quadratic doubles cumulant. For AO overlap \(S\),
\(\mathrm{tr}(SD)=N\), but contracting the last pair with \(S\) gives
\((N-1)P+Nd-c(PSd+dSP)\), generally different from \((N-1)D\).
Use \(c=1/2\) for RHF and \(c=1\) with the corresponding spin population
for a like-spin UHF block. The mixed block contracts to
\(N_\beta D_\alpha\) over the last pair and \(N_\alpha D_\beta\) over the first.

## Compare UMP2 and ROMP2 on triplet oxygen

Use `atv.scf.UMP2(uhf)` for independent spin orbitals and
`atv.scf.ROMP2(rohf)` for a shared spatial reference. The generic
`atv.scf.MP2(mf)` selects the same method from the reference type.
Each call solves fresh HF on the Frame. For ROMP2 the default uses the
spin-Fock diagonals in the shared basis and includes only doubles.
Turn on `set_semicanonical(True)` to rotate the spin orbitals for
correlation and include singles. Both choices preserve the ROHF reference.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.full(2, 15.999))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

for reference in (atv.scf.UHF, atv.scf.ROHF):
    mf = reference("STO-3G", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-10)
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    method = atv.scf.MP2(mf)
    result = method.calc_energy(frame)
    print(reference.__name__, mf.energy(), result.e_corr_ss, result.e_corr_os, result.e_corr, result.e_tot)  # Hartree
    print(frame.meta["energy"])  # correlated total in eV
    if reference is atv.scf.ROHF:
        forces = method.calc_forces(frame)
        print(forces[:, 2])  # forces along the O–O bond in eV/Å
        method.set_semicanonical(True)
        result = method.calc_energy(frame)
        print(mf.energy(), result.e_corr_singles, result.e_tot)  # Hartree
        print(frame.meta["energy"])  # correlated total in eV

uhf = atv.scf.UHF("def2-SVP", 9, 7, tol=1e-12, max_iter=200)
uhf.set_init_guess("minao")
uhf.set_convergence(uhf.tol, residual=1e-10)
uhf.set_diis(12, start=5)
uhf.set_density_fitting("JK", aux_basis="def2-universal-jkfit")
result = atv.scf.UMP2(uhf).calc_energy(frame)
print(result.ri, uhf.energy(), result.e_corr_os, result.e_corr_ss, result.e_tot)
```

For triplet oxygen in STO-3G, expect a UMP2 total near −147.730340 Ha.
Switching on semicanonical rotations changes the ROMP2 total from −147.728886 Ha to
−147.730051 Ha. Singles contribute −0.001072 Ha and the rotated doubles
account for the rest of the change. Read `method.semicanonical` to
check the setting or call `method.set_semicanonical(False)` to restore the
diagonal convention.

### Forces with shared ROHF orbitals

Use `calc_forces(frame)` before enabling semicanonical rotations. The returned
array has shape \((N,3)\) and units of eV/Å. The Frame receives the forces
and the correlated total energy in its own units. The reference keeps its
undisplaced ROHF determinant and energy.

For each coordinate \(R_k\), the method computes

$$
F_k = -\frac{E(R+h e_k)-E(R-h e_k)}{2h} + O(h^2),
\qquad h=10^{-4}\ \mathrm{Bohr}.
$$

Each of the \(6N\) displaced solves starts from both central spin densities
with an independent DIIS history. Reconverging the shared orbitals and
recomputing the spin-Fock diagonals includes their response in the force.
The center and probes use energy and residual thresholds of at most
\(10^{-12}\) Ha and \(10^{-10}\), respectively. For seeded ROHF, a common
scale on the DIIS error vectors keeps small rotations above the numerical
cutoff of the extrapolation solve. Convergence uses the unscaled residual.

Use all electrons, four-center integrals and unit spin scales. Forces exclude
maximum-overlap occupations, density prediction, orbital propagation, continuum
solvent and point charges. A failed SCF raises an exception. Near a state
crossing, check that the occupied orbitals describe the same state on both sides.

### Density fitting for UMP2

The def2-SVP calculation gives a fitted UHF energy near −149.490204 Ha
and a correlated total near −149.838175 Ha. The Frame receives the latter
in eV. `atv.scf.MP2(uhf)` selects the same calculation.
Use `"JK"` to fit the combined Coulomb matrix and both spin exchange
matrices, `"J"` to keep exact exchange, or `"none"` to disable fitting.
Both fits reuse the reference auxiliary basis for correlation. RI-UMP2
requires canonical UHF orbitals, includes all electrons and provides
energies only. Spin scaling changes the correlation and total energies
while leaving the reported spin contributions unscaled.

Each spin transforms the whitened AO pairs into occupied–virtual pairs
\(X^s_{ia,P}\). For each occupied pair the product
\(G_{ab}=\sum_P X^s_{ia,P}X^t_{jb,P}\) is computed in blocks of occupied pairs.
Each worker reuses one block of virtual-pair matrices. Opposite spins contribute \(G_{ab}^2/D_{ij}^{ab}\)
once for every αβ pair. For equal spins, exchanging either occupied or
virtual indices leaves \((G_{ab}-G_{ba})^2/D_{ij}^{ab}\) unchanged.
Summing over \(i>j\) and \(a>b\) therefore cancels the factor of one
quarter in the ordered sum. The denominator is
\(D_{ij}^{ab}=\varepsilon_i^s+\varepsilon_j^t-\varepsilon_a^s-\varepsilon_b^t\).
For occupied, virtual and auxiliary dimensions \(o,v,q\), the pair
contractions cost \(O(o^2v^2q)\) with \(O(ovq)\) transformed storage.

## Cartesian MP2 Hessian

Use `atv.scf.MP2Hessian` for the curvature of the total RHF-MP2 or UHF-MP2
energy, including nuclear repulsion. This example computes the stretch
curvature of H₂ with the first atom held fixed.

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

rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-10)
mp2 = atv.scf.MP2(rhf)
h = atv.scf.MP2Hessian(mp2).run(frame)
print(h[5, 5])  # d²E/dz₂² in eV/Å²
```

For an open shell, specify the two spin populations and the molecular
charge. This example uses the neutral OH doublet in a Cartesian basis.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.97]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

uhf = atv.scf.UHF("STO-3G", 5, 4, charge=0, tol=1e-12, max_iter=200)
uhf.set_init_guess("minao")
uhf.set_convergence(1e-12, residual=1e-11)
uhf.set_diis(6, start=1)
uhf.set_damping(0)
h = atv.scf.MP2Hessian(atv.scf.MP2(uhf)).run(frame)
print(h[5, 5], uhf.spin_square(), frame.meta["energy"])
```

Each displaced UHF calculation starts from the same two densities at
the original geometry and keeps the electron counts fixed. After the
call, `uhf.energy()` and `uhf.spin_square()` describe the original determinant.
For a free orbital rotation, the response uses the minimum-norm solution.
A gradient component along an unresolved rotation raises an exception.

The symmetric matrix has shape `(3*N, 3*N)` in atom order (x, y, z per
atom), without mass weighting. Its units are always eV/Å². The Frame
keeps the original coordinates and force columns. Its energy is the
undisplaced correlated total in Frame units. The C++ equivalent is
`ATV::cpu::scf::Hessian{mp2}.run(frame).hessian`.

Use a Cartesian basis and molecular RHF or UHF with direct Coulomb integrals
and all electrons correlated. For UHF, both the alpha and beta spin channels
need at least one virtual orbital for the analytic forces. A fully occupied
spin channel can still yield a UMP2 energy, but it rules out this Hessian.
ROMP2 has no analytic forces for this stencil.
Frozen cores, spin scaling, density fitting, external fields,
embedding, ghost centres, ECPs, X2C, dispersion, maximum-overlap occupations,
extended dynamics and periodic references are excluded.
The displaced calculations run in vacuum, so the Hessian rejects active
continuum solvation (`WithSolvent<RHF>`) before SCF.
Allow for one reference solve and 6N fresh analytic force calculations
at displacements of ±0.0001 Bohr. Tight SCF tolerances limit noise in
the difference. Failure to converge raises an exception.

## Density-fitted closed-shell MP2

Call `rhf.set_density_fitting("JK")` to fit both Coulomb and exchange in RHF. Use `"J"`
to keep exact exchange. MP2 reuses the RHF fit in both cases. The default
`"none"` selects canonical MP2. This example uses the
`def2-universal-jkfit` auxiliary basis.

This water calculation freezes the lowest occupied spatial orbital during
correlation. Each call runs RHF at the current geometry and rebuilds the fit.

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
rhf.set_convergence(rhf.tol, residual=1e-8)
rhf.set_init_guess("hcore")
rhf.set_density_fitting("JK", aux_basis="def2-universal-jkfit")
mp2 = scf.MP2(rhf)
mp2.set_frozen(1)
result = mp2.calc_energy(frame)
print(rhf.energy(), result.e_corr_os, result.e_corr_ss, result.e_tot)  # Ha
print(result.ri, result.frozen, frame.meta["energy"])  # True, 1, total in eV
```

## Spin scaling with a restricted reference

Reuse the water Frame above with a fresh STO-3G reference. Each call runs
RHF and computes both spin channels once.

```python
rhf = scf.RHF("STO-3G", tol=1e-12)
rhf.set_convergence(rhf.tol, residual=1e-8)
mp2 = scf.MP2(rhf)
mp2.set_spin_scaling(os_scale=1.2, ss_scale=1 / 3)
scs = mp2.calc_energy(frame)
mp2.set_spin_scaling(os_scale=1.3, ss_scale=0)
sos = mp2.calc_energy(frame)
print(scs.e_corr, sos.e_corr)  # about -0.040896 and -0.043571 Ha
print(sos.e_corr_os, sos.e_corr_ss, sos.e_tot)  # Ha
print(frame.meta["energy"])  # SOS total in eV
```

The coefficients are finite and dimensionless. Both default to 1 for
ordinary MP2. Combine them with `set_frozen(N)` to exclude
the N lowest occupied orbitals. The raw channels remain available even
when a coefficient is zero. Grimme SCS and Jung SOS use the same formula,
`e_corr = os_scale * e_corr_os + ss_scale * e_corr_ss`. The total adds
`rhf.energy()` to this correlation. The Frame stores the latest total in
its own units.

## Scale the spin channels of closed-shell MP2 {#cuda-closed-shell-mp2}

Keep the RHF reference alive for the lifetime of the correlation object.

```cpp
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/mp2.cuh"

ATV::cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G, 0, 1e-10, 200, 0.0, false};
ATV::cuda::scf::MP2 correlation{rhf};
correlation.set_spin_scaling(1.2, 1.0 / 3.0);  // SCS; both are 1 for plain MP2
const auto result = correlation.calc_energy(frame);
```

Read the energies in Hartree from `result`. The mutable call writes the
correlated total in eV to `frame.meta.get(kEnergy)`. Passing a const Frame
leaves the input unchanged. For an unrestricted reference, see the
[water cation example](#cuda-open-shell-mp2).

The optional constructor byte budget limits MP2 scratch space to 512 MiB
by default. Budget separately for the HF workspace and library contexts.
For dense indexing, check that `nAO^4 <= INT_MAX` (at most 215 AOs).

The `atv_perf` cases `scf.mp2-cpu` and `scf.mp2-cuda` (`benchmarks/perf/scf/`)
measure complete first (`cold`) and repeated (`warm`) RHF→MP2 calls,
including setup and final output, checked against the CPU call and the PySCF
pins. Use the reported iteration counts to check that the two calls did
comparable work. Allow extra memory for the library contexts.

## Compute the open-shell MP2 energy of H₂O⁺ {#cuda-open-shell-mp2}

For a water cation doublet, specify five alpha electrons, four beta electrons
and charge +1. This example uses the default UHF guess and prints the
correlated total in Hartree.

```cpp
#include "atomiverse/cuda/scf/mp2.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <cstdio>

int main() {
    using namespace ATV;
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(20);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] = i == 0 ? 0 : (i == 1 ? 0.7572 : -0.7572);
        frame.span(kAtom_z)[i] = i == 0 ? 0.1173 : -0.4692;
    }
    ATV::cuda::scf::UHF uhf(cpu::scf::BasisSet::STO3G, 5, 4, 1, 1e-12, 200);
    ATV::cuda::scf::MP2 mp2{uhf};
    const auto result = mp2.calc_energy(frame);
    std::printf("%.12f Ha\n", result.e_tot);
}
```

Expect about −74.68356404 Ha. The mutable call publishes this total in eV
on the Frame. Read the reference energy from `uhf.energy()` and the two
correlation channels from `result.e_corr_ss` and `result.e_corr_os` in Hartree.

This calculation correlates all nine electrons (`frozen=0`). Check the
dense AO limit above before increasing the basis size. Both spin Fock matrices
depend on the total density, so UHF mixes them with the same DIIS weights.
Allow enough scratch space for at least one occupied column and the
reduction workspace. If one spin has no occupied orbitals, its same-spin
term and the opposite-spin term vanish. The other spin can still contribute
when it has at least two occupied and two virtual orbitals.

For competing UHF solutions, pass both alpha and beta AO density matrices
in a `cpu::scf::SCFInitialGuess` to `mp2.calc_energy(frame, &guess)`. See
[the O₂ and OH examples](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/mp2/ump2-open-shell.cpp).

## Common setup and oracle

- The references use PySCF **2.14.0** unless specified otherwise. The separate
  [UMP2 spin-channel record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/mp2/REFERENCE.md#open-shell-ump2-spin-channels)
  uses PySCF **2.15.1** and includes a second set of pins with
  a gradient threshold of 1e-11. Both use Cartesian AOs and `conv_tol=1e-12`.
  PySCF has no `mp.MP3` or `mp.MP4` driver.
- **Water** (RMP2 and RMP4) has O (0, 0, 0.1173) and H (0, ±0.7572, −0.4692) Å.
  The RMP4 references use the PySCF **2.15.1** determinant Hamiltonian
  in STO-3G with zero or one frozen orbital.
- **Triplet O₂** (UMP2 / ROMP2 sections): O(0, 0, 0); O(0, 0, 1.2075) Å,
  charge 0, \(2S=2\), \(n_\alpha=9\), \(n_\beta=7\), STO-3G, cubic box 20 Å.
- **H₂** (RMP3 and RMP4) has H (0, 0, 0) and H (0, 0, 0.74) Å. The neutral
  singlet in STO-3G has one occupied and one virtual spatial orbital.
  The all-electron references evaluate the diagrams with PySCF **2.14.0**
  canonical RHF orbitals and `ao2mo` integrals (`tol = 1e-12`, `max_iter = 100`).
- Configure with `-DATV_BUILD_HF=ON`. For the CUDA examples also set
  `-DATV_BUILD_CUDA=ON`.
- The timing tables report \(T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\).
  These small systems are sensitive to timing noise.

**Multi-minima O₂ UHF.** Cold UHF from the core Hamiltonian often lands on a
higher local solution for O₂ (MINAO reaches the PySCF minimum). The UMP2
sections warm-start UHF from ROHF \(\alpha/\beta\) densities. Include
`atomiverse/cpu/scf/post_hf.h`, `atomiverse/cpu/scf/rohf.h` and
`atomiverse/cpu/scf/uhf.h`. Inside `main()`, start with this setup and
append the energy or gradient snippet below.

```cpp
using namespace ATV;
cpu::Frame frame(2);   // O₂ along z
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_x)[i] = 0;
    frame.span(kAtom_y)[i] = 0;
}
frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 8;
frame.span(kAtom_z)[0] = 0.0;
frame.span(kAtom_z)[1] = 1.2075;
frame.box = cpu::Box::cubic(20.0);

cpu::scf::ROHF rohf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/9, /*n_beta=*/7};
rohf.set_convergence(1e-12);
rohf.set_max_iter(200);
rohf.calc_energy(frame);

using Spin = cpu::scf::SlaterDeterminant::Spin;
cpu::scf::SCFInitialGuess guess;
guess.P_alpha = rohf.determinant().density(Spin::alpha);
guess.P_beta  = rohf.determinant().density(Spin::beta);
guess.has_alpha = true;
guess.has_beta  = true;

cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/9, /*n_beta=*/7};
uhf.set_convergence(1e-12);
uhf.set_max_iter(200);
uhf.set_convergence(uhf.tol(), 1e-11);
```

## References

- C. Møller, M. S. Plesset, *Phys. Rev.* **46**, 618 (1934)
- A. Szabo, N. S. Ostlund, *Modern Quantum Chemistry*, Dover
- Pople, Krishnan, Schlegel, Binkley, *Int. J. Quantum Chem. Symp.* **13**, 225
  (1979)
- Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* (response /
  gradient chapters)

## frozen-core-mp2-h2o — Frozen-core RMP2, H₂O / 6-31G* {#frozen-core-mp2-h2o}

Closed-shell MP2 with the lowest \(N_{\mathrm{frozen}}\) occupied MOs excluded
from the correlation sum (PySCF `mp.MP2(mf, frozen=N)` convention).

### Theory

Core orbitals contribute little to valence chemistry but cost the same
\(O(N^5)\) terms. Freezing the O 1s on water is the textbook frozen-core demo:
\(E_{\mathrm{corr}}\) rises by ~2.4 mHa relative to full RMP2 on the same
geometry/basis.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs};  // 6-31G*
rhf.set_convergence(1e-12);
cpu::scf::MP2<cpu::scf::RHF> mp_corr{rhf};
mp_corr.set_frozen(1);   // freeze lowest occupied spatial MO (O 1s)
const cpu::scf::MP2Result mp = mp_corr.calc_energy(frame);
```

### Results

#### Accuracy vs PySCF 2.14.0

Water geometry; cart 6-31G\*; frozen=1.

| Quantity | Pin (Ha) | Tol |
| -------- | -------: | --- |
| \(E_{\mathrm{RHF}}\) | −76.010504988257 | 1e-8 |
| \(E_{\mathrm{corr}}\) (frozen) | **−0.186119540118** | **1e-6** |
| \(E_{\mathrm{tot}}\) | **−76.196624528375** | **1e-6** |

Unfrozen RMP2 \(E_{\mathrm{corr}}\approx -0.18852\) Ha on the same setup.

#### Speed

| Calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r\) |
| ---- | ---------------------: | -------------------: | ----: |
| `mp2` | 3.10 s | 0.23 s | **0.073** |

## scs-mp2-h2o-sto3g — SCS-MP2, H₂O / STO-3G {#scs-mp2-h2o-sto3g}

Spin-component-scaled MP2 (Grimme): scale opposite-spin and same-spin
correlation channels separately.

$$ E_{\mathrm{SCS}} = \tfrac{1}{3} E_{\mathrm{SS}} + 1.2\, E_{\mathrm{OS}}. $$

### Theory

Plain RMP2 overbinds same-spin correlation for many organic systems. SCS-MP2
is a cheap empirical reweighting of channels already available after the MP2
amplitudes — no extra \(O(N^5)\) cost beyond RMP2.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
cpu::scf::MP2<cpu::scf::RHF> mp_corr{rhf};
mp_corr.set_spin_scaling(1.2, 1.0 / 3.0);
const cpu::scf::MP2Result mp = mp_corr.calc_energy(frame);
```

### Results

#### Accuracy vs PySCF 2.14.0

| Quantity | Pin (Ha) | Tol |
| -------- | -------: | --- |
| \(E_{\mathrm{OS}}\) (unscaled) | −0.033515820085 | 1e-6 |
| \(E_{\mathrm{SS}}\) (unscaled) | −0.002029831562 | 1e-6 |
| plain \(E_{\mathrm{corr}}\) | −0.035545651647 | 1e-6 |
| **SCS \(E_{\mathrm{corr}}\)** | **−0.040895594623** | **1e-6** |

#### Speed

| Calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r\) |
| ---- | ---------------------: | -------------------: | ----: |
| plain `mp2` | 2.05 s | 0.026 s | **0.012** |

## ump2-o2-sto3g — UMP2, triplet O₂ / STO-3G {#ump2-o2-sto3g}

Unrestricted Møller–Plesset second-order correlation on a UHF reference.

### Theory

Closed-shell RMP2 assumes a restricted HF reference. Open-shell
singlets/triplets need **UMP2**: spin-orbital second-order perturbation theory
on **UHF** orbitals, with same-spin and opposite-spin channels (unprojected;
residual \(\langle S^2\rangle\) contamination is accepted as in raw PySCF
`mp.UMP2`).

$$ E_{\mathrm{corr}}^{\mathrm{UMP2}} = E_{\mathrm{SS}} + E_{\mathrm{OS}}, \qquad
   E_{\mathrm{tot}} = E_{\mathrm{UHF}} + E_{\mathrm{corr}}. $$

### Practice

After the ROHF warm-start of the common setup:

```cpp
const cpu::scf::MP2Result mp =
    cpu::scf::MP2<cpu::scf::UHF>{uhf}.calc_energy(frame, &guess);   // e_corr, e_tot [Ha]
```

Read the unscaled same-spin and opposite-spin energies from
`mp.e_corr_ss` and `mp.e_corr_os` in Hartree. Allow space for a dense
four-index tensor if the screened UHF integrals fail the error bound
after refinement. The UHF solution stays unchanged.

To time a complete call from a common density, build `atv_perf` with
`ATV_BUILD_HF=ON` and `ATV_BUILD_BENCHMARKS=ON`. From the build directory run

```bash
bin/atv_perf run --case scf.ump2-cpu --variant warm --size 13 --threads 2 --warmup 1 --repeats 5 --json -
```

Size counts water molecules in a singly charged chain. The initial
density preparation is outside the samples. See the
[PySCF comparison protocol](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/mp2/REFERENCE.md#water-chain-timing)
for the alternating two-program measurement.

### Results

#### Accuracy vs PySCF 2.14.0

| Quantity | Pin (Ha) | Tol |
| -------- | -------: | --- |
| \(E_{\mathrm{UHF}}\) | −147.633946785450 | 1e-8 |
| \(E_{\mathrm{corr}}\) (UMP2) | **−0.096393144130** | **1e-6** |
| \(E_{\mathrm{tot}}\) | **−147.730339929580** | **1e-6** |

#### Speed

| Calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r\) |
| ---- | ---------------------: | -------------------: | ----: |
| `ump2` | 2.51 s | 0.57 s | **0.23** |

## ump2-grad-o2-sto3g — UMP2 analytic gradient, triplet O₂ / STO-3G {#ump2-grad-o2-sto3g}

### Summary

Analytic nuclear forces on the **total UMP2 energy**
\(E_{\mathrm{UHF}} + E_{\mathrm{corr}}\) for high-spin triplet O₂ with
Cartesian STO-3G, via `MP2<UHF>::calc_forces`. Forces return as `GradientResult`
([eV/Å]); the pin is in Ha/Bohr. UHF is warm-started
from ROHF densities as in [`ump2-o2-sto3g`](#ump2-o2-sto3g). Oracle: PySCF
`mp.UMP2(...).nuc_grad_method().kernel()`.

### Method

**Reference.** UMP2 is second-order Møller–Plesset perturbation theory in spin
orbitals on the UHF reference (unprojected). No frozen core.

\[
E_{\mathrm{UMP2}} = E_{\mathrm{UHF}} + E_{\mathrm{corr}}^{\mathrm{UMP2}},
\qquad
E_{\mathrm{corr}}^{\mathrm{UMP2}} = E_{\mathrm{SS}} + E_{\mathrm{OS}}.
\]

**Gradient composition.** Analytic UMP2 nuclear gradient (Pople / Helgaker
response form; PySCF `pyscf.grad.ump2`):

- Spin-resolved **Lagrangian 1-RDM** (unrelaxed MP2 density plus
  orbital-response Z-vector on the unrestricted \(A+B\) coupling blocks).
- **Non-separable 2-RDM** from the \(T_2\) amplitudes.
- Contraction of those densities with **skeleton integral derivatives**
  (\(\partial h/\partial R\), \(\partial S/\partial R\), \(\partial(ij|kl)/\partial R\)).

Both Atomiverse and PySCF deliver **analytic** UMP2 gradients; agreement to
\(\sim 10^{-6}\)–\(10^{-8}\) Ha/Bohr is expected on the minimal system.
Missing response or 2-RDM terms typically fail by \(\ge 10^{-3}\) Ha/Bohr.

Use a canonical, all-electron UHF reference with Cartesian AOs and leave
both spin scales at one for this gradient.

### Implementation

After the ROHF warm-start of the common setup:

```cpp
const cpu::scf::GradientResult res =
    cpu::scf::MP2<cpu::scf::UHF>{uhf}.calc_forces(frame, &guess);
// res.forces(A, d) in eV/Å; res.energy total UMP2 [eV]
// Ha/Bohr: -units::convert(f, Force::eVPerAngstrom, Force::HartreePerBohr)
// (sign: GradientResult stores forces = −∇E)
```

### Validation (vs PySCF)

Oracle: `m2 = mp.UMP2(mf).run(); m2.nuc_grad_method().kernel()`. Energy pins are
those of [`ump2-o2-sto3g`](#ump2-o2-sto3g):

| Quantity | Pin [Ha] | Notes |
| -------- | -------: | ----- |
| \(E_{\mathrm{UHF}}\) | −147.633946785450 | |
| \(E_{\mathrm{corr}}\) (UMP2) | −0.096393144130 | |
| \(E_{\mathrm{UMP2}}\) | −147.730339929580 | \(E_{\mathrm{UHF}}+E_{\mathrm{corr}}\) |

Analytic gradient \(\partial E/\partial R\) [Ha/Bohr] (collinear diatomic on
\(z\); \(x,y\) ~0):

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| O (0) | 0 | 0 | **+1.665132663664e−01** |
| O (1) | 0 | 0 | **−1.665132663664e−01** |

| Check | Tol | Notes |
| ---- | --: | ----- |
| Element-wise \(\lvert g_{\mathrm{ATV}} - g_{\mathrm{PySCF}}\rvert\) | **\(1\times 10^{-5}\)** Ha/Bohr | expected match \(\sim 10^{-6}\)–\(10^{-8}\) |
| Translational invariance \(\lvert\sum_A g_A\rvert_{\max}\) | **\(1\times 10^{-8}\)** Ha/Bohr | \(\sum_A g_A \approx 0\) to \(\sim 10^{-15}\) on pin |

Why \(1\times 10^{-5}\) Ha/Bohr: it covers packing / AO-slice assembly noise
without masking a missing Z-vector or 2-RDM term (those errors are typically
\(\ge 10^{-3}\) Ha/Bohr).

### Performance

One thread, median of 3 runs.

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `ump2_grad` (UHF + UMP2 + analytic grad) | **0.296** | **0.404** | **1.37** |

The ATV time includes the ROHF warm-start; the PySCF side is
UHF + UMP2 + `nuc_grad_method` only.

### Selecting the UHF solution

Use the same ROHF densities for the energy and gradient. A cold start can
lead to a different stationary point and change both results.

### References

- PySCF `pyscf.grad.ump2`; `mp.UMP2`

## romp2-o2-sto3g — ROMP2, triplet O₂ / STO-3G {#romp2-o2-sto3g}

### Orbital conventions

ROHF has a spin-pure reference with one set of spatial orbitals \(C\).
For triplet oxygen \(n_\alpha=9\) and \(n_\beta=7\). The coupled Roothaan
operator determines the reference orbitals. Correlation uses the physical
spin Focks \(F_\sigma=h+J[P_\alpha+P_\beta]-K[P_\sigma]\).

The default uses \(\varepsilon_p^\sigma=(C^T F_\sigma C)_{pp}\)
in the unprojected doubles sum, with \(E_1=0\). For semicanonical ROMP2,
partition \(C\) separately for each spin. Singly occupied orbitals belong
to the occupied block for α and the virtual block for β. Diagonalize the
occupied and virtual blocks of \(C^T F_\sigma C\) separately to obtain
eigenvalues \(\varepsilon^\sigma\) and rotations \(U_o^\sigma,U_v^\sigma\).
Rotating within each space preserves both spin densities and the reference
energy. Use the rotated orbitals for all three spin combinations of the
doubles integrals \((ia|jb)\), with denominator
\(d_{ia}^\sigma+d_{jb}^\tau\), where \(d_{ia}^\sigma=\varepsilon_i^\sigma-\varepsilon_a^\sigma\).

The occupied–virtual coupling can survive ROHF convergence for each spin.
It gives a single, noniterative energy correction

$$
B^\sigma=(C_v^\sigma U_v^\sigma)^T F_\sigma (C_o^\sigma U_o^\sigma),
\qquad E_1=\sum_{\sigma ia}\frac{|B_{ai}^\sigma|^2}{d_{ia}^\sigma}.
$$

The spin scales weight doubles only. `e_corr_os`, `e_corr_ss` and
`e_corr_singles` report the raw terms in Hartree.

$$
E_{\rm corr}=c_{\rm OS} E_{\rm OS}+c_{\rm SS} E_{\rm SS}+E_1,\qquad
E_{\rm tot}=E_{\rm ROHF}+E_{\rm corr}.
$$

Empty spaces contribute zero. Single-excitation denominators must be
finite and strictly negative. In the closed-shell limit singles vanish
and the result reduces to RMP2. ROMP2 requires all electrons and
four-center integrals. Semicanonical ROMP2 provides energy only. The spin rotations cost
\(O(N^3)\) alongside the \(O(N^5)\) doubles transform.

### Validation

PySCF 2.15.1 gives these results for the STO-3G example above with an
absolute comparison tolerance of \(10^{-8}\) Ha. The diagonal control uses
`mp.UMP2(rohf).set(exclude_t1=True)`. Semicanonical results use
`mp.ROMP2(rohf)` with singles. Disabling singles there retains the rotated
doubles and therefore cannot recover the diagonal control.

| Energy (Ha) | Diagonal | Semicanonical |
| --- | ---: | ---: |
| ROHF | −147.632166990682 | −147.632166990682 |
| Opposite spin | −0.049706974210 | −0.049970249075 |
| Same spin | −0.047011742173 | −0.046841489907 |
| Singles | 0 | −0.001072085691 |
| Correlation | −0.096718716383 | −0.097883824673 |
| Total | −147.728885707065 | −147.730050815355 |

The Cartesian 6-31G checks cover OH, triplet O₂ and closed-shell water.
For the semicanonical method see Knowles, Andrews, Amos, Handy and Pople,
*Chem. Phys. Lett.* **186**, 130 (1991).

## mp3-h2-sto3g — RMP3, H₂ / STO-3G {#mp3-h2-sto3g}

### Summary

Canonical closed-shell third-order Møller–Plesset (RMP3) correlation energy on
a converged RHF reference: \(E_{\mathrm{corr}}=E^{(2)}+E^{(3)}\). A cheap
post-HF step beyond MP2 when a full CCSD is not required. The pin rebuilds Szabo–Ostlund / Psi4NumPy
diagrams on PySCF RHF orbitals.

### Method

- **Second order** (same as canonical RMP2 doubles):

$$
t_{ij}^{ab}=\frac{\langle ij\|ab\rangle}{D_{ijab}},\qquad
E^{(2)}=\frac14\sum_{ijab} t_{ij}^{ab}\,\langle ij\|ab\rangle,
$$

with \(D_{ijab}=\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b\) and
antisymmetrized spin-orbital integrals \(\langle pq\|rs\rangle\).

- **Third order:** residual \(u_{ijab}\) from ladder + ring (and partner)
  diagrams; \(E^{(3)}=\frac14\sum_{ijab} t_{ij}^{ab}\,u_{ijab}\). The spatial
  reduction of the same diagrams is the Psi4NumPy / Szabo–Ostlund 12-diagram
  sum used by the pin.
- **Total:**

$$
E_{\mathrm{corr}}^{\mathrm{MP3}}=E^{(2)}+E^{(3)},\qquad
E_{\mathrm{tot}}=E_{\mathrm{RHF}}+E_{\mathrm{corr}}.
$$

The closed-shell H₂ example correlates both electrons. Pass the number
of occupied orbitals to freeze to `MP3::set_frozen` and check `MP3Result::frozen`
after the run. The pin uses `frozen=0`.

The \(E^{(2)}\) of the oracle cross-checks `mp.MP2` to machine precision.

### Implementation

```cpp
ATV::cpu::scf::RHF rhf{ATV::cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(100);
const ATV::cpu::scf::MP3Result mp3 =
    ATV::cpu::scf::MP3<ATV::cpu::scf::RHF>{rhf}.calc_energy(frame);
// mp3.e_corr_mp2, mp3.e_corr_mp3, mp3.e_corr, mp3.e_tot [Ha]
// rhf.energy() = E_RHF [Ha] after the internal fresh SCF
```

| Path | Role |
| ---- | ---- |
| `post_hf.h` | `MP3<Method>` |
| `mp3.h` | `MP3Result` public POD |
| `mp3_pack.h` | private `mp3_energy` |
| `src/cpu/scf/mp3.cpp` | spin-orbital doubles residual kernel |

### Validation (vs PySCF)

| Quantity | Pin (Ha) | Tol | Notes |
| -------- | -------: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396 | 1e-7 Ha | reference consistency |
| \(E^{(2)}\) (RMP2) | −0.013138073590 | 1e-6 Ha | matches `mp.MP2` |
| \(E^{(3)}\) | −0.004836072637 | 1e-6 Ha | |
| \(E_{\mathrm{corr}}=E^{(2)}+E^{(3)}\) | **−0.017974146227** | **1e-6 Ha** | |
| \(E_{\mathrm{tot}}^{\mathrm{MP3}}\) | −1.134733453623 | 1e-6 Ha | |

Cross-check (same geom/basis): FCI/CISD correlation −0.020524527092 Ha
(PySCF `fci.FCI` / `ci.CISD`); MP3 recovers ~87.6% of the correlation and
lies between MP2 and FCI.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | -------------------------: | -----------------------: | ----: | ------ |
| `mp3` (H₂ / STO-3G) | 0.01602 | 0.01241 | **0.774** | Median of 5; one thread; PySCF = RHF + diagram sum |

### Limitations

The full AO integral tensor requires storage proportional to the fourth
power of the basis size. The H₂ example has just one occupied spatial
orbital.

### References

- Szabo–Ostlund Table 6.2 / pp. 364–368 (third-order diagrams)
- Psi4NumPy `Moller-Plesset/MP3.py` (spatial diagram reduction used by the pin)

## RMP4(SDTQ) on water in STO-3G {#mp4-h2-sto3g}

Use `atv.scf.MP4(rhf)` for the fourth-order correlation energy of a
closed-shell molecule with canonical RHF orbitals and full integrals.
Each call solves RHF afresh. The subsequent perturbation calculation
has no iterative convergence threshold and provides energies only.

```python
import atomiverse as atv
import molpy
import numpy as np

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
rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.set_threads(1)
rhf.set_init_guess("hcore")
rhf.set_diis(8, start=1)
rhf.set_damping(0.0)
rhf.set_convergence(1e-12, residual=1e-8)
mp4 = atv.scf.MP4(rhf)
mp4.set_frozen(1)
result = mp4.calc_energy(frame)
print(rhf.energy(), result.e_corr, result.e_tot)
print(result.e_corr_s, result.e_corr_d, result.e_corr_t, result.e_corr_q)
```

In C++ use `ATV::cpu::scf::MP4<ATV::cpu::scf::RHF> mp4{rhf}` and
`mp4.calc_energy(frame)`. The default correlates all electrons.
`set_frozen(n)` excludes the lowest `n` doubly occupied spatial orbitals
after SCF. The result records `frozen`. Freezing all occupied orbitals
or having no virtual orbitals gives zero correlation. Active excitation
denominators must be finite and strictly negative.

The read-only Python `MP4Result` gives energies in Hartree. Add
`e_corr_mp2`, `e_corr_mp3` and `e_corr_mp4` to obtain `e_corr`.
Adding that to `rhf.energy()` gives `e_tot`. The Frame receives this
total in its own energy units (eV here).

### Fourth-order channels

Let \(\Delta_I\) be the sum of hole energies minus the sum of particle
energies, \(R_I=1/\Delta_I\) off the reference and \(R_0=0\).
With \(W=H-H_{00}+\mathrm{diag}(\Delta)\), first-order doubles
\(t=RH|0\rangle\) and \(u=Wt\), intermediate normalization gives

$$
E^{(2)}=u_0,\qquad E^{(3)}=\langle t|u\rangle,\qquad
E^{(4)}=\sum_{I\ne0}u_I^2/\Delta_I - E^{(2)}\|t\|^2.
$$

Group the sum by excitation rank into singles, doubles, triples and
quadruples. Assign the normalization subtraction to Q. The rank-four
term cancels disconnected contributions between separated molecules.
H₂ has no triple or quadruple excitations, so a two-electron check
alone misses this cancellation.

For the spatial calculation set singles to zero and doubles to \(xt\)
in the restricted CCSD Jacobi equations (Hirata et al., Eqs. 35–36).
The doubles output is exactly \(B(x)=t+xb+x^2q\). Its odd part at
\(x=\pm1\) gives second-order doubles \(b\). The even part minus
\(t\) gives \(q\). Complementary double denominators add to the
quadruple denominator, so the rank-four wavefunction at second order
is \(T_2^2|0\rangle/2\). Projecting the similarity transform onto
doubles gives the quadratic numerator
\(P_2(WT_2^2/2-E^{(2)}T_2)|0\rangle\).
Contracting \(b\) and \(q\) with \(2(ia|jb)-(ib|ja)\) gives
\(E^{(3)}\) and Q respectively. The singles output at \(x=1\)
and \(b\) give S and D through the denominator-weighted spin sums.
The squared leading triples moment gives T. This costs up to
\(O(N^7)\) work and \(O(N^4)\) storage for \(N\) orbitals.

### Validation

For the geometry above the PySCF 2.15.1 determinant Hamiltonian action
gives −75.0110879396733 Ha for all electrons and −75.01100879499842 Ha
with one frozen orbital. The test checks each channel and order separately
within an absolute \(10^{-8}\) Ha. Both RHF calculations use an energy
threshold of \(10^{-12}\) Ha and a residual threshold of \(10^{-8}\)
for the Frobenius norm of the orthonormal commutator in Atomiverse
and the orbital gradient norm in PySCF.

For H₂ at 0.74 Å, the all-electron test checks the PySCF 2.14.0 RHF
energy within \(10^{-7}\) Ha and each perturbation order, the correlation
energy and the total within \(10^{-6}\) Ha. The fourth-order increment
is −0.001711078792 Ha, giving −0.019685225019 Ha of correlation and
a total energy of −1.136444532416 Ha.

- R. Krishnan, M. J. Frisch and J. A. Pople, *J. Chem. Phys.* **72**, 4244 (1980).
- R. J. Bartlett, *Annu. Rev. Phys. Chem.* **32**, 359 (1981).
- S. Hirata et al., *J. Chem. Phys.* **120**, 2581 (2004).

## Occupied Slater and Yukawa matrix elements

After a molecular RHF calculation, use `atv.scf.F12Pairs(rhf, zeta).run()`
to evaluate two unscaled operators on the occupied spatial orbitals.
The finite positive exponent \(\zeta\) is in inverse Bohr. The result
owns two read-only arrays of shape `(o, o, o, o)` for \(o\) occupied
orbitals, in chemists' order \((ij|kl)\). The orbitals \(i,j\) are at
electron 1 and \(k,l\) at electron 2.

- `slater` contains \(R_\zeta=\exp(-\zeta r_{12})\), dimensionless.
- `yukawa` contains \(Y_\zeta=\exp(-\zeta r_{12})/r_{12}\), in Hartree.

Python retains the reference. In C++, keep the `RHF` alive while using
`F12Pairs`. Each call reads the latest converged result, so repeat
`rhf.calc_energy(frame)` after changing the geometry. The analysis requires
integer occupations and leaves both the reference and Frame energy alone.

This example contracts the bare Yukawa and kinetic contributions of the
fixed-amplitude ansatz at two exponents. For each ordered pair, the direct
and exchange entries are \(J=W_{iijj}\) and \(K=W_{ijji}\).
The kinetic term uses \(R_{2\zeta}\). The sum omits projector, orbital-energy,
complementary auxiliary basis and MP2 contributions and is insufficient
to give an MP2-F12 energy.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.11, -0.07]))
atoms.insert("y", np.array([0.0, 0.76, -0.73]))
atoms.insert("z", np.array([0.0, 0.59, 0.63]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = atv.scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
rhf.set_init_guess("hcore")
rhf.set_convergence(1e-12, residual=1e-11)
rhf.calc_energy(frame)
for zeta in (0.5, 1.0):
    y = atv.scf.F12Pairs(rhf, zeta).run().yukawa
    r = atv.scf.F12Pairs(rhf, 2 * zeta).run().slater
    v = -(5 * np.einsum("iijj", y) - np.einsum("ijji", y)) / (4 * zeta)
    b = (7 * np.einsum("iijj", r) + np.einsum("ijji", r)) / 32
    print(zeta, v, b)  # inverse Bohr, Hartree, Hartree
```

The two operators share Gaussian product centers and Hermite derivatives.
For product exponents \(p,q\) and centers \(P,Q\), let
\(\rho=pq/(p+q)\), \(T=\rho|P-Q|^2\) and \(U=\zeta^2/(4\rho)\).
The Yukawa radial moments are
\(F_m=\int_0^1 x^{2m}\exp[-Tx^2-U(x^{-2}-1)]\,dx\).
Differentiation with respect to \(-\zeta\) gives the Slater moments
\(\zeta(F_{m-1}-F_m)/(2\rho)\). The implementation uses a series near
coincidence and integrates positive weights directly for strong damping.
The in-memory transform stores two square matrices of
\(n(n+1)/2\) Cartesian pairs for \(n\) Cartesian basis functions.
Allow quartic memory and up to fifth-order work for the transformation.

When comparing different RHF solves, individual entries depend on the
choice of orbitals within nearly degenerate spaces. Compare the two
contracted sums above for a rotation-invariant check. For tight, distant
Gaussian densities, the dimensionless separation \(T\) can be very large.
An independent check uses two normalized spherical Gaussian densities
of exponents \(p,q\) separated by \(d\). With \(a=\sqrt U\),
\(b=\sqrt{\rho}\,d\) and
\(E_\pm=\exp(U\pm 2ab)\operatorname{erfc}(a\pm b)\), their direct
elements for \(d>0\) are
\(Y=(E_- - E_+)/(2d)\) and
\(R=(E_- + E_+)/2-\zeta Y/(2\rho)\).
Both decay with separation even for very tight core functions.

### Projected linear and bare kinetic terms

For a full-rank Cartesian molecular reference without ghosts, use
`pair_terms(auxiliary)` to include both projector corrections to the
linear term. The following uses the water Frame above. All five
properties are in Hartree.

```python
hf = atv.scf.RHF("6-31G", tol=1e-12, max_iter=200)
hf.set_init_guess("hcore")
hf.set_diis(8, 1)
hf.set_convergence(1e-12, residual=1e-10)
hf.calc_energy(frame)
terms = atv.scf.F12Pairs(hf, 1.0).pair_terms("STO-3G")
print(terms.yukawa, terms.kinetic, terms.orbital, terms.complement)
print(terms.total)
```

The Cartesian auxiliary functions \(A\) are projected against **all**
orbitals \(O\) using \(L=C C^T S_{OA}\), where \(C\) is the square RHF
coefficient matrix. Diagonalizing \(S_{AA}-S_{AO}L\) and retaining
eigenvalues above \(10^{-8}\) gives the complementary auxiliary basis
(CABS) \((A-OL)U\lambda^{-1/2}\). An empty complement raises an error.

Write \(v=1/r_{12}\) and
\(D_{ijpq}=R_{\zeta,ipjq}(5v_{ipjq}-v_{jpiq})/(4\zeta)\).
The orbital correction sums \(D\) over occupied \(i,j\) and all
orbital \(p,q\). The complementary correction sums \(2D\) over
occupied \(i,j,p\) and complementary \(q\), since either electron
can occupy the complement. Only one auxiliary index is needed.
The sum of both corrections, the bare Yukawa term and the bare kinetic
term above gives `total`. It omits the remaining quadratic terms and
conventional MP2. The packed transforms take quartic storage and up to
fifth-order work in the combined basis size.

For the fixed-amplitude convention see
[the F12 formulation](https://doi.org/10.1002/jcc.21825) and
[its implementation](https://doi.org/10.1063/1.4818753).
