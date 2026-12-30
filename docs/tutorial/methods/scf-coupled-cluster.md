# Coupled cluster (CCSD, CCSD(T), CC2)

Coupled-cluster theory writes the correlated wavefunction as an exponential
of excitation operators on a single closed-shell RHF determinant
\(\lvert\Phi_0\rangle\):

\[
\lvert\Psi_{\mathrm{CCSD}}\rangle = e^{T_1+T_2}\lvert\Phi_0\rangle,\qquad
E_{\mathrm{CCSD}} = \langle\Phi_0\rvert H e^{T}\lvert\Phi_0\rangle_{\mathrm{c}},
\quad
E_{\mathrm{corr}} = E_{\mathrm{CCSD}} - E_{\mathrm{RHF}}.
\]

The public entry points are post-HF objects that bind a concrete RHF and drive
a fresh SCF on it (`cpu/scf/post_hf.h`, mirroring `pyscf.cc.CCSD(mf)`):

- `cpu::scf::CCSD<RHF>{rhf}` —
  `cpu::Driver<cc::Phase>` (`update → mix → energy → check`). See
  [Call](#call). The EOM members are documented in
  [scf-eom-cc.md](scf-eom-cc.md).
- `cpu::scf::CC2<RHF>{rhf}` —
  `cpu::Driver<cc::Phase>` (`update → mix → energy → check`). `eom_cc2`
  roots are [`eom-cc2-h2`](scf-eom-cc.md#eom-cc2-h2).

### Python energy

For H₂ at 0.74 Å, supply a molpy Frame in electronic units and a
closed-shell RHF reference. The Python energy method
correlates every occupied orbital by default.

```python
import molpy
import numpy as np
from atomiverse import scf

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

rhf = scf.RHF("STO-3G", tol=1e-12)
method = scf.CCSD(rhf)
method.set_convergence(1e-10)  # the default
result = method.calc_energy(frame)
print(rhf.energy(), result.e_corr, result.e_tot)  # Hartree
print(result.iterations, method.converged(), frame.meta["energy"])  # total in eV
```

Each call runs RHF afresh and publishes the correlated total (about
−1.137284 Ha here) in Frame units. `set_diis(0)` leaves plain Jacobi updates.
The amplitude tolerance bounds the largest absolute change before mixing.
Exhausting the iteration cap raises `ValueError`. With no virtual orbitals,
the correlation energy and amplitude iteration count are both zero.

### One- and two-body densities

Use the H₂ frame above to obtain both reduced density matrices from one solve.

```python
import atomiverse as atv

cc = atv.scf.CCSD(atv.scf.RHF("STO-3G", tol=1e-12))
cc.set_convergence(1e-11)
state = cc.calc_density(frame)
d, gamma = state.rdm1, state.rdm2
print(state.e_tot, state.e_corr, d.shape, gamma.shape)
print(state.t_residual, state.lambda_residual)
```

The dimensionless, spin-summed arrays use the working AO basis. Each access
returns an independent NumPy copy. For overlap \(S\), \(\mathrm{Tr}(SD)=N\).
The chemist ordering of \(\Gamma_{pqrs}\) gives the total energy in Hartree as
\(E_\mathrm{nuc}+\mathrm{Tr}(hD)+\frac12\sum_{pqrs}(pq|rs)\Gamma_{pqrs}\).
Reversing both pairs preserves the tensor. Reversing just one generally changes it.

The calculation keeps canonical molecular RHF orbitals fixed and solves for
amplitude response only. For \(L=E+\lambda^T R\), stationarity gives
\(J^T\lambda=-\partial E/\partial T\). Differentiating the same Lagrangian
with respect to the one- and two-electron integrals yields both densities.
The implementation absorbs singles into different bra and ket orbital factors,
then differentiates the doubles contractions in reverse order. This costs
\(O(n^6)\) per iteration and \(O(n^4)\) memory for \(n\) basis functions.
It includes neither orbital response nor triples.

Use an unshifted, all-electron reference with exact integrals. Set
`cc.set_frozen(k)` to exclude the lowest \(k\) occupied orbitals from
correlation while retaining at least one. Both densities include every electron.
Without virtual orbitals the result is the determinant density. The reported
norms cover singles and one triangle of doubles in occupied–virtual pair order.
The right solve also requires energy changes below \(10^{-12}\) Ha.
A failed solve raises `ValueError` before publishing the total in Frame units.

### Fixed pair natural orbitals

Use a dimensionless occupation threshold to restrict the virtual space of
each occupied pair. For example, continue with the Frame above.

```python
import atomiverse as atv

cc = atv.scf.CCSD(atv.scf.RHF("STO-3G", tol=1e-12))
cc.set_pno_threshold(1e-5)
print(cc.calc_energy(frame).e_corr)  # Hartree
print(cc.pno_threshold, cc.pno_ranks)
print(cc.pno_first_residual, cc.pno_residual)  # singles and doubles, Ha
```

For canonical occupied orbitals and MP2 doubles \(M_{ij}\), form
\(B=2M-M^T\) and diagonalize \(G=(M^TB+MB^T)/(1+\delta_{ij})\)
(Neese, Wennmohs and Hansen, *J. Chem. Phys.* **130**, 114108, 2009).
Columns of \(U\) have occupations strictly above the cutoff.
The fixed projector \(P=UU^T\) is shared by both pair orientations.
Ranks follow lower triangular order (00, 10, 11, …) after frozen orbitals
are removed. Zero retains all virtuals including null modes. Passing
`None` restores canonical CCSD and clears the pair diagnostics.

Start with \(PMP\). Keep all singles and their disconnected product in
the energy and residual equations. For Jacobi proposal \(J\), current
doubles \(T\) and orbital denominator \(D\), form
\(S=P[D\odot(J-T)]P\). The doubles increment is \(P(S/D)P\),
with elementwise division because projection and division need not commute.
In addition to the amplitude tolerance, both maximum absolute residuals
(singles and \(S\)) must fall below \(10^{-10}\) Ha at the accepted amplitudes.
The energy includes no correction for discarded pairs.

This energy calculation requires molecular all-electron ground-state RHF
with exact integrals. Densities, forces, triples and EOM require disabling pair domains.
The dense CCSD contractions still scale as the sixth power of system size.
Changing the occupied orbitals can change a truncated result. When an
occupation crosses the cutoff along a geometry scan, the rank changes
discretely and numerical derivatives can be unreliable.

### Call

`cpu::scf::CCSD<RHF>` is `cpu::Driver<cc::Phase>`, the same preset shape as
`cpu::md::MD`. The constructor mounts `update`, `mix`, `energy`, and
`check` with `on(phase).add`. max|Δt| is published on
`ConvergenceMetrics::residual`. `AmplitudeConverged` decides. The method
does not assign convergence. Set the iteration with `set_convergence(tol)`
(default 1e-10), `set_max_iter(n)` (100) and `set_diis(history)` (8 vectors,
at most 8). A history of 0 is Jacobi, the same fixed point. `set_frozen(n)`
excludes the lowest occupied orbitals of a closed shell. The reference
is not owned and must outlive the CCSD object. The restricted examples use a
closed-shell RHF reference. `calc_forces` with
frozen orbitals throws.

Frame in is positions [Å] and species in `kAtom_atomic_number`. `calc_energy(Frame&)` drives
the reference SCF, then overwrites `kEnergy` with the correlated total [eV].
Hartree stays on `CCSDResult`. `calc_energy(const Frame&)` writes nothing.
`calc_forces(Frame&)` overwrites `kAtom_fx` / `kAtom_fy` / `kAtom_fz` [eV/Å] and
`kEnergy` [eV], and returns `GradientResult` (forces [eV/Å], energy [eV]).
`ccsd_t(Frame&)` returns `CCSDTResult` [Hartree]. An outer driver that
mounts CCSD with `on(phase).add` accumulates `kEnergy`, and accumulates
`kAtom_f*` when the parent requests forces.

```cpp
cpu::Frame frame(2);  // positions [Å], species in kAtom_atomic_number
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-12};
cpu::scf::CCSD<cpu::scf::RHF> ccsd{rhf}; // tol 1e-10, 100 iterations, DIIS of 8
const cpu::scf::CCSDResult energy = ccsd.calc_energy(frame); // overwrite kEnergy [eV]
double e_ev = frame.meta.get(kEnergy);               // correlated total [eV]
double e_ha = energy.e_tot;                          // Hartree
bool ok = ccsd.converged();                          // Criterion verdict

const cpu::scf::GradientResult grad = ccsd.calc_forces(frame);
// grad.forces [eV/Å], grad.energy [eV]; frame kAtom_f* and kEnergy overwritten
```

With RHF, `CCSD::calc_energy` and `CC2::calc_energy` solve the closed-shell **spatial-orbital**
amplitude equations (\(n_o^2 n_v^2\) storage) with amplitude DIIS. CC2's
doubles residual is the `cc.cc2` branch of `rccsd.update_amps` (full
singles; \(T_2\) at most linear in \(T_2\)). Restricted [EOM-EE-CCSD](scf-eom-cc.md#eom-ee-ccsd)
uses the same spatial amplitudes and integrals to compute singlet excitations.
EOM-CC2 and spin-flip CCSD use spin-orbital intermediates (Gauss & Stanton
1995, Table III).

For a standalone energy with an unshifted, all-electron reference, compile
this H₂ example as CUDA C++20 with the repository root on the include
path. Link it to `atomiverse` built with HF enabled.

```cpp
#include "atomiverse/cuda/scf/ccsd.cuh"
#include "examples/cpp/molecules.h"
#include <cstdio>

int main() {
    auto frame = examples::h2();
    ATV::cuda::scf::RHF reference{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
    ATV::cuda::scf::CCSD method{reference};
    const auto result = method.calc_energy(frame);
    std::printf("Total energy %.12f Ha\n", result.e_tot);
}
```

Call `method.set_diis(0)` for Jacobi. All electrons are correlated. The result reports energies in Hartree and
the mutable Frame receives the total in run units. H₂ gives about
−1.13728383449 Ha. See [`scf/coupled-cluster/ccsd-cuda.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/coupled-cluster/ccsd-cuda.cpp)
for the PySCF 2.15.1 checks on H₂ and water and the analytic helium limit. See the
[roadmap](../../roadmap/post-hf.md) for requirements.

Restricted CUDA CCSD accepts at most **215 Cartesian atomic orbitals**. For a basis
of size \(N\), the dense electron repulsion integrals require \(N^4\)
entries, and their count must fit in a signed 32-bit integer. The RHF
reference checks the Cartesian count even when using spherical functions.

If the reference has virtual orbitals, the CCSD workspace and temporary
storage for reductions must together fit within **80% of the GPU memory
still free** after reference setup. If the calculation exceeds either
limit, use a smaller basis or system.

## Common setup and oracle

- **Oracle:** PySCF **2.14.0**; see [External References](../appendix-pyscf-oracle.md). SCF `conv_tol=1e-12`, Cartesian AOs
  (`cart=True`; engine-neutral for STO-3G).
- **H₂:** H(0,0,0); H(0,0,0.74) Å, charge 0, singlet,
  STO-3G; 2 AO, 1 occupied + 1 virtual spatial MO; \(T_1 \approx 0\) by
  symmetry.
- **H₂O:** O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) Å, charge 0, singlet, STO-3G; molecule in the yz-plane.
- **Frame:** Z = 1 (H) / 8 (O), `Box::cubic(20)`; RHF `tol = 1e-12`,
  `max_iter = 100` (200 for the gradient).
- **Tolerance:** energies \(10^{-6}\) Ha vs the pin.
- **Build:** a CPU build with `-DATV_BUILD_HF=ON`.
- **Timing:** \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) on one thread, median
  of three or more runs. Startup dominates these minimal systems.
- **Scope of these examples:** single-reference, closed-shell RHF, canonical MO integrals without DF/CD/F12. For pair domains,
  see the [post-HF](../../roadmap/post-hf.md) and
  [excited states](../../roadmap/excited-states.md) roadmaps.

## References

- J. F. Stanton, J. Gauss, J. D. Watts, R. J. Bartlett, *J. Chem. Phys.*
  **94**, 4334 (1991). DOI [10.1063/1.460620](https://doi.org/10.1063/1.460620)
- J. Gauss, J. F. Stanton, *J. Chem. Phys.* **103**, 3561 (1995) (Table III
  intermediates)

## ccsd-h2-sto3g — CCSD, H₂ / STO-3G {#ccsd-h2-sto3g}

### Summary

Closed-shell **CCSD** correlation energy on H₂ / STO-3G. On this
two-electron system CCSD coincides with FCI in the basis (to
\(\sim 10^{-11}\) Ha).

### Scope

- Energy only — no \(\Lambda\) equations, no 1-RDM/2-RDM; forces are
  [`ccsd-grad-h2o-sto3g`](#ccsd-grad-h2o-sto3g), perturbative triples
  [`ccsd-t-h2o-sto3g`](#ccsd-t-h2o-sto3g), EOM-EE
  [`eom-ee-ccsd`](scf-eom-cc.md#eom-ee-ccsd).
- No higher \(T_n\); full MO \(O(N^6)\) path.

### Implementation

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(100);

const cpu::scf::CCSDResult ccsd =
    cpu::scf::CCSD<cpu::scf::RHF>{rhf}.calc_energy(frame);
// ccsd.e_corr, ccsd.e_tot [Ha]; ccsd.converged; ccsd.iterations
// rhf.energy() = E_RHF [Ha] after the internal RHF
```

| Path | Role |
| ---- | ---- |
| `post_hf.h` | `CCSD<Method>` |
| `ccsd.h` | Public `CCSDResult` |
| `internal/ccsd_spatial.h` | Spatial residual / energy, one step |
| `internal/ccsd_pack.h` | Private spin-orbital form for EOM-CC2 and spin-flip CCSD |

### Validation (vs PySCF)

CCSD oracle: `pyscf.cc.CCSD(mf)`, `conv_tol=1e-12`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CCSD) | **−0.020524527092106 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CCSD) | **−1.137283834488532 Ha** | **\(10^{-6}\) Ha** | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `ccsd` (H₂/STO-3G) | 0.0482 | 0.0153 | **0.317** |

### Limitations

The H₂ example uses a restricted reference. For open-shell ground-state
energies, pass a UHF reference to CCSD as in the
[triplet O₂ example](../../api/electronic.md#uccsd-ground-state-energy).
For density-fitted UCCSD, select `"JK"` on the molecular UHF reference.
The solver transforms each whitened auxiliary matrix into the two orbital
bases as \(B^s_P = C_s^T B_P C_s\). It rebuilds the physical Fock matrix
at the accepted density and uses its diagonal in the amplitude denominators.
The same fit supplies the correlation integrals.

In the Gauss–Stanton equations (J. Chem. Phys. **103**, 3561, Table III),
the bare virtual ladder in a spin channel \(s,t\) becomes
\(\sum_{Pef} B^s_{P,ae} B^t_{P,bf} \tau_{ij}^{ef}\).
The antisymmetry of the doubles includes exchange for equal spins.
For opposite spins the two spin orderings cancel the factor of one half.
Tiling the virtual pairs avoids storing a four-virtual tensor. The occupied
ladder also supplies the quadratic doubles term of the virtual ladder.

Use exact integrals for spin-flip EOM. The fitted energy assumes a
ground-state molecule with full exchange and no dispersion correction,
embedding environment or effective core potentials.
UCCSD treats all electrons and provides neither triples
corrections nor gradients. The example does not compute λ amplitudes,
a density or a Hessian.

## ccsd-grad-h2o-sto3g — CCSD nuclear gradient, H₂O / STO-3G {#ccsd-grad-h2o-sto3g}

### Summary

Closed-shell **CCSD nuclear forces** via `CCSD<RHF>::calc_forces`, which drives a
fresh RHF with the basis, charge and settings of the reference, then the RHF→CCSD energy path of `CCSD::calc_energy`, and returns
`GradientResult{forces, energy}` with forces in **eV/Å** and the total CCSD
energy in **eV**. \(\partial E_{\mathrm{CCSD}}/\partial R\)
is a **central finite difference** of the analytic CCSD total energy
(\(h = 10^{-4}\) Bohr), not the density-based \(\Lambda\) / Lagrangian
analytic path. The oracle is PySCF **analytic** `cc.CCSD` +
`nuc_grad_method().kernel()`.

### Method

**Gradient.** Central finite difference of the total CCSD energy on nuclear
Cartesian displacements in Bohr:

\[
\frac{\partial E}{\partial R_{A,d}}
\approx
\frac{E(R_{A,d}+h) - E(R_{A,d}-h)}{2h},\qquad h = 10^{-4}\,\mathrm{Bohr}.
\]

Each displaced geometry re-runs the same RHF→`CCSD::calc_energy` path.
`CCSD::calc_forces` negates the energy derivatives into **forces** and converts to
eV/Å for Frame/`GradientResult`; the pin is in Ha/Bohr.

**Oracle (PySCF).** Analytic nuclear gradient via the \(\Lambda\) equations
and Lagrangian (Gauss & Stanton 1996; PySCF `pyscf.grad.ccsd`). Element-wise
FD vs analytic agreement on this system is \(\le 4\times 10^{-8}\) Ha/Bohr.

**Scope.**

- No density-based analytic gradient (\(\Lambda\), Lagrangian 2-RDM,
  Z-vector).
- The forces belong to the energy of the same object: basis, charge, Cartesian or
  spherical functions and the amplitude settings are those of the reference.
- Frozen core, RI/DF, an unrestricted reference, solvent, point charges and
  maximum-overlap occupations throw.
- For analytic [CCSD(T) forces](#analytic-triples-forces), select `triples=True`.
- \(x\) components ~0 (yz-plane molecule).

### Implementation

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(200);

const cpu::scf::GradientResult res =
    cpu::scf::CCSD<cpu::scf::RHF>{rhf}.calc_forces(frame);
// res.forces(A, d) [eV/Å]; res.energy [eV] (total CCSD)
// Compare vs pin: -convert(force, eV/Å → Ha/Bohr)
```

`GradientResult` fields (`gradient_result.h`): `forces`
\([n_{\mathrm{atoms}}, 3]\) eV/Å, `energy` eV.

| Path | Role |
| ---- | ---- |
| `post_hf.h` | `CCSD<Method>::calc_forces` (RHF only) |
| `gradient_result.h` | Public `GradientResult` |
| `src/cpu/scf/post_hf.cpp` | FD of CCSD energy |

### Validation (vs PySCF)

| Setting | Value |
| ------- | ----- |
| CCSD | `pyscf.cc.CCSD(mf)`, `conv_tol=1e-10`; no frozen core |
| Gradient | `mycc.nuc_grad_method().kernel()` (analytic) |

#### Energies

| Quantity | Pin | Notes |
| -------- | --: | ----- |
| \(E_{\mathrm{HF}}\) | −74.963023138463 Ha | RHF reference |
| \(E_{\mathrm{corr}}\) (CCSD) | −0.049438562975 Ha | |
| \(E_{\mathrm{CCSD}}\) | −75.012461701437 Ha | \(E_{\mathrm{HF}}+E_{\mathrm{corr}}\) |

#### Analytic gradient pin \({\partial E}/{\partial R}\) [Ha/Bohr]

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| O | 0 | 0 | −1.106969560091×10⁻¹ |
| H | 0 | −4.698911449636×10⁻² | +5.534847800455×10⁻² |
| H | 0 | +4.698911449636×10⁻² | +5.534847800455×10⁻² |

\(\sum_A \partial E/\partial R_A \approx (0,0,0)\) to ~10⁻¹⁵ Ha/Bohr.

| Check | Tol | Notes |
| ----- | --- | ----- |
| Element-wise vs PySCF analytic pin | **1e-5 Ha/Bohr** | FD agrees \(\le 4\times 10^{-8}\) on this system |
| Translational invariance \(\lvert\sum_A g_A\rvert_{\max}\) | **1e-8 Ha/Bohr** | |

### Performance

Median of 3.

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | -------------------------: | -----------------------: | ----: | ------ |
| `ccsd_grad` (H₂O/STO-3G) | 0.241 | 0.401 | **1.665** | ATV = FD of \(E_{\mathrm{CCSD}}\) (many energy solves); PySCF = analytic \(\Lambda\) path |

### Limitations

- FD gradient: cost scales as \(O(6N_{\mathrm{atoms}})\) full CCSD energy
  evaluations plus SCF.
- Open-shell, RI, frozen core, solvent and point charges throw.
- This call gives ground-state forces only.

### References

- J. Gauss, J. F. Stanton, *J. Chem. Phys.* **104**, 2574 (1996) (analytic
  CCSD gradient)
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory*
  (response / gradient chapters)
- PySCF `pyscf.grad.ccsd`

## ccsd-t-h2o-sto3g — CCSD(T), H₂O / STO-3G {#ccsd-t-h2o-sto3g}

### Summary

Closed-shell **CCSD(T)** correlation energy via `CCSD<RHF>::ccsd_t`: a fresh
RHF, spatial CCSD amplitudes, then the non-iterative (T)
triples correction, returning
`CCSDTResult{e_corr, e_tot, e_corr_ccsd, e_t, iterations, converged}` in
Hartree (`e_corr = E_CCSD + E_(T)`). Oracle: PySCF `cc.CCSD` + `ccsd_t()`.

### Method

Non-iterative triples correction \(E_{(T)}\) on top of CCSD (Raghavachari
1989; Watts–Gauss–Bartlett 1993):

\[
E_{\mathrm{corr}}^{\mathrm{CCSD(T)}} = E_{\mathrm{corr}}^{\mathrm{CCSD}} + E_{(T)},
\qquad
E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}^{\mathrm{CCSD(T)}}.
\]

The restricted triples step contracts the converged amplitudes and transformed
integrals from the same solve. Each virtual triple uses two matrix products
per simultaneous permutation. The occupied permutation sum includes exchange.
A single occupied pair or a single virtual orbital gives zero correction.

### Frozen-core water in Python

`set_frozen(n)` excludes the `n` lowest occupied orbitals from both CCSD and
triples. RHF still uses all electrons. Leave at least one occupied orbital.
The default is zero. Both `calc_energy` and `ccsd_t` honor the same DIIS, tolerance
and iteration settings. A failed solve raises `ValueError`.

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
ccsd = scf.CCSD(rhf)
ccsd.set_frozen(1)
result = ccsd.ccsd_t(frame)
print(result.e_corr_ccsd, result.e_t, result.e_tot)  # Hartree
print(frame.meta["energy"])  # corrected total in eV
```

PySCF 2.15.1 gives −0.000067485712702 Ha for the increment and
−75.012450848146 Ha for the total. Each must agree within 1e-7 Ha.

**Scope.**

- Use `ccsd_t(frame)` for energy and `calc_forces(frame, triples=True)` for the corrected energy and forces.
- Non-iterative (T) only; no iterative CCSDT / CC3 / CCSDT-n.
- Full MO \(O(N^7)\) (T) path.
- H₂O/STO-3G: 7 AO; 5 occupied + 2 virtual spatial MO (spin-orbital
  \(n_o=10\), \(n_v=4\)).

### Implementation

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(100);

const cpu::scf::CCSDTResult ct =
    cpu::scf::CCSD<cpu::scf::RHF>{rhf}.ccsd_t(frame);
// ct.e_corr = E_CCSD + E_(T); ct.e_corr_ccsd; ct.e_t; ct.e_tot [Ha]
// ct.converged; ct.iterations; rhf.energy() = E_RHF [Ha]
```

`CCSDTResult` fields (`ccsd.h`): `e_corr`, `e_tot`, `e_corr_ccsd`, `e_t`
[Hartree], `iterations`, `converged`. The triples kernel is
`CcsdSpatialCycle::triples` (`internal/ccsd_spatial.h`).

### Validation (vs PySCF)

CCSD oracle `pyscf.cc.CCSD(mf)`, `conv_tol=1e-12`; (T) `mycc.ccsd_t()`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −74.963023138462930 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CCSD) | −0.049438563031963 Ha | \(10^{-6}\) Ha | |
| \(E_{(T)}\) | −0.000067409682944 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CCSD(T)) | **−0.049505972714907 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CCSD(T)) | **−75.012529111177841 Ha** | **\(10^{-6}\) Ha** | |
| Consistency | \(E_{\mathrm{corr}} = E_{\mathrm{CCSD}} + E_{(T)}\) | \(10^{-12}\) Ha | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |

### Limitations

- Triples require canonical closed-shell CCSD.
- The energy call accepts frozen orbitals. The analytic derivative requires all electrons.

### Analytic CCSD(T) forces {#analytic-triples-forces}

Use `calc_forces(frame, triples=True)` to evaluate the corrected energy and
all nuclear forces together. The default `calc_forces(frame)` takes central
differences of ordinary CCSD. In C++ the corresponding analytic call is
`ccsd.calc_forces(frame, true)`. The Python array has one row per atom in eV/Å.
The Frame receives the corrected total and all three force columns in its own units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
bohr = np.array([[0.0, 0.0, 0.0], [1.49, 0.18, 1.10], [-1.32, -0.31, 1.37]])
for axis, values in zip("xyz", bohr.T):
    atoms.insert(axis, values / 1.8897261245650618)
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
reference = atv.scf.RHF("6-31G", tol=1e-12, max_iter=200)
reference.set_init_guess("hcore")
reference.set_convergence(1e-12, residual=1e-10)
method = atv.scf.CCSD(reference)
forces = method.calc_forces(frame, triples=True)
print(frame.meta["energy"] / 27.211386245988)  # about -76.11789559 Ha
print(forces)  # eV/Å
```

Use isolated, all-electron RHF with integer Aufbau occupations, Cartesian
basis functions, exact integrals and zero level shift. Disable pair domains,
density fitting, external fields, ghost atoms, solvent, embedding charges,
dispersion and relativistic corrections. The amplitude tolerance and iteration
cap also govern the left equations. A failed solve raises `ValueError`.

The implementation differentiates the spin-free Lagrangian
\(L = E_{\rm CCSD(T)} + \Lambda \cdot R_{\rm CCSD}\).
One ordered triples contraction gives both the explicit density changes and
the extra source for the adjoint amplitude equations. The singlet orbital
response then relaxes the occupied–virtual density before contraction with
integral derivatives. The triples work scales as \(O(N^7)\) once per geometry
with quartic storage. See [J. Chem. Phys. 147, 044104 (2017)](https://doi.org/10.1063/1.4994918).

### References

- K. Raghavachari, G. W. Trucks, J. A. Pople, M. Head-Gordon, *Chem. Phys.
  Lett.* **157**, 479 (1989). DOI
  [10.1016/S0009-2614(89)87395-6](https://doi.org/10.1016/S0009-2614(89)87395-6)
- J. D. Watts, J. Gauss, R. J. Bartlett, *J. Chem. Phys.* **98**, 8718 (1993).
  DOI [10.1063/1.464480](https://doi.org/10.1063/1.464480)

## Run closed-shell CC2 in Python

Each call to `calc_energy(frame)` solves RHF again for the current geometry. The
method keeps its RHF reference alive. For H₂ at a separation of 0.74 Å,
the total is about −1.12989738 Ha.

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
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
method = atv.scf.CC2(rhf)
method.set_convergence(1e-12)
result = method.calc_energy(frame)
print(rhf.energy(), result.e_corr, result.e_tot)  # Hartree
print(result.iterations, method.converged())
print(frame.meta["energy"])  # correlated total in eV
```

The default amplitude tolerance is 1e-10 on the largest absolute update.
`set_diis(0)` leaves plain Jacobi updates. Invalid controls, nonfinite amplitude
updates or energies, and exhaustion of the iteration limit raise `ValueError`.
The Python call leaves the input Frame unchanged on failure.
CC2 accepts closed-shell RHF references and provides energies only.
It leaves existing force columns unchanged.

## cc2-h2-sto3g — CC2, H₂ / STO-3G {#cc2-h2-sto3g}

### Summary

Closed-shell **CC2** (Christiansen–Koch–Jørgensen second-order approximate
coupled-cluster singles and doubles) correlation energy via `CC2<RHF>::calc_energy`,
returning `CC2Result{e_corr, e_tot, iterations, converged}` in Hartree. On
this minimal H₂ basis \(T_1 \approx 0\) by symmetry, so CC2 coincides with
MP2 to \(\sim 10^{-15}\) Ha and is intentionally distinct from full
CCSD/FCI. Oracle: PySCF `cc.rccsd.RCCSD` with `cc2=True` (stock PySCF has no
top-level `cc.CC2`).

### Method

\[
E_{\mathrm{corr}} = E_{\mathrm{CC2}} - E_{\mathrm{RHF}},\qquad
E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}},
\]

with the CCSD energy expression once the amplitudes are known.

**CC2 truncation** (Christiansen, Koch & Jørgensen, CPL **243**, 409 (1995)):

- **Singles residual:** full CCSD singles equations (all terms retained).
- **Doubles residual:** at most **linear** in \(T_2\); **no** quadratic
  \(T_2\) ring / ladder contributions that appear in full CCSD. On a
  canonical HF reference the \(T_1\)-only Fock dressings \(L_{vv}^{(2)}\)
  and \(L_{oo}^{(2)}\) vanish (`fov = 0`; orbital energies sit in the
  denominator).
- Iteration: `Driver<cc::Phase>` (`update → mix → energy → check`).
  max\(|\Delta t|\) is published on `ConvergenceMetrics::residual`.
  `AmplitudeConverged` decides. The method does not assign convergence.
  `set_diis(0)` is Jacobi, the same fixed point.

**Spin treatment.** Spatial-orbital residual (`CcsdSpatialCycle` with
`cc2`), PySCF 2.14.0 `pyscf/cc/rccsd.py` `update_amps` when `cc.cc2`, and
`rccsd.energy`. The loop order is `pyscf/cc/ccsd.py` `kernel`
(`update_amps`, `run_diis`, `energy`); `RCCSD.kernel` calls
`CCSDBase.ccsd`. EOM-CC2 reads the converged amplitudes of the
same loop.

**Scope.** Energy only — no \(\Lambda\), no densities, no analytic gradient.
On H₂/STO-3G CC2 \(E_{\mathrm{corr}}\) equals RMP2; full CCSD / FCI
\(E_{\mathrm{corr}} = -0.020524527\) Ha is intentionally larger in magnitude.

### Implementation

```cpp
cpu::Frame frame(2);  // positions [Å], species in kAtom_atomic_number
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-12};
cpu::scf::CC2<cpu::scf::RHF> cc2{rhf}; // tol 1e-10, 100 iterations, DIIS of 8
const cpu::scf::CC2Result energy = cc2.calc_energy(frame); // overwrite kEnergy [eV]
double e_ev = frame.meta.get(kEnergy);             // correlated total [eV]
double e_ha = energy.e_tot;                        // Hartree
bool ok = cc2.converged();                         // Criterion verdict
```

| Path | Role |
| ---- | ---- |
| `post_hf.h` | `CC2<Method>` : `cpu::Driver<cc::Phase>` |
| `cc2.h` | Public `CC2Result` |
| `internal/ccsd_spatial.h` | One amplitude step (`cc2` branch of `update_amps`) |
| `src/cpu/scf/ccsd.cpp` | Spin-orbital amplitudes for EOM-CC2 only |

### Validation (vs PySCF)

CC2 oracle: `pyscf.cc.rccsd.RCCSD(mf); my.cc2=True`, `conv_tol=1e-12`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CC2) | **−0.013138073589533 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CC2) | **−1.129897380985958 Ha** | **\(10^{-6}\) Ha** | |
| Consistency | \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) | \(10^{-12}\) Ha | |

Cross-check (same geom/basis): PySCF `mp.MP2` gives the same
\(E_{\mathrm{corr}}\) (T₁ vanishes; CC2 reduces to MP2; see
[`mp3-h2-sto3g`](scf-mp2.md#mp3-h2-sto3g)). Full CCSD
\(E_{\mathrm{corr}} = -0.020524527\) Ha (FCI) is intentionally different.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `cc2` (H₂/STO-3G) | 0.0350 | 0.0137 | **0.392** |

### Limitations

- Energy only on closed-shell RHF; no UCC2, no λ / density, no analytic
  gradient or Hessian.
- On H₂/STO-3G, CC2 is **not** a numerical stress of the approximate-CC
  doubles truncation relative to MP2 (\(T_1 \approx 0\)).
  [cc2-h2o-sto3g](#cc2-h2o-sto3g) is that stress: \(\lVert T_1\rVert \approx 9.7\times 10^{-3}\)
  and \(E_{\mathrm{corr}}\) differs from MP2 by \(1.23\times 10^{-4}\) Ha.
- No open-shell, local or density-fitted CC2.

### References

- O. Christiansen, H. Koch, P. Jørgensen, *The second-order approximate
  coupled cluster singles and doubles model CC2*, *Chem. Phys. Lett.*
  **243**, 409 (1995). DOI
  [10.1016/0009-2614(95)00841-Q](https://doi.org/10.1016/0009-2614(95)00841-Q)

## cc2-h2o-sto3g — CC2, H₂O / STO-3G {#cc2-h2o-sto3g}

### Summary

Same `CC2<RHF>::calc_energy` as [cc2-h2-sto3g](#cc2-h2-sto3g), on the
water geometry above. PySCF reports \(\lVert T_1\rVert = 9.663220868048\times 10^{-3}\),
so the singles residual is exercised. CC2 \(E_{\mathrm{corr}}\) is
**−0.035668770406499 Ha**, 1.231e-4 Ha below MP2
(**−0.035545651646918 Ha**) on the same RHF reference. Oracle: PySCF 2.14.0
`cc.rccsd.RCCSD` with `cc2=True`.

### Validation (vs PySCF)

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −74.963023138462859 Ha | \(10^{-6}\) Ha | |
| \(E_{\mathrm{corr}}\) (CC2) | **−0.035668770406499 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{tot}}\) (CC2) | **−74.998691908869361 Ha** | **\(10^{-6}\) Ha** | |
| Not MP2 | \(\lvert E_{\mathrm{corr,CC2}} - E_{\mathrm{corr,MP2}}\rvert = 1.231\times 10^{-4}\) Ha | \(> 10^{-6}\) Ha | |
| `kEnergy` | \(E_{\mathrm{tot}}\times\) Ha→eV | \(10^{-8}\) eV | `calc_energy(Frame&)` overwrite |
| `calc_energy(const Frame&)` | no `kEnergy` write | — | |
