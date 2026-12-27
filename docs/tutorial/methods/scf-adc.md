# Algebraic diagrammatic construction (ADC)

> The regression runner has been removed. Regression commands below are historical; case sources and oracle records are retained as archived evidence, not current executable checks.

The algebraic diagrammatic construction expands a propagator — the
polarization propagator for excitations, the one-particle Green's function for
ionization and attachment — in perturbation order and diagonalizes its
intermediate-state representation (ISR). ATV implements ADC on a closed-shell
RHF reference through `cpu::scf::ADC<RHF>`, constructed from an `RHF` that has
already run on the Frame: `adc2(n_states)` (strict ADC(2) excitation
energies), `adc2x(n_states)` (extended ADC(2)-x), `ip_adc2(n_states)`
(ionization potentials) and `ea_adc2(n_states)` (electron attachment). The
method is chosen by the member name; parameters stay on the `RHF` (`basis`,
`tol`, `max_iter`), with no public `*Config` bag.

The sections cover CPU only and pin energies only: the three lowest singlet
excitations of formaldehyde (ADC(2) and ADC(2)-x), the lowest IP of water and
the lowest attachment root of H₂, all in STO-3G.

The [archived ADC cases](https://github.com/MolCrafts/Atomiverse/tree/dev/regressions/scf/adc/) include PySCF
inputs, reference values and a standalone IP client, `cvs-ip-adc2.cpp`.
Link the client against `atomiverse` with HF enabled.

## Neutral singlet excitations in Python

Run closed-shell RHF once. Both methods use its latest orbitals and leave
the Frame energy unchanged. This example requests three roots for neutral
formaldehyde in Cartesian STO-3G. The default is one root. The largest
allowed count is the number of occupied spatial orbitals times the number
of virtual orbitals (32 here).

```python
import molpy
import numpy as np
from atomiverse import ADC, RHF

frame = molpy.Frame()
atoms = molpy.Block()
atoms.insert("x", np.zeros(4))
atoms.insert("y", np.array([0.0, 0.0, 0.943, -0.943]))
atoms.insert("z", np.array([0.0, 1.21, -0.587, -0.587]))
atoms.insert("mass", np.array([12.0, 16.0, 1.0, 1.0]))
atoms.insert("atomic_number", np.array([6, 8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(30.0)
frame.meta["units_style"] = "electronic"

rhf = RHF("STO-3G", charge=0, tol=1e-12, max_iter=200)
rhf.conv_tol_grad = 1e-12
rhf.run(frame)
assert rhf.converged()
adc = ADC(rhf)
for result in (adc.adc2(n_states=3), adc.adc2x(n_states=3)):
    print(result.energy_ev, result.e_corr_mp2_ha)
```

The read-only fields of `ADC2Result` give ascending excitation energies
in eV and the MP2 correlation energy in Hartree. The first excitation is
about 4.535 eV for ADC(2) and 3.318 eV for ADC(2)-x. The extended method
includes first-order interactions between double excitations.

For small systems both methods diagonalize the singlet matrix directly.
Exchanging the two occupied–virtual pairs leaves a singlet double excitation
unchanged, so it enters the matrix only once. For example, water in the
[archived STO-3G case](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/adc/REFERENCE.md#dense-neutral-singlets-of-water)
has ten singles and 55 independent doubles. Calling `adc.adc2(n_states=10)`
on that reference gives 55.98957 eV for the tenth excitation.

To try a stretched C–O bond, change `1.21` to `1.30` in the z coordinates
and rerun the example. The three ADC(2)-x energies are approximately
2.209, 8.395 and 10.172 eV. With `n_states=4` the next energy is 10.247 eV.
At a shorter C–O distance of 1.15 Å, the third and fourth ADC(2)-x
states lie only 0.00168 eV apart. Compare `adc.adc2x(3).energy_ev` with
`adc.adc2x(8).energy_ev[:3]` after rerunning RHF at that distance.
Both methods retain more neighbouring states when the highest occupied
or lowest virtual level is degenerate. For example, the
[hydrogen ring](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/adc/REFERENCE.md#degenerate-frontier-orbitals-in-h10)
has two ADC(2)-x states at 4.84024 eV. Calling `adc.adc2x(2)` includes
the first of these, and `adc.adc2x(3)` includes both. Only the
requested states must meet the Davidson residual threshold of 1e-8.

## Common setup

### Theory shared by all variants

- **Reference:** restricted HF (singlet, charge 0); canonical MOs and chemist
  MO ERIs after `RHF::run`.
- **Ground-state doubles:** first-order MP2 amplitudes on the \(N\)-electron
  reference,
  \[
  t_{ij}^{ab}
  = \frac{(ia|bj)}{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b},
  \]
  whose MP2 correlation energy is returned as a diagnostic.
- **Units:** roots are reported in eV via `units::kHartreeInEv` (CODATA
  \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)); the regressions convert
  the Hartree pin with the same factor, so both sides of the eV gate agree.

### API

Public surface: `cpu::Frame` + concrete `cpu::scf::RHF` (headers
`atomiverse/cpu/frame/frame.h`, `atomiverse/cpu/scf/methods.h`; `ADC`,
`ADC2Result`, `IPADC2Result`, `EAADC2Result` in `adc.h`; implementation
`src/cpu/scf/adc.cpp`). Results are value-only: `energy_ev` (ascending roots
[eV]) and `e_corr_mp2_ha` (MP2 \(E_{\mathrm{corr}}\) [Ha]). `ADC2Result` is
shared by `adc2` and `adc2x`.

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.tol = 1e-12;
rhf.max_iter = 200;
rhf.run(frame);                       // required before any ADC call

const cpu::scf::ADC2Result adc =
    cpu::scf::ADC<cpu::scf::RHF>{rhf}.adc2(/*n_states=*/1);
// adc.energy_ev[0]  — lowest root [eV]
// adc.e_corr_mp2_ha — MP2 E_corr [Ha] (diagnostic)
```

Each call throws if there is no SCF result, no virtual orbitals, or `n_states`
lies outside the manifold dimension given in the section. Build with
`-DATV_BUILD_HF=ON -DATV_BUILD_REGRESSIONS=ON` (CPU login-shell recipe in
`docs/developer/project-contract.md`, `module load buildenv-gcc/2026.03-mpich`).

### Oracle

PySCF 2.14.0 `pyscf.adc.ADC(mf)` (`conv_tol=1e-12`), offline pins only — PySCF
**never** runs in ctest; protocol in `docs/tutorial/appendix-pyscf-oracle.md`.
Common settings: `pin_scf` geometry presets, STO-3G with `cart=True` (no \(d\)
shells; engine-neutral), RHF `conv_tol=1e-12`. Every section gates
\(E_{\mathrm{RHF}}\) and the MP2 \(E_{\mathrm{corr}}\) to 1e-6 Ha and the lowest
root to **1e-4 eV**. The pins are PySCF roots of the same ADC variant, not
experiment. Repro (human / offline only):

```bash
bash <pyscf env setup>   # once
python <pyscf pin> <adc2|adc2x|ip-adc2|ea-adc2> \
    --geom <preset> --basis sto-3g --nstates <n> --conv-tol 1e-12
```

Fair wall: login node, `OMP_NUM_THREADS=8`, Release, single login-node median
of ≥3 runs, gate \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}} \le 10\):

```bash
python <pyscf fair-bench> \
  --method <method> --geom <preset> --basis sto-3g --nstates 1 --repeat 3 \
  -- -- <section binary>
```

Twin caveats shared by all sections: both sides include RHF setup on the same
geometry/basis, but host load and BLAS threading can move medians; the STO-3G
toys are not scaling probes — large-basis \(O(N^5)\) ADC matvec cost is not
characterized; comparing a section against a different ADC variant, CIS(D),
ΔSCF, G0W0 or EOM-CC twin is invalid for the 10× gate.

### Shared limitations

- Closed-shell RHF only; no UHF/ROHF, triplet, spin-flip or open-shell ADC.
- CVS is limited to IP-ADC(2). ADC(3) and neutral core excitations are outside this method.
- Energies only: no oscillator strengths, Dyson orbitals / spectroscopic
  factors, densities, or analytic gradients.
- No frozen-core option; full valence doubles on the tiny STO-3G spaces.
- Dense MO-ERI / naive matvec path — acceptable for the product pins, not
  production large-molecule ADC.
- Open roadmap axes: open-shell ADC, properties, frozen core and larger-basis
  scaling work (`docs/roadmap/excited-states.md`).

### References

- J. Schirmer, *Phys. Rev. A* **26**, 2395 (1982).
  DOI [10.1103/PhysRevA.26.2395](https://doi.org/10.1103/PhysRevA.26.2395)
- PySCF ADC module: Loos et al., *J. Chem. Phys.* **158**, 044112 (2023).
  DOI [10.1063/5.0135290](https://doi.org/10.1063/5.0135290)

## adc2-h2co-sto3g — ADC(2), H₂CO / STO-3G {#adc2-h2co-sto3g}

`ADC<RHF>::adc2(n_states)` → `ADC2Result`: closed-shell singlet excitation
energies from the **strict ADC(2)** ISR matrix (not ADC(2)-x, not ADC(3)) —
singles block \(M_{ss}\) a second-order intermediate, singles–doubles coupling
first order, doubles diagonal zeroth order only. Eigenproblem: non-symmetric
matvec Davidson on the singles+doubles space, Ritz values sorted ascending.
Twin: PySCF `radc_ee`, `method='adc(2)'`, `method_type='ee'`. `n_states` must
lie in \([1,\,n_{\mathrm{occ}} n_{\mathrm{virt}}]\).

### System and oracle

H₂CO, charge 0, singlet; C(0,0,0), O(0,0,1.21), H(0,±0.943,−0.587) Å
(`pin_scf` `h2co`; types 6, 8, 1, 1; `Box::cubic(30.0)`); 12 AO, 8 occ + 4
virt spatial. The first singlet is the \(n\to\pi^*\) excitation.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.117214030417 Ha | 1e-6 Ha | diagnostic |
| **ADC(2) S1 \(\omega\)** | **0.166669832218 Ha = 4.535317180049 eV** | **1e-4 eV** | **product gate** |
| ADC(2) S2 \(\omega\) | 10.105182467933 eV | 1e-4 eV | |
| ADC(2) S3 \(\omega\) | 13.464899171979 eV | 1e-4 eV | |
| ADC(2) S4 \(\omega\) | 13.825987748505 eV | 1e-4 eV | |

Use PySCF 2.15.1 with `--nstates 4`. Its three-root search skips S3
and returns S4. The Python replay checks requests for one through four
roots against the corresponding prefixes of the four-root spectrum.

Same geometry/basis CIS(D) S1 is 4.545 eV
([cisd-h2co-sto3g](scf-multireference.md#cisd-h2co-sto3g)).

### Performance

| Twin | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `adc2` EE, nstates=1 | 0.247 | 0.066 | **0.267** |

Recorded `ratio_atv_over_pyscf=0.2669`, `within_10x=true`.

### References

- A. B. Trofimov, J. Schirmer, *J. Phys. B* **28**, 2299 (1995).
  DOI [10.1088/0953-4075/28/12/003](https://doi.org/10.1088/0953-4075/28/12/003)

## adc2x-h2co-sto3g — ADC(2)-x, H₂CO / STO-3G {#adc2x-h2co-sto3g}

`ADC<RHF>::adc2x(n_states)` → `ADC2Result`: the extended ADC(2)-x ISR keeps the
strict-ADC(2) singles block and first-order singles–doubles coupling, and adds
**first-order** doubles–doubles two-electron terms (vvvv, oovv/ovvo, oooo) —
the extension that defines ADC(2)-x. Same Davidson eigenproblem and `n_states`
range as [adc2-h2co-sto3g](#adc2-h2co-sto3g). Twin: PySCF
`method='adc(2)-x'`, `method_type='ee'`. ADC(2)-x is EE only on this surface;
the IP/EA channels (`ip_adc2` / `ea_adc2`) are strict ADC(2).

### System and oracle

H₂CO as in [adc2-h2co-sto3g](#adc2-h2co-sto3g).

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.117214030417 Ha | 1e-6 Ha | diagnostic |
| ADC(2)-x S1 | 3.318442493959 eV | 1e-4 eV | |
| ADC(2)-x S2 | 9.264015851156 eV | 1e-4 eV | |
| ADC(2)-x S3 | 11.390787879381 eV | 1e-4 eV | |
| ADC(2)-x S4 | 11.417503340875 eV | 1e-4 eV | |
| ADC(2)-x S5 | 13.043828058016 eV | 1e-4 eV | |
| ADC(2)-x S6 | 13.256716917996 eV | 1e-4 eV | |

Use PySCF 2.15.1 with `--nstates 6` to check requests for one through six
roots, including the competing fifth and sixth singlets.

Strict ADC(2) S1 on the same geometry/basis is
4.535 eV; the ≈−1.22 eV shift is the first-order doubles correction. The pin is
the PySCF ADC(2)-x root, not an experimental band origin.

### Performance

| Twin | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `adc2x` EE, nstates=1 | 0.467 | 0.112 | **0.240** |

Recorded `ratio_atv_over_pyscf=0.2403`, `within_10x=true`.

### References

- A. B. Trofimov, J. Schirmer, *J. Phys. B* **28**, 2299 (1995).
  DOI [10.1088/0953-4075/28/12/003](https://doi.org/10.1088/0953-4075/28/12/003)

## ip-adc2-h2o-sto3g — IP-ADC(2), H₂O / STO-3G {#ip-adc2-h2o-sto3g}

`ADC<RHF>::ip_adc2(n_states)` → `IPADC2Result`: strict IP-ADC(2) ISR of the
one-particle Green's function — singles are the **1h** (occupied) space with
second-order intermediate \(M_{ij}\); 1h–**2h1p** coupling is first order via
\((ia|jk)\); the 2h1p diagonal is zeroth order only,
\(D_{ajk} = \varepsilon_j + \varepsilon_k - \varepsilon_a\). Eigenvalues of the
sign-flipped ISR matrix are the ionization potentials, sorted ascending. Twin:
PySCF `method='adc(2)'`, `method_type='ip'`. `n_states` must lie in
\([1,\,n_{\mathrm{occ}}]\). No IP-ADC(2)-x.

For core ionizations, `adc.cvs_ip_adc2(n_core, n_states)` keeps the
lowest-energy occupied orbitals as one-hole states. Each two-hole state
must have at least one of these holes. RHF and MP2 still include all electrons.
The returned roots include satellites. For formaldehyde in STO-3G,
`adc.cvs_ip_adc2(2, 50)` includes the dominant carbon and oxygen poles
at entries 0 and 49 of `energy_ev`.

### Ionization energies from Python

For CPU calculations, run closed-shell RHF once on a molpy Frame. Coordinates here are in Å.
The same reference gives both valence and core ionizations.

```python
import molpy
import numpy as np
from atomiverse import ADC, RHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

rhf = RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.conv_tol_grad = 1e-12
rhf.run(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
adc = ADC(rhf)
ordinary = adc.ip_adc2(n_states=5)
core = adc.cvs_ip_adc2(n_core=1)
print(ordinary.energy_ev[0], core.energy_ev[0])  # about 8.277 and 542.551 eV
print(core.e_corr_mp2_ha)  # about -0.035546 Ha
```

Both calls return an `IPADC2Result` with read-only fields. The energies
are in ascending order. `ADC` keeps the reference alive and reads its most
recent calculation. Finish each call before rerunning RHF. Neither projection
reruns RHF or changes `frame.meta["energy"]`.

For CUDA, reuse the water Frame above. Passing a `CudaRHF` to `ADC` selects
`CudaADC`. You can also construct `CudaADC(rhf)` directly. Both constructors
retain the reference. Each method runs fresh RHF on the supplied geometry,
leaves the Frame unchanged and returns the same `IPADC2Result` fields.
Finish each call before using the reference again.

```python
from atomiverse import ADC, CudaRHF

adc = ADC(CudaRHF("STO-3G", tol=1e-12, max_iter=200))
ordinary = adc.ip_adc2(frame, n_states=5)
core = adc.cvs_ip_adc2(frame, n_core=1)
print(ordinary.energy_ev, core.energy_ev, core.e_corr_mp2_ha)
```

Both methods default to one root. For o occupied and v virtual
orbitals, choose a core count c (`n_core`) between 1 and o. The CVS root
count ranges from 1 through `c + v*c*(2*o - c)`. Selecting all occupied orbitals
recovers ordinary IP for the same requested roots. Large spectra can require
a dense matrix of this dimension. CUDA limits requests to 16 roots when
the space exceeds 215 configurations. Use c = o to determine the space
size for ordinary ionizations, which also have a limit of o roots.

### System and oracle

H₂O, charge 0, singlet; O(0,0,0.1173), H(0,±0.7572,−0.4692) Å (`pin_scf`
`water`; types 8, 1, 1; `Box::cubic(30.0)`); 7 AO, 5 occ + 2 virt spatial.
Oracle `nroots≥1`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −74.963023138463 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.035545651647 Ha | 1e-6 Ha | diagnostic |
| **IP-ADC(2) IP1** | **0.304180883162 Ha = 8.277183500364 eV** | **1e-4 eV** | **product gate** |
| IP-ADC(2) IP2 | 0.395907981066 Ha ≈ 10.773 eV | — | not gated |
| IP-ADC(2) IP3 | 0.604352918337 Ha ≈ 16.445 eV | — | not gated |
| IP-ADC(2) IP4 | 1.191953547066 Ha ≈ 32.435 eV | — | not gated |
| IP-ADC(2) IP5 | 1.403753901455 Ha ≈ 38.198 eV | — | not gated |

Repro with `--nstates 5`. On this minimal basis the lowest IP is ~8.28 eV
(valence); the gate is the PySCF strict IP-ADC(2) root, not an experimental
vertical IP.

### Performance

| Twin | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `ip-adc2`, nstates=1 | 2.766 | 0.528 | **0.191** |

Recorded `ratio_atv_over_pyscf=0.1907`, `within_10x=true` (3-atom system).

### References

- J. Schirmer, L. S. Cederbaum, O. Walter, *Phys. Rev. A* **28**, 1237 (1983).
  DOI [10.1103/PhysRevA.28.1237](https://doi.org/10.1103/PhysRevA.28.1237)

## ea-adc2-h2-sto3g — EA-ADC(2), H₂ / STO-3G {#ea-adc2-h2-sto3g}

`ADC<RHF>::ea_adc2(n_states)` → `EAADC2Result`: strict EA-ADC(2) ISR of the
electron-attachment propagator — singles are the virtual (1p) space with
second-order intermediate \(M_{ab}\); doubles are 2p–1h with a
**zeroth-order** diagonal only; singles–doubles coupling is first order via
\((ia|bc)\). A symmetric exchange transformation permits dense diagonalization
or block Davidson in the full 1p + 2p–1h space. Roots are sorted by signed \(\omega=E(N+1)-E(N)\) in eV.
Negative values indicate bound attachment and positive values indicate
endothermic attachment. Requests beyond the virtual orbital count include
the 2p–1h sector in the initial guesses. Twin: PySCF `radc_ea`, `method='adc(2)'`, `method_type='ea'`.
`n_states` must lie in
\([1,\,n_{\mathrm{virt}} + n_{\mathrm{occ}} n_{\mathrm{virt}}^2]\). No
EA-ADC(2)-x and no continuum / complex absorbing potential treatment.

### Python example

Run a closed-shell RHF calculation before requesting attachment roots.
`ADC` retains the reference and reads its latest result on every call.
The default is one root. Each entry of `spec_factor` is the dimensionless
spin-summed pole strength of the corresponding entry of `energy_ev`.

```python
import molpy
import numpy as np
from atomiverse import ADC, RHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
rhf = RHF("STO-3G", tol=1e-12)
rhf.run(frame)
result = ADC(rhf).ea_adc2(n_states=2)
for energy, strength in zip(result.energy_ev, result.spec_factor):
    print(f"{energy:.6f} eV  {strength:.6f}")
print("MP2 correlation (Ha)", result.e_corr_mp2_ha)
```

### System and oracle

H₂, charge 0, singlet; H(0,0,0), H(0,0,0.74) Å (`pin_scf` `h2`;
`Box::cubic(20.0)`); 2 AO, 1 occ + 1 virt spatial.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.013138073590 Ha | 1e-6 Ha | diagnostic |
| **EA-ADC(2) EA0 \(\omega\)** | **0.684281565504 Ha = 18.620249979933 eV** | **1e-4 eV** | **product gate** |
| EA-ADC(2) EA1 \(\omega\) | 1.920840843660 Ha ≈ 52.269 eV | 1e-7 Ha | Python replay |

Repro with `--nstates 2`. On this minimal basis the LUMO is unbound relative
to the \(N\)-electron ground state (EA0 ≈ 18.62 eV endothermic); STO-3G
attachment roots for H₂ are basis-limited, so do not treat the 18.62 eV pin as
a physical electron affinity. The two pole strengths are approximately
1.989501 and 0.010513.

### Performance

| Twin | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `ea-adc2`, nstates=1 | 0.735 | 0.157 | **0.213** |

Recorded `ratio_atv_over_pyscf=0.2135`, `within_10x=true` (2 AO).
