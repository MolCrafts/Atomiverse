# Algebraic diagrammatic construction (ADC)

The algebraic diagrammatic construction expands a propagator — the
polarization propagator for excitations, the one-particle Green's function for
ionization and attachment — in perturbation order and diagonalizes its
intermediate-state representation (ISR). For [open-shell neutral excitations](#neutral-adc3-on-uhf), use `atv.scf.UADC3(mf)`.
For a closed-shell RHF reference, use `cpu::scf::ADC<RHF>`, constructed from an `RHF` that has
already run on the Frame: `adc2(n_states)` (strict ADC(2) excitation
energies), `adc2x(n_states)` (extended ADC(2)-x), `ip_adc2(n_states)`
(ionization potentials), `ip_adc2_density(n_states)` (ionizations and state densities),
`cvs_ip_adc2(n_core, n_states)` and `cvs_ip_adc2x(n_core, n_states)` (core ionizations),
and `ea_adc2(n_states)` and [`ea_adc3(n_states)`](#ea-adc3) (electron attachment). The
method is chosen by the member name; the basis and the SCF settings stay on the `RHF`.

For [ionizations on canonical UHF](#unrestricted-core-ionization), use
`atv.scf.UADC(uhf).cvs_ip_adc2(n_core)` for CVS-IP-ADC(2) or pass
`n_core=None` for ordinary IP-ADC(2). For [IP-ADC(3)](#open-shell-ionization-with-ip-adc3),
use `atv.scf.UADC(uhf).ip_adc3(n_states)` for the entire removal space without CVS.
The Python names `UADC` and `UADC3`
refer to the same solver. Both accept `uhf=` or `mf=` for the reference.

The sections cover the CPU energies: the lowest singlet
excitations of formaldehyde (ADC(2) and ADC(2)-x), the lowest IP of water,
the lowest attachment root of H₂ and IP-ADC(3) for the water cation, all in STO-3G.

The [linked record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc) holds the PySCF
inputs, reference values and a standalone C++ IP example, `cvs-ip-adc2.cpp`.

## Open-shell ionization with IP-ADC(3)

For a doublet water cation the first ionization energy refers to removal of
another electron, giving the dication at the same geometry. Set the spin
populations of the initial ion, converge UHF, then request the five lowest
roots across both spins.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([16.0, 1.0, 1.0]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, -0.757, 0.757]))
atoms.insert("z", np.array([0.0, 0.587, 0.587]))
frame["atoms"] = atoms

mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
mf.set_init_guess("minao")
mf.set_convergence(1e-11, 1e-11)
mf.calc_energy(frame)
result = atv.scf.UADC(mf).ip_adc3(n_states=5)
print(result.energy_ev[0], result.removed_spin[0])  # about 26.191 eV, beta
print(result.residual_norm_ha)
```

`UADC` retains the reference and reads its latest converged orbitals.
Repeat `calc_energy(frame)` after changing UHF settings. The ionization
calculation leaves the Frame and UHF energy unchanged. The read-only
`UIPADC3Result` properties give signed \(E(N-1)-E(N)\) in ascending order,
the removed electron's spin (`alpha` or `beta`) and the residual norm in
Hartree for each normalized eigenvector (at most \(10^{-9}\) Ha). Negative
roots and degeneracies are retained. These spin labels do not assign
the total spin of the ion.

Use an all-electron real canonical UHF reference with integer occupations,
positive occupied-to-virtual gaps, virtual orbitals in each spin basis and
direct Coulomb integrals. The method uses all orbitals without density
fitting or core selection and returns energies without transition strengths.
The default is one root. The maximum is the sum of both spin dimensions.
For removal of spin \(s\), opposite spin \(t\), occupied counts \(o\)
and virtual counts \(v\), the dimension is
\(o_s + v_s o_s(o_s-1)/2 + v_t o_t o_s\).

The non-Dyson effective Hamiltonian includes one-hole terms through
third order, coupling to two-hole one-particle states through second
order and interactions between those states through first order.
Unique hole pairs fix the normalization. Contractions over particle
pairs and particle-hole pairs build the coupling once. A Hermitian
Davidson solve in each spin sector applies satellite interactions
as pair matrices acting on columns of spectator orbitals. If all requested
roots converge in the initial coordinate subspace and it omits configurations,
the solver probes its orthogonal complement with reproducible random vectors
and their successive Hamiltonian images. It then selects the lowest roots
in the enlarged subspace. This bounded search can reveal a lower, disconnected
satellite state even when the initial residuals vanish.

For comparable occupied and virtual counts of order \(n\), construction costs
\(O(n^6)\), each matrix-vector product costs \(O(n^5)\), and integral
and amplitude storage scales as \(O(n^4)\). Requesting many roots also
requires space for the Davidson vectors and their images.

See S. Banerjee and A. Y. Sokolov, *J. Chem. Phys.* **151**, 224112 (2019).

## Neutral ADC(3) on UHF

Use a converged real canonical UHF determinant with integer, occupied-first
orbitals. Within each spin channel, every virtual orbital must lie strictly
above every occupied orbital. A zero or negative gap makes the reference
invalid. The correlated excitation energies can be negative or zero.

The following OH doublet has five alpha and four beta electrons. Its lowest
root is slightly negative. Sorting by magnitude or applying a positive-energy
cutoff would change the spectrum.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
frame["atoms"] = molpy.Block(
    {
        "atomic_number": np.array([8, 1], dtype=np.uint32),
        "mass": np.array([15.999, 1.008]),
        "x": np.zeros(2),
        "y": np.zeros(2),
        "z": np.array([0.0, 0.96966]),
    }
)
mf = atv.scf.UHF("STO-3G", 5, 4, max_iter=200)
mf.set_init_guess("minao")
mf.set_convergence(1e-11, 1e-10)
mf.calc_energy(frame)
roots = atv.scf.UADC3(mf).solve(4)
print(roots.energy_ev)
print(roots.residual_norm_ha)
```

The C++ call is `ADC<UHF>{mf}.solve(4)`. The two fields of `ADC3Result`
give signed energies in ascending order (`energy_ev`) and the corresponding
full residual norms (`residual_norm_ha`). Python retains the reference.
Each solve reads the latest converged determinant and preserves the Frame.
The spin projection stays fixed. The roots can mix different total spins.
The calculation correlates all occupied orbitals with exact in-core integrals.
It has no frozen orbital selection, spin flips, core separation, transition
properties or gradients.

For the intermediate-state representation of Schirmer (1982), expand
the symmetrically orthogonalized matrix in the fluctuation potential.
Keep the singles block through third order, the coupling through second
order and the doubles block through first order. Treating occupied holes
and virtual particles as fermions lets one pair interaction apply both
ladders and the particle–hole terms. Contracting that interaction with
the first-order doubles before forming the singles block keeps the cost
at sixth order in orbital count and the integral and amplitude storage
at fourth order. Block Davidson uses independent antisymmetric pairs
and rechecks the full residual of each normalized root against 1e-9 Ha.
A failed solve raises an exception.

For this geometry the four energies are approximately −0.016556,
6.027507, 10.734292 and 12.581991 eV. The comparison uses PySCF 2.15.1
UHF and neutral ADC(3), Cartesian STO-3G, the settings above and an
absolute tolerance of 1e-5 eV per root.

## Neutral singlet excitations in Python

Run closed-shell RHF once. Both methods use its latest orbitals and leave
the Frame energy unchanged. This example requests three roots for neutral
formaldehyde in Cartesian STO-3G. The default is one root. The largest
allowed count is the number of occupied spatial orbitals times the number
of virtual orbitals (32 here).

```python
import molpy
import numpy as np
import atomiverse as atv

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

rhf = atv.scf.RHF("STO-3G", charge=0, tol=1e-12, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-12)
rhf.calc_energy(frame)
assert rhf.converged()
adc = atv.scf.ADC(rhf)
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
[STO-3G reference](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/REFERENCE.md#dense-neutral-singlets-of-water)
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
[hydrogen ring](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/REFERENCE.md#degenerate-frontier-orbitals-in-h10)
has two ADC(2)-x states at 4.84024 eV. Calling `adc.adc2x(2)` includes
the first of these, and `adc.adc2x(3)` includes both. Only the
requested states must meet the Davidson residual threshold of 1e-8.

## Common setup for the RHF methods

### Theory for ADC(2) and its variants

- **Reference:** restricted closed-shell HF; canonical MOs and chemist
  MO ERIs after `RHF::calc_energy`.
- **Ground-state doubles:** first-order MP2 amplitudes on the \(N\)-electron
  reference,
  \[
  t_{ij}^{ab}
  = \frac{(ia|bj)}{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b},
  \]
  whose MP2 correlation energy is returned with second-order roots.
- **Units:** roots are reported in eV via `units::kHartreeInEv` (CODATA
  \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)).

### API

Public surface: `cpu::Frame` + concrete `cpu::scf::RHF` (headers
`atomiverse/cpu/frame/frame.h`, `atomiverse/cpu/scf/methods.h`; `ADC`,
`ADC2Result`, `IPADC2Result`, `IPADC2DensityResult`, `EAADC2Result` and `EAADC3Result`
in `adc.h`; implementation
`src/cpu/scf/adc.cpp`). Second-order spectra hold `energy_ev` (ascending roots
[eV]) and `e_corr_mp2_ha` (MP2 \(E_{\mathrm{corr}}\) [Ha]); `EAADC2Result` adds `spec_factor`. `ADC2Result` is
shared by `adc2` and `adc2x`.

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(200);
rhf.calc_energy(frame);                       // required before any ADC<RHF> call

const cpu::scf::ADC2Result adc =
    cpu::scf::ADC<cpu::scf::RHF>{rhf}.adc2(/*n_states=*/1);
// adc.energy_ev[0]  — lowest root [eV]
// adc.e_corr_mp2_ha — MP2 E_corr [Ha]
```

Each call throws if there is no SCF result, no virtual orbitals, or `n_states`
lies outside the manifold dimension given in the section. Atomiverse needs a
CPU build with `-DATV_BUILD_HF=ON`.

### Oracle

PySCF 2.14.0 `pyscf.adc.ADC(mf)` (`conv_tol=1e-12`) unless a section names
another version; see [External References](../appendix-pyscf-oracle.md).
Common settings: STO-3G with `cart=True` (no \(d\)
shells; engine-neutral), RHF `conv_tol=1e-12`. Tolerances:
\(E_{\mathrm{RHF}}\) and the MP2 \(E_{\mathrm{corr}}\) 1e-6 Ha, roots
**1e-4 eV**. The pins are PySCF roots of the same ADC variant, not
experiment.

The timings use `OMP_NUM_THREADS=8` and are medians of three or more runs;
\(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\). Both sides include RHF. These
small systems do not show how ADC scales in a large basis.

### Limitations of the RHF methods

- The neutral ADC(2) and ADC(2)-x solvers target closed-shell singlets.
- Core–valence separation (CVS) applies to IP-ADC(2) and IP-ADC(2)-x.
  The RHF methods do not cover neutral core excitations.
- On RHF, third order is available only for [electron attachment (EA-ADC(3))](#ea-adc3).
  Neutral excitations and ionization are limited to second order.
- Ordinary RHF IP-ADC(2) provides unrelaxed, spin-summed ionized-state
  densities. CVS densities and orbital relaxation are unavailable.
- EA-ADC(2) and EA-ADC(3) provide pole strengths. None of these methods provides
  oscillator strengths, Dyson orbitals or analytic gradients.
- No frozen-core option.
- The dense MO integrals limit the size of the molecule.
- Backends: [excited-state roadmap](../../roadmap/excited-states.md).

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
Reference: PySCF `radc_ee`, `method='adc(2)'`, `method_type='ee'`. `n_states` must
lie in \([1,\,n_{\mathrm{occ}} n_{\mathrm{virt}}]\).

### System and oracle

H₂CO, charge 0, singlet; C(0,0,0), O(0,0,1.21), H(0,±0.943,−0.587) Å;
`Box::cubic(30.0)`; 12 AO, 8 occ + 4
virt spatial. The first singlet is the \(n\to\pi^*\) excitation.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.117214030417 Ha | 1e-6 Ha | |
| **ADC(2) S1 \(\omega\)** | **0.166669832218 Ha = 4.535317180049 eV** | **1e-4 eV** | |
| ADC(2) S2 \(\omega\) | 10.105182467933 eV | 1e-4 eV | |
| ADC(2) S3 \(\omega\) | 13.464899171979 eV | 1e-4 eV | |
| ADC(2) S4 \(\omega\) | 13.825987748505 eV | 1e-4 eV | |

These roots come from a four-root search with PySCF 2.15.1. Its three-root
search skips S3 and returns S4.

Same geometry/basis CIS(D) S1 is 4.545 eV
([cisd-h2co-sto3g](scf-multireference.md#cisd-h2co-sto3g)).

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `adc2` EE, nstates=1 | 0.247 | 0.066 | **0.267** |

### References

- A. B. Trofimov, J. Schirmer, *J. Phys. B* **28**, 2299 (1995).
  DOI [10.1088/0953-4075/28/12/003](https://doi.org/10.1088/0953-4075/28/12/003)

## adc2x-h2co-sto3g — ADC(2)-x, H₂CO / STO-3G {#adc2x-h2co-sto3g}

`ADC<RHF>::adc2x(n_states)` → `ADC2Result`: the extended ADC(2)-x ISR keeps the
strict-ADC(2) singles block and first-order singles–doubles coupling, and adds
**first-order** doubles–doubles two-electron terms (vvvv, oovv/ovvo, oooo) —
the extension that defines ADC(2)-x. Same Davidson eigenproblem and `n_states`
range as [adc2-h2co-sto3g](#adc2-h2co-sto3g). Reference: PySCF
`method='adc(2)-x'`, `method_type='ee'`. For extended core ionization use
`cvs_ip_adc2x`. The methods `ip_adc2` and `ea_adc2` give strict ADC(2) energies.
For third-order attachment use `ea_adc3`.

### System and oracle

H₂CO as in [adc2-h2co-sto3g](#adc2-h2co-sto3g).

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.117214030417 Ha | 1e-6 Ha | |
| ADC(2)-x S1 | 3.318442493959 eV | 1e-4 eV | |
| ADC(2)-x S2 | 9.264015851156 eV | 1e-4 eV | |
| ADC(2)-x S3 | 11.390787879381 eV | 1e-4 eV | |
| ADC(2)-x S4 | 11.417503340875 eV | 1e-4 eV | |
| ADC(2)-x S5 | 13.043828058016 eV | 1e-4 eV | |
| ADC(2)-x S6 | 13.256716917996 eV | 1e-4 eV | |

These roots come from a six-root search with PySCF 2.15.1.

Strict ADC(2) S1 on the same geometry/basis is
4.535 eV; the ≈−1.22 eV shift is the first-order doubles correction. The pin is
the PySCF ADC(2)-x root, not an experimental band origin.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `adc2x` EE, nstates=1 | 0.467 | 0.112 | **0.240** |

### References

- A. B. Trofimov, J. Schirmer, *J. Phys. B* **28**, 2299 (1995).
  DOI [10.1088/0953-4075/28/12/003](https://doi.org/10.1088/0953-4075/28/12/003)

## ip-adc2-h2o-sto3g — IP-ADC(2), H₂O / STO-3G {#ip-adc2-h2o-sto3g}

`ADC<RHF>::ip_adc2(n_states)` → `IPADC2Result`: strict IP-ADC(2) ISR of the
one-particle Green's function — singles are the **1h** (occupied) space with
second-order intermediate \(M_{ij}\); 1h–**2h1p** coupling is first order via
\((ia|jk)\); the 2h1p diagonal is zeroth order only,
\(D_{ajk} = \varepsilon_j + \varepsilon_k - \varepsilon_a\). Eigenvalues of the
sign-flipped ISR matrix are the ionization potentials, sorted ascending. Reference:
PySCF `method='adc(2)'`, `method_type='ip'`. `n_states` must lie in
\([1,\,n_{\mathrm{occ}}]\).

For core ionizations, `adc.cvs_ip_adc2(n_core, n_states)` keeps the
lowest-energy occupied orbitals as one-hole states. Each two-hole state
must have at least one of these holes. RHF and MP2 still include all electrons.
The returned roots include satellites. For formaldehyde in STO-3G,
`adc.cvs_ip_adc2(2, 50)` includes the dominant carbon and oxygen poles
at entries 0 and 49 of `energy_ev`.

### Ionization energies from Python

Run closed-shell RHF once on a molpy Frame. Coordinates here are in Å.
The same reference gives both valence and core ionizations.

```python
import molpy
import numpy as np
import atomiverse as atv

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

rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-12)
rhf.calc_energy(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
adc = atv.scf.ADC(rhf)
ordinary = adc.ip_adc2(n_states=5)
core = adc.cvs_ip_adc2(n_core=1)
print(ordinary.energy_ev[0], core.energy_ev[0])  # about 8.277 and 542.551 eV
extended = adc.cvs_ip_adc2x(n_core=1, n_states=2)
print(extended.energy_ev)  # about 541.645 and 568.364 eV
print(extended.e_corr_mp2_ha)  # about -0.035546 Ha
```

All three calls return an `IPADC2Result` with read-only fields. The energies
are in ascending order. `ADC` keeps the reference alive and reads its most
recent calculation. Finish each call before rerunning RHF. The ADC calls preserve the RHF orbitals
and `frame.meta["energy"]`.

To inspect the ionized states, continue with the same converged RHF reference.

```python
states = adc.ip_adc2_density(n_states=2)
for ip, dm in zip(states.spectrum.energy_ev, states.density_mo):
    print(ip, np.trace(dm))  # eV, 9 electrons for ionized water
```

`IPADC2DensityResult` pairs each IP with its unrelaxed, spin-summed one-particle
density in the canonical spatial MO basis. The arrays `density_mo[root, p, q]`
and `mo_coeff[ao, p]` are read-only copies. Each full right residual in
`residual_norm_ha` is at most 1e-9 Ha. Use all electrons, occupied-first integer
occupations and a positive RHF gap. The ordinary IP root limit applies. CVS
densities and orbital relaxation are excluded. Within a degenerate state
subspace, individual densities depend on the chosen eigenvectors.

Each method defaults to one root. For o occupied and v virtual
orbitals, choose a core count c (`n_core`) between 1 and o. The CVS root
count ranges from 1 through `c + v*c*(2*o - c)`. Selecting all occupied orbitals
removes the CVS restriction at the chosen order. Full spectra require
quadratic storage in this dimension.

### Extended core ionization

In `cvs_ip_adc2x`, the one-hole block and its coupling to two-hole,
one-particle configurations are the same as in strict CVS-IP-ADC(2).
The extension adds first-order interactions between those configurations.
With positive ionization energies and ordered holes \(j,k\), the additional
action on amplitudes \(R\) is

\[
\sum_{il}(ji|kl)R_{ail}
-\sum_{bl}\left[(jl|ba)R_{blk}+(kl|ba)R_{bjl}\right]
+\sum_{bl}(ja|bl)(2R_{blk}-R_{bkl}).
\]

Set amplitudes without a core hole to zero and retain both orders of
each mixed pair. Exchanging holes with \(P\) gives the metric \(2I-P\).
Using its square root on the doubles gives a symmetric Davidson problem.
The initial trial vectors are ranked by the diagonal of this symmetric
matrix, including the first-order interactions. These terms can lower a
satellite below a one-hole state even when the two states do not couple.
When the initial subspace includes satellites, the solver also represents
each one-hole state and its first Davidson correction. This lets a relaxed
core ionization fall below a satellite of different symmetry.
The solver also adds reproducible mixtures of all two-hole, one-particle
configurations and refines extra roots beyond the requested cutoff. This
lets satellites of different symmetries compete for the last place in
the returned spectrum, even when the lowest diagonal entries miss one
of those symmetries. When restarting a search that includes satellites,
the solver retains the lower half of the Ritz space. This preserves
nearby states when the requested spectrum ends inside a cluster.
The normalized right residual in the original coordinates is bounded by
\(10^{-9}\) Ha. A failed solve raises an exception.

For the formaldehyde geometry above, selecting one core orbital
includes only the oxygen 1s one-hole state. The first root is 541.76028 eV.
Selecting two admits the carbon 1s state and lowers the first root to
294.12299 eV. Both selections give the same all-electron MP2 correlation
of −0.11721403 Ha. The full spectra (61 and 114 roots) and the 19 water
roots agree with PySCF 2.15.1 to 1e-5 eV, with MP2 within 1e-8 Ha.
These comparisons use Cartesian STO-3G, RHF energy tolerance 1e-11 Ha
and residual tolerance 1e-9, with ADC properties disabled.

### Unrestricted core ionization

For the water cation, removing an electron from either spin gives two
nearby oxygen core ionizations. Start with canonical, integer-occupied UHF
using direct Coulomb integrals without density fitting.

```python
import atomiverse as atv
import molpy
import numpy as np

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
uhf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
uhf.set_init_guess("minao")
uhf.set_convergence(1e-11, 1e-10)
uhf.calc_energy(frame)
if not uhf.converged():
    raise RuntimeError("UHF did not converge")
adc = atv.scf.UADC(uhf)
core = adc.cvs_ip_adc2(1, n_states=2)
print(core.energy_ev)  # about 563.911 and 564.705 eV
print(core.e_corr_mp2_ha)  # about -0.027665 Ha
print(adc.cvs_ip_adc2(None).energy_ev[0])  # about 25.840 eV
```

A positive `n_core` selects that many lowest occupied orbitals **per spin**,
up to the smaller occupation count. Selecting four here leaves out the
fifth alpha orbital. Pass `None` for ordinary unrestricted IP-ADC(2)
(`std::nullopt` in `ADC<UHF>{uhf}.cvs_ip_adc2(std::nullopt)`).
The solver retains the reference and reads its latest converged orbitals.
Rerun UHF after changing its settings. The Frame keeps its UHF energy.

The projection keeps one-hole states in the selected space and two-hole,
one-particle states with at least one selected hole. Equal-spin holes
form unordered pairs. Opposite-spin holes retain both core-valence
orientations. Each retained configuration contributes one dimension.
Request from one root through that total dimension across both spin
sectors. Roots include satellites and repeated energies in ascending
order. The solver eliminates high diagonal configurations and keeps low
poles explicitly. A full spectrum requires dense diagonalization.
All occupied orbitals contribute to MP2 for every projection.

### System and oracle

H₂O, charge 0, singlet; O(0,0,0.1173), H(0,±0.7572,−0.4692) Å;
`Box::cubic(30.0)`; 7 AO, 5 occ + 2 virt spatial.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −74.963023138463 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.035545651647 Ha | 1e-6 Ha | |
| **IP-ADC(2) IP1** | **0.304180883162 Ha = 8.277183500364 eV** | **1e-4 eV** | |
| IP-ADC(2) IP2 | 0.395907981066 Ha ≈ 10.773 eV | — | |
| IP-ADC(2) IP3 | 0.604352918337 Ha ≈ 16.445 eV | — | |
| IP-ADC(2) IP4 | 1.191953547066 Ha ≈ 32.435 eV | — | |
| IP-ADC(2) IP5 | 1.403753901455 Ha ≈ 38.198 eV | — | |

On this minimal basis the lowest IP is ~8.28 eV
(valence); it is not an experimental vertical IP.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `ip-adc2`, nstates=1 | 2.766 | 0.528 | **0.191** |

### References

- J. Schirmer, L. S. Cederbaum, O. Walter, *Phys. Rev. A* **28**, 1237 (1983).
  DOI [10.1103/PhysRevA.28.1237](https://doi.org/10.1103/PhysRevA.28.1237)

## Electron attachment at third order {#ea-adc3}

For a converged real canonical RHF reference, `ea_adc3(n_states=1)` returns
the lowest signed differences \(E(N+1)-E(N)\). A negative value indicates a
bound attachment. Read the dimensionless spin-summed pole strength at the
same index as the energy. A satellite can have almost zero strength.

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

mf = atv.scf.RHF("STO-3G", max_iter=200)
mf.set_init_guess("minao")
mf.set_convergence(1e-11, 1e-9)
mf.calc_energy(frame)
roots = atv.scf.ADC(mf).ea_adc3(n_states=4)
for ev, strength, residual in zip(roots.energy_ev, roots.spec_factor, roots.residual_norm_ha):
    print(ev, strength, residual)
```

The first water root is about 16.30522 eV with strength 1.93106.
The third lies at 27.43664 eV with strength 0.000606. The calculation
leaves the RHF energy on the Frame. In C++, use
`ADC<RHF>{mf}.ea_adc3(4)` and keep the reference alive.

Use direct Coulomb integrals without density fitting. EA-ADC(3) correlates
all electrons represented explicitly in the RHF reference. If RHF uses an
effective core potential (ECP), the ECP continues to represent the replaced
core electrons. They do not enter the correlation calculation.

The \(o\) occupied and \(v\) virtual spatial orbitals
must be nonempty, have integer occupations in occupied-first order and
have a positive gap. Even with a positive gap, `ea_adc3` raises
`RuntimeError` if any MP2 doubles denominator has magnitude below
\(10^{-12}\) Ha. For two HOMO and two LUMO indices, that magnitude is
twice the HOMO–LUMO gap.

Request from one to \(v+ov^2\) roots. Each full
residual norm must be at most \(10^{-9}\) Ha or the solve raises an error.

### Secular matrix and pole strengths

Following Schirmer, Cederbaum and Walter
([Phys. Rev. A 28, 1237](https://doi.org/10.1103/PhysRevA.28.1237)),
the one-particle, coupling and two-particle–one-hole blocks retain terms
through third, second and first order respectively. Both orders of a
particle pair are present, including equal indices. For particle exchange
\(P\), let \(G=2I-P\) and \(S=(I+P)/2+\sqrt{3}(I-P)/2\). In coordinates
\((p,Sr)\) the metric norm \(p^T p+r^T G r\) becomes Euclidean and the
Davidson iteration uses the symmetric matrix

\[
\begin{pmatrix}A & B^T S \\ S B & S C S^{-1}\end{pmatrix}.
\]

The particle ladder and the sum of both hole exchange interactions commute
with \(S\). The direct interaction \(J_yG\) becomes \(S J_y S\).
The full transition operator includes third-order singles and the cross
terms between first- and second-order doubles. Contracting it with each
normalized root gives orbital amplitudes \(X_q\) and strength
\(2\sum_q X_q^2\). Ground-state correlation does not shift the roots.

With \(n=o+v\), the in-memory integral blocks use \(O(n^4)\) storage.
The amplitude and density contractions cost \(O(n^6)\) once. Applying
the interacting doubles block costs \(O(ov^4+o^2v^3)\) per trial.
The solver stores trial vectors and their images instead of the full
doubles matrix.

## ea-adc2-h2-sto3g — EA-ADC(2), H₂ / STO-3G {#ea-adc2-h2-sto3g}

`ADC<RHF>::ea_adc2(n_states)` → `EAADC2Result`: strict EA-ADC(2) ISR of the
electron-attachment propagator — singles are the virtual (1p) space with
second-order intermediate \(M_{ab}\); doubles are 2p–1h with a
**zeroth-order** diagonal only; singles–doubles coupling is first order via
\((ia|bc)\). A symmetric exchange transformation permits dense diagonalization
or block Davidson in the full 1p + 2p–1h space. Roots are sorted by signed \(\omega=E(N+1)-E(N)\) in eV.
Negative values indicate bound attachment and positive values indicate
endothermic attachment. Requests beyond the virtual orbital count include
the 2p–1h sector in the initial guesses. Reference: PySCF `radc_ea`, `method='adc(2)'`, `method_type='ea'`.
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
import atomiverse as atv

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
rhf = atv.scf.RHF("STO-3G", tol=1e-12)
rhf.calc_energy(frame)
result = atv.scf.ADC(rhf).ea_adc2(n_states=2)
for energy, strength in zip(result.energy_ev, result.spec_factor):
    print(f"{energy:.6f} eV  {strength:.6f}")
print("MP2 correlation (Ha)", result.e_corr_mp2_ha)
```

### System and oracle

H₂, charge 0, singlet; H(0,0,0), H(0,0,0.74) Å;
`Box::cubic(20.0)`; 2 AO, 1 occ + 1 virt spatial.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RHF}}\) | −1.116759307396 Ha | 1e-6 Ha | reference |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.013138073590 Ha | 1e-6 Ha | |
| **EA-ADC(2) EA0 \(\omega\)** | **0.684281565504 Ha = 18.620249979933 eV** | **1e-4 eV** | |
| EA-ADC(2) EA1 \(\omega\) | 1.920840843660 Ha ≈ 52.269 eV | 1e-7 Ha | |

On this minimal basis the LUMO is unbound relative
to the \(N\)-electron ground state (EA0 ≈ 18.62 eV endothermic); STO-3G
attachment roots for H₂ are basis-limited, so do not treat the 18.62 eV pin as
a physical electron affinity. The two pole strengths are approximately
1.989501 and 0.010513.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `ea-adc2`, nstates=1 | 0.735 | 0.157 | **0.213** |
