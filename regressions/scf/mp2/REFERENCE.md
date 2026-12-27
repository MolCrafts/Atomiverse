# scf/mp2

One case; every section below is run by `atv_regressions --case scf/mp2` and keeps its own oracle record.

The `scs-mp2-h2o-sto3g`, `frozen-core-mp2-h2o` and `mp2-water-chain` sections accept
`--device=cpu|cuda|both`. Their CUDA implementation uses the same geometries,
bases, frozen-core choices and external PySCF energy pins below, with a
1e-6 Hartree tolerance on the correlated total, correlation and available
spin-channel pins. CUDA additionally checks Frame total-energy output in eV,
the read-only Frame entry, nested accumulation and explicit rejection of
unsupported force requests. These are energy gates; they do not establish
CUDA MP2 gradients, device residency or performance.

## Eight-water canonical RMP2 / STO-3G

The `mp2-water-chain` section runs on CPU and CUDA. Molecule `w=0..7`
has O(4w, 0, 0.1173), H(4w, 0.7572, -0.4692),
H(4w, -0.7572, -0.4692), in Angstrom. This extends the single-water pin
to 56 AOs and tests the translated, separated system used by the scaling
benchmark. All five energies use a 1e-6 Hartree absolute gate.

Offline oracle: PySCF 2.11.0, `cart=True`, `basis='sto-3g'`, RHF
`init_guess='1e'`, `conv_tol=1e-12`, `max_cycle=200`, `diis_space=8`,
`diis_start_cycle=1`, `damp=0`; then `mp.MP2(mf).kernel()`.
An independent MINAO-started solve agrees within 2e-10 Hartree on the
correlated total. Oracle runs are manual; the executable has no PySCF
dependency. The local oracle build has no OpenMP, so its wall time is not
a performance comparison.

| Quantity | Hartree |
| --- | ---: |
| HF | -599.6949297548834 |
| Correlation | -0.2851551624659191 |
| Opposite spin | -0.2688466882176113 |
| Same spin | -0.016308474248307774 |
| Total | -599.9800849173494 |


## Reference — H2O RMP2/STO-3G analytic nuclear gradient

Oracle protocol: offline PySCF pin (`tools/pyscf_oracle/pin_scf.py`); numbers
hard-coded below. **Never** import PySCF from CMake/ctest.

| Field | Value |
|---|---|
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| Basis | STO-3G, **Cartesian** (`cart=True`) |
| Method | RHF → canonical RMP2 (no frozen core) |
| Convergence | `conv_tol = 1e-12` |
| PySCF version | 2.14.0 |
| Command | `python tools/pyscf_oracle/pin_scf.py mp2 --geom water --basis sto-3g --grad --conv-tol 1e-12` |
| **E_HF** | **−74.963023138463 Ha** |
| **E_corr** | **−0.035545651647 Ha** |
| **E_MP2** | **−74.998568790110 Ha** |
| Gate | element-wise 1e-5 Ha/Bohr; translational invariance 1e-8 Ha/Bohr |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`mp.MP2(mf).run(); m2.nuc_grad_method().kernel()`. Molecule in the yz-plane →
x components numerically zero (~1e-16).

| Atom | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| O  | 0 | 0 | −9.528798092138e-02 |
| H  | 0 | −3.796971346463e-02 | +4.764399046069e-02 |
| H  | 0 | +3.796971346463e-02 | +4.764399046069e-02 |

Σ over atoms ≈ (0, 0, 0) to ~1e-15 Ha/Bohr.

### Why 1e-5 Ha/Bohr

PySCF and Atomiverse both deliver **analytic** RMP2 gradients (Lagrangian
1-RDM + non-separable 2-RDM + Z-vector on ¹(A+B)). Agreement to ~1e-6–1e-8 is
expected on this minimal system; the regression gate is a looser 1e-5 Ha/Bohr
to cover packing / AO-slice assembly noise without masking a missing response
or 2-RDM term (those errors are typically ≥1e-3 Ha/Bohr).

Literature: Pople, Krishnan, Schlegel, Binkley, *Int. J. Quantum Chem. Symp.*
**13**, 225 (1979); Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure
Theory*, response / gradient chapters; PySCF `pyscf.grad.mp2`.


## H2O frozen-core RMP2/6-31G* — e_corr + e_tot pins

Closed-shell Møller–Plesset second-order (RMP2) with **frozen O 1s** on
water / 6-31G*. Axis extension after plain RMP2
(`regressions/scf/mp2`) and `ump2-o2-sto3g`: same observable pair
(`e_corr`, `e_tot`) with the frozen-core axis (lowest occupied MO excluded
from the correlation sum).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py mp2-fc`.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet (\(2S=0\)) |
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) — pin_scf `water` preset |
| Basis | 6-31G* (`6-31g*`) |
| Angular convention | Cartesian (`cart=True`; Pople `*` → Cartesian \(d\), Atomiverse default) |
| SCF | RHF, `conv_tol=1e-12` |
| Post-HF | `pyscf.mp.MP2(mf, frozen=1).run()` — freeze lowest occupied MO (O 1s) |
| AO count | 19 (Cartesian 6-31G* on H₂O) |
| Occupied MOs | 5; correlating occupied = 4 after freeze |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py mp2-fc \
    --geom water --basis 6-31g* --frozen 1 --conv-tol 1e-12
```

Equivalent explicit script:

```python
import pyscf
from pyscf import gto, scf, mp

mol = gto.M(
    atom="""
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""",
    basis="6-31g*",
    cart=True,
    unit="Angstrom",
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
e_hf = mf.kernel()                    # -76.010504988257 Ha
m2 = mp.MP2(mf, frozen=1).run()       # freeze O 1s
## m2.e_corr  -> -0.186119540118 Ha
## m2.e_tot   -> -76.196624528375 Ha
## Full (unfrozen) RMP2 e_corr ≈ -0.188521600925 Ha for comparison
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −76.010504988257 | 1e-8 Ha (reference only; not the product gate) |
| \(E_{\mathrm{corr}}\) (frozen-core RMP2) | −0.186119540118 | **1e-6 Ha** |
| \(E_{\mathrm{tot}}\) = \(E_{\mathrm{RHF}}+E_{\mathrm{corr}}\) | −76.196624528375 | **1e-6 Ha** |

Cross-check: unfrozen RMP2 on the same geometry/basis/cart/tol gives
\(E_{\mathrm{corr}}\approx-0.188521600925\,\mathrm{Ha}\)
(\(E_{\mathrm{tot}}\approx-76.199026589182\,\mathrm{Ha}\)); freezing O 1s
raises \(E_{\mathrm{corr}}\) by \(\sim 2.4\,\mathrm{mHa}\), as expected for
excluding core correlation on a single first-row heavy atom.

### Screening error in the cached canonical transform

The performance row `rmp2.631gs.frozen.energy` uses eleven waters and
freezes eleven orbitals. It compares the same five energies as the
eight-water case against fresh PySCF calls. The CPU path uses the RHF
Coulomb cache only when its estimated screening error is at most
\(10^{-7}\) Ha. Otherwise it repeats the transform with dense integrals.

Let \(B\) be the Frobenius bound on discarded Cartesian integrals from
`ExactJK::coulomb_cache_frobenius_bound`. With \(h\) the highest active
occupied energy and \(d_a=\epsilon_a-h\), the positive denominator magnitude
is at least \(2\sqrt{d_a d_b}\). In Cartesian coordinates take \(O=C_o\)
and \(V_a=C_a/(2d_a)^{1/4}\). Symmetry within each AO pair means only
the symmetric part of \(OXV^T\) contributes. Expanding its squared Frobenius
norm and bounding the cross term by Cauchy–Schwarz gives
\(\|\mathrm{sym}(OXV^T)\|_F^2\le
(\|O\|_2^2\|V\|_2^2+\|O^TV\|_2^2)\|X\|_F^2/2\).
Applying this map to both pairs bounds the error in the denominator-weighted
tensor by \(\delta=B(\|O\|_2^2\|V\|_2^2+\|O^TV\|_2^2)/2\).

For weighted tensor \(G\) and antisymmetric projection \(P\), the spin
energies are \(-\|G\|_F^2\) and \(-2\|PG\|_F^2\). Since projection cannot
increase the error, the respective bounds are
\(\delta(2\sqrt{-E_{OS}}+\delta)\) and
\(2\delta(\sqrt{-2E_{SS}}+\delta)\). Both bounds and their sum weighted
by absolute spin scales must fit the budget. Gram matrices and their
eigenvalues cost cubic time and quadratic space in the AO count.

### Python frozen-core replay

Pass `frozen=1` to `scf.MP2(rhf, frozen=1).run(frame)`. RHF still treats
all ten electrons. Only the correlation step excludes O 1s, leaving four
occupied and fourteen virtual orbitals. Use `frozen=0` for all five occupied
orbitals. The archived C++ case is `frozen-core-mp2-h2o.cpp`.

Run `python -m tools.pyscf_oracle.pin_rmp2` from the repository root.
The last two records use the geometry and Cartesian basis above, a core
Hamiltonian guess, eight threads, DIIS space 8 from cycle 1, no damping,
energy tolerance 1e-12 Ha, gradient tolerance 1e-8 and at most 200 cycles.
PySCF's `mp/mp2.py` selects active columns with `get_frozen_mask` before
`RMP2.ao2mo` transforms the occupied–virtual pairs. Its `kernel` returns
the unscaled spin contributions without retaining doubles amplitudes
(`with_t2=False`). The following energies are in Hartree.

| PySCF | Frozen | RHF | Total | Correlation | Opposite spin | Same spin |
|---|---:|---:|---:|---:|---:|---:|
| 2.15.1 | 1 | -76.01050498825717 | -76.19662452851021 | -0.18611954025304994 | -0.13848888173907623 | -0.047630658513973724 |
| 2.15.1 | 0 | -76.01050498825711 | -76.19902658931797 | -0.1885216010608573 | -0.14021538629294913 | -0.04830621476790818 |

With Atomiverse, molpy, PySCF and the benchmark dependencies installed,
run this from the repository root. Both adapters start a fresh RHF.
The frozen checks retain the historical total and correlation above and
the spin pins from the public canonical RMP2 table below.

```python
from benchmarks.scf.bench_rmp2 import SPEC
from benchmarks.scf.hf import atv_adapter, pyscf_adapter

row = SPEC.rows[0]
water = row.systems[0]
participants = {p.id: p for p in row.participants}
keys = ("hf_energy_hartree", "energy_hartree", "correlation_energy_hartree",
        "opposite_spin_energy_hartree", "same_spin_energy_hartree")
pins = {
    1: (-76.010504988257, -76.196624528375, -0.186119540118,
        -0.1384888817393655, -0.04763065851424264),
    0: (-76.01050498825711, -76.19902658931797, -0.1885216010608573,
        -0.14021538629294913, -0.04830621476790818),
}
limits = (1e-8, 1e-6, 1e-6, 1e-6, 1e-6)
cpu = {}
for frozen, expected in pins.items():
    model = {**row.model, "basis": "6-31G*", "frozen": frozen}
    case = row.model_copy(update={"model": model, "systems": [water]})
    for name, adapter in (("pyscf.cpu", pyscf_adapter), ("atv.cpu", atv_adapter)):
        obs = adapter(case, water, participants[name], threads=8)()["observables"]
        print(name, frozen, obs)
        for key, pin, limit in zip(keys, expected, limits, strict=True):
            assert abs(obs[key] - pin) <= limit, (name, frozen, key, obs[key], pin)
        if name == "atv.cpu":
            cpu[frozen] = obs
assert abs(cpu[1][keys[0]] - cpu[0][keys[0]]) <= 1e-8
assert cpu[1][keys[2]] - cpu[0][keys[2]] > 0.002
# Substituting the all-electron energies must fail both frozen gates,
# even without inspecting the reported frozen count.
for i in (1, 2):
    assert abs(cpu[0][keys[i]] - pins[1][i]) > limits[i]
```

### Notes

- PySCF's `frozen=1` freezes the lowest occupied spatial MO (O 1s on water);
  this matches the usual “frozen core” chemistry convention for H₂O (no
  core orbitals on H).
- Domain path under `regressions/scf/` matches other Gaussian post-HF cases
  (`posthf-eri-block-mp2`, `ump2-o2-sto3g`); slug = queue id
  `frozen-core-mp2-h2o`.


## H2O SCS-MP2/STO-3G — e_corr pin

Spin-component-scaled second-order Møller–Plesset (SCS-MP2) on water /
STO-3G. Axis extension after plain RMP2 (`regressions/scf/mp2`)
and `frozen-core-mp2-h2o`: same RMP2 doubles sum, reweighted by Grimme’s
opposite-spin / same-spin scales.

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py scs-mp2`.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet (\(2S=0\)) |
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) — pin_scf `water` preset |
| Basis | STO-3G (`sto-3g`) |
| Angular convention | Cartesian (`cart=True`; STO-3G has no \(d\), cart is a no-op) |
| SCF | RHF, `conv_tol=1e-12` |
| Post-HF | `pyscf.mp.MP2(mf).run()` then Grimme SCS: \(E_{\mathrm{corr}}^{\mathrm{SCS}} = \tfrac13 E_{\mathrm{SS}} + 1.2\,E_{\mathrm{OS}}\) |
| AO count | 7 |
| Occupied spatial MOs | 5 |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py scs-mp2 \
    --geom water --basis sto-3g --conv-tol 1e-12
```

Equivalent explicit script:

```python
import pyscf
from pyscf import gto, scf, mp

mol = gto.M(
    atom="""
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""",
    basis="sto-3g",
    cart=True,
    unit="Angstrom",
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
e_hf = mf.kernel()                 # -74.963023138463 Ha
m2 = mp.MP2(mf).run()
## m2.e_corr_ss -> -0.002029831562 Ha
## m2.e_corr_os -> -0.033515820085 Ha
## m2.e_corr    -> -0.035545651647 Ha  (plain RMP2)
## m2.emp2_scs  -> -0.040895594623 Ha  (= e_ss/3 + 1.2*e_os)
## m2.e_tot_scs -> -75.003918733086 Ha
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.963023138463 | 1e-7 Ha (reference only; not the product gate) |
| \(E_{\mathrm{OS}}\) (unscaled) | −0.033515820085 | 1e-6 Ha (diagnostic) |
| \(E_{\mathrm{SS}}\) (unscaled) | −0.002029831562 | 1e-6 Ha (diagnostic) |
| \(E_{\mathrm{corr}}\) (plain RMP2) | −0.035545651647 | 1e-6 Ha (diagnostic; OS+SS) |
| \(E_{\mathrm{corr}}^{\mathrm{SCS}}\) | **−0.040895594623** | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}^{\mathrm{SCS}}\) | −75.003918733086 | 1e-6 Ha |

Cross-check: \(E_{\mathrm{corr}}^{\mathrm{SCS}} = \tfrac13 E_{\mathrm{SS}} + 1.2\,E_{\mathrm{OS}}\)
recovers the pin to machine precision; SCS is more negative than plain RMP2
on this system by \(\sim 5.3\,\mathrm{mHa}\) (OS up-weighted, SS down-weighted).

### Python spin scaling

Regenerate [the PySCF 2.15.1 records](spin-scaling.jsonl) from the same
water geometry above with Cartesian STO-3G and no frozen orbitals.

```sh
for method in mp2 scs-mp2 sos-mp2; do
    python tools/pyscf_oracle/pin_scf.py "$method" --geom water --basis sto-3g --cart --conv-tol 1e-12 || exit 1
done | jq -c . > regressions/scf/mp2/spin-scaling.jsonl
```

PySCF `mp/mp2.py:kernel` contracts the occupied–virtual integrals with
the doubles amplitudes. Opposite spin is the direct sum D and same spin
is D minus the exchange sum. For `scf.MP2(rhf, os_scale=a, ss_scale=b)`,
compare the unchanged channels and the correlation a OS + b SS.
The correlated total is `e_tot_mp2_ha`. The pin's `e_tot_ha` is RHF.
Jung SOS uses (1.3, 0). Weighting the SCS record's raw channels by
(0.25, 1.75) and (0, 1) gives -0.011931160254477 and
-0.002029831561832 Ha. Add `e_hf_ha` to each for the total.
The Python water gate is absolute 1e-8 Ha for every energy and
1e-8 eV for conversion of the computed total to Frame units.

### Notes

- Product regression `reg_scs-mp2-h2o-sto3g.cpp` asserts the hard-coded
  SCS \(E_{\mathrm{corr}}\) (and \(E_{\mathrm{tot}}\)) pins — no live PySCF, no
  reading this file at ctest time. Public path:
  ```cpp
  ATV::cpu::scf::MP2 mp(rhf);
  mp.os_scale = 1.2;
  mp.ss_scale = 1.0 / 3.0;
  auto r = mp.run(frame);
  ```
- Grimme, S. *J. Chem. Phys.* **118**, 9095 (2003). Scales match PySCF’s
  `emp2_scs` property (`e_corr_ss/3 + e_corr_os*1.2`).
- Domain path under `regressions/scf/` matches other Gaussian post-HF cases
  (`posthf-eri-block-mp2`, `frozen-core-mp2-h2o`, `ump2-o2-sto3g`); slug = queue id
  `scs-mp2-h2o-sto3g`.


## O2 triplet UMP2/STO-3G — e_corr + e_tot pins

Open-shell Møller–Plesset second-order (UMP2) on a UHF reference for
triplet O₂ / STO-3G. Axis extension after plain RMP2
(`regressions/scf/mp2`): same observable pair (`e_corr`, `e_tot`)
on an unrestricted open-shell reference.

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py ump2`.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | O₂, charge 0, spin \(2S=2\) (triplet, \(S=1\)) |
| Geometry (Å) | O(0, 0, 0); O(0, 0, 1.2075) — same as `o2_rohf_sto3g` |
| Basis | STO-3G |
| Angular convention | Cartesian (`cart=True`; STO-3G has no \(d\), cart flag is inert but recorded) |
| SCF | UHF, `conv_tol=1e-12` |
| Post-HF | `pyscf.mp.UMP2(mf).run()` (no frozen core) |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py ump2 \
    --geom o2 --basis sto-3g --spin 2 --conv-tol 1e-12
```

Equivalent explicit script:

```python
import pyscf
from pyscf import gto, scf, mp

mol = gto.M(
    atom="O 0 0 0; O 0 0 1.2075",
    basis="sto-3g",
    spin=2,
    cart=True,
    unit="Angstrom",
)
mf = scf.UHF(mol)
mf.conv_tol = 1e-12
e_hf = mf.kernel()           # -147.633946785450 Ha
m2 = mp.UMP2(mf).run()
## m2.e_corr  -> -0.096393144130 Ha
## m2.e_tot   -> -147.730339929580 Ha
## mf.spin_square() -> (2.003410857681, ~3.002)  # residual UHF contamination
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{UHF}}\) | −147.633946785450 | 1e-8 Ha (reference only; not the product gate) |
| \(E_{\mathrm{corr}}\) (UMP2) | −0.096393144130 | **1e-6 Ha** |
| \(E_{\mathrm{tot}}\) = \(E_{\mathrm{UHF}}+E_{\mathrm{corr}}\) | −147.730339929580 | **1e-6 Ha** |

Cross-check vs existing ROHF/UHF pins in `o2_rohf_sto3g/REFERENCE.md`:
UHF total energy matches that table (−147.633946785450 Ha) to the shared
digits; ⟨S²⟩ − 2 ≈ 3.410858×10⁻³ (same contamination).

### Notes

- Product regression `reg_ump2-o2-sto3g.cpp` asserts **only** the hard-coded pins
  above — no live PySCF, no reading this file at ctest time. ROHF density
  warm-start is required so UHF lands on the same minimum as PySCF.
- UMP2 is spin-contaminated when the UHF reference is; the pins are the
  raw (unprojected) UMP2 energies as returned by PySCF `mp.UMP2`.
- Domain path under `regressions/scf/` matches other Gaussian post-HF cases
  (`posthf-eri-block-mp2`, `frozen-core-mp2-h2o`); slug = queue id `ump2-o2-sto3g`.


## Open-shell UMP2 spin channels

[Standalone C++ case](ump2-open-shell.cpp), linked against `atomiverse` with HF
enabled. The reference is PySCF 2.15.1, Cartesian STO-3G, all electrons
correlated, unscaled. All three UHF calculations printed `converged: true`.

```bash
python tools/pyscf_oracle/pin_scf.py ump2 --geom o2 --basis sto-3g --charge 0 --spin 2 --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py ump2 --geom oh --basis sto-3g --charge 0 --spin 1 --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py ump2 --geom water --basis sto-3g --charge 1 --spin 1 --conv-tol 1e-12
```

| PySCF 2.15.1 field (Ha) | O₂ (9α, 7β) | OH (5α, 4β) | H₂O⁺ (5α, 4β) |
|---|---:|---:|---:|
| `e_hf_ha` | -147.6339467854502 | -74.3626332768421 | -74.65589871362084 |
| `e_corr_ss_ha` | -0.045877590878761185 | 0.0 | -0.0016351229571212123 |
| `e_corr_os_ha` | -0.050515553251017656 | -0.015799144730521106 | -0.026030203117600275 |
| `e_corr_ha` | -0.09639314412977884 | -0.015799144730521106 | -0.027665326074721486 |
| `e_tot_mp2_ha` | -147.73033992958 | -74.37843242157263 | -74.68356403969557 |

PySCF's `pyscf/mp/ump2.py` (`_make_eris`, `kernel`) transforms the αα, αβ
and ββ occupied–virtual blocks. With \(G=(ia|jb)\), \(X=(ib|ja)\) and
\(\Delta=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b\), the opposite-spin sum
uses \(G^2/\Delta\) once. For each same-spin block the CPU sums
\((G-X)^2/(4\Delta)\). Swapping the two virtual indices preserves the
denominator, so this equals the summed PySCF expression
\(G(G-X)/(2\Delta)\). The dense four-step transform costs \(O(N^5)\)
time and \(O(N^4)\) storage.

The client seeds O₂ with converged ROHF densities to select the same UHF
root. For OH it prepares a common π density with CPU UHF (energy tolerance
1e-12 Ha, gradient tolerance 1e-13, 200 iterations). H₂O⁺ uses the default
guess. Only the initial spin densities are shared. Each backend solves UHF
independently and uses its own orbitals and energies for MP2.
The client requires UHF convergence and absolute error below 1e-8 Ha on
`uhf.energy()` before comparing the two channels, correlation and total
at 1e-6 Ha each against the original records. CPU and FP64 CUDA also require
all five energies to agree with the tight records below to 1e-9 relative,
without a floor for nonzero values. A zero pin always uses 1e-12 Ha
absolute. Channel and total additivity and the Frame total converted
from eV must agree within 1e-12 Ha. OH has two β virtuals, so the ββ space
is nonempty even though its same-spin pin vanishes by symmetry.

With HF and CUDA enabled, compile the same client as CUDA C++20 and link
against `atomiverse`. It passes identical geometries, occupations and initial
guesses to `MP2<UHF>{uhf}.run(frame, guess)` and
`cuda::scf::MP2{cuda_uhf}.run(frame, guess)`. Both use an SCF tolerance of
1e-12 and a 200-iteration cap. CPU UHF also uses the tight PySCF orbital
gradient threshold of 1e-11. Both must match the PySCF pins above. The
five energies must also agree between backends to 1e-9 relative in FP64.
For the symmetry zero in OH, use 1e-12 Ha absolute. In single mode the
Frame stores coordinates in FP32 without a correction column. Round the
input coordinates once to FP32 before both solves so both Hamiltonians
use the same geometry. Keep the original PySCF pins and tolerances.

For a convergence diagnostic, repeat the OH input with PySCF 2.15.1,
setting `mf.conv_tol_grad = 1e-11`, `mf.diis_space = 12` and
`mf.max_cycle = 200` before `mf.kernel()`. At unchanged `conv_tol = 1e-12`
this gives `e_corr_ha = -0.015799144746820207`. The orbital-gradient norm
drops from 1.818e-9 to 6.598e-12. The two PySCF correlation energies differ
by 1.032e-9 relative. The original OH OS and correlation
errors were 1.061e-9 relative on CPU and 1.037e-9 on CUDA.

### Tight UHF orbital gradients

All three PySCF 2.15.1 runs printed `converged: true` with the same Cartesian
basis, occupations and geometries as above.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
common=(tools/pyscf_oracle/pin_scf.py ump2 --basis sto-3g --cart --conv-tol 1e-12 --conv-tol-grad 1e-11 --max-cycle 200 --diis-space 12)
python "${common[@]}" --geom o2 --charge 0 --spin 2
python "${common[@]}" --geom oh --charge 0 --spin 1
python "${common[@]}" --geom water --charge 1 --spin 1
```

| PySCF 2.15.1 field (Ha) | O₂ (9α, 7β) | OH (5α, 4β) | H₂O⁺ (5α, 4β) |
|---|---:|---:|---:|
| `e_hf_ha` | -147.63394678545026 | -74.3626332768421 | -74.65589871362087 |
| `e_corr_ss_ha` | -0.045877590878163024 | 0.0 | -0.0016351229574226352 |
| `e_corr_os_ha` | -0.05051555324335851 | -0.01579914474682017 | -0.02603020312376542 |
| `e_corr_ha` | -0.09639314412152153 | -0.01579914474682017 | -0.027665326081188053 |
| `e_tot_mp2_ha` | -147.73033992957178 | -74.37843242158893 | -74.68356403970206 |

### CPU transform and cache error

For spin \(s\), put \(P_s=o_s v_s\). Like PySCF 2.15.1
(`pyscf/ao2mo/incore.py`, `general` and `half_e1`), the CPU first rotates
one symmetric AO pair into occupied–virtual products. It reuses the
\(P_\alpha\) rows for both αα and αβ, then replaces them with the β rows
for ββ. Each second rotation unpacks one symmetric matrix and computes
\(C_o^T A C_v\) with two BLAS products. The dense path instead contracts
the leading AO indices in panels of occupied orbitals. Both paths take
\(O(N^5)\) time and \(O(N^4)\) peak storage, with one spin block at a time
and no amplitude tensor. Empty excitation spaces contribute zero.

Let \(q\) bound each omitted Cartesian integral. If \(N_\mathrm{cart}^2 q\)
exceeds 1e-12 Ha, a private copy of the packed UHF or ROHF cache fills only newly
admitted quartets at Schwarz cutoff \(10^{-16}/N_\mathrm{cart}^2\).
The tighter cutoff leaves room for amplification by diffuse virtual
orbitals. The converged reference stays unchanged. With the resulting bound
\(q'\), the denominator-weighted perturbation for spin pair \(st\) is at most

\[
\delta = \frac{N_\mathrm{cart}^2 q'}{\sqrt{\min(-\Delta)}}
 \|C_o^s\|_2\|C_v^s\|_2\|C_o^t\|_2\|C_v^t\|_2 .
\]

For spherical bases use Cartesian coefficients after applying the basis
map. The same-spin projection \((G-X)/2\) cannot increase this norm.
Each channel error is bounded by \(\delta(2\sqrt{|E|}+\delta)\).
Sum the two same-spin bounds and use absolute scale factors for correlation
and total. If any bound exceeds half the 1e-9 relative tolerance on its
computed energy, recompute with dense integrals. A computed zero therefore
requires a zero bound or dense evaluation.

### Water-chain timing

Build `atv_perf` with HF and benchmarks enabled. From the repository root,
with PySCF 2.15.1 installed and the build in `build/hf`, run

~~~bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python benchmarks/perf/scf/time_ump2.py build/hf/bin/atv_perf --size 13 --threads 2
~~~

The cation has 39 atoms, 91 AOs and 65α/64β electrons, the largest chain
within the paired case's 4 GiB workspace estimate. PySCF starts from its
`1e` guess. Both timed calls start from the resulting spin densities, in
the same normalized STO-3G AO order. Both use energy tolerance 1e-12 Ha,
gradient tolerance 1e-10, no separate density test and at most 200 cycles.
Discard sample zero and compare the best of five alternating complete
UHF + UMP2 calls. Each pair checks all five energies at 1e-9 relative
(1e-12 Ha for zero). The `seeded` benchmark variant reads the two row-major
density matrices from standard input, α first.

### Device transform

The device transform keeps the UHF AO integrals and spin orbitals resident.
For a panel of \(B\) occupied columns, cuBLAS multiplies
\((C_i^s)^T\) by the AO tensor viewed as an \(N\times N^3\) matrix.
Batched products with \(C_v^s\) over the remaining AO pairs produce
\([B,v_s,N,N]\) in column-major order. Both αα and αβ reuse this half.
For right spin \(t\), batch the \(C_o^t\) contraction over the last AO
index and multiply by \(C_v^t\). The two outputs share the first buffer
because \(B v_s o_t(N+v_t)\le B N^3\). CUB reads each integral at
\(i+B(a+v_s(j+o_t b))\) with panel-local \(i\), swapping \(a,b\) for
equal-spin exchange. It uses the CPU channel expressions above.
Transform work is \(O(N^5)\) with \(O(BN^3)\) extra storage. The
device combines the two reduced channels with the requested scale factors
and writes the correlated total to the Frame in eV.

## Reference — O₂ UMP2/STO-3G analytic nuclear gradient

Oracle protocol: offline PySCF pin (`tools/pyscf_oracle/pin_scf.py`); numbers
hard-coded below. **Never** import PySCF from CMake/ctest.

| Field | Value |
|---|---|
| Geometry (Å) | O(0, 0, 0); O(0, 0, 1.2075) — same as `ump2-o2-sto3g` / `o2_rohf_sto3g` |
| Basis | STO-3G, **Cartesian** (`cart=True`) |
| Method | UHF (spin \(2S=2\) triplet) → canonical UMP2 (no frozen core) |
| Convergence | `conv_tol = 1e-12` |
| PySCF version | 2.14.0 |
| Command | `python tools/pyscf_oracle/pin_scf.py ump2 --geom o2 --basis sto-3g --spin 2 --conv-tol 1e-12 --grad` |
| **E_UHF** | **−147.633946785450 Ha** |
| **E_corr** | **−0.096393144130 Ha** |
| **E_UMP2** | **−147.730339929580 Ha** |
| Gate | element-wise 1e-5 Ha/Bohr; translational invariance 1e-8 Ha/Bohr |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`mp.UMP2(mf).run(); m2.nuc_grad_method().kernel()`. Collinear diatomic on z →
x,y components numerically zero (~1e-16).

| Atom | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| O  | 0 | 0 | +1.665132663664e-01 |
| O  | 0 | 0 | −1.665132663664e-01 |

Σ over atoms ≈ (0, 0, 0) to ~1e-15 Ha/Bohr.

### Why 1e-5 Ha/Bohr

PySCF and Atomiverse both deliver **analytic** UMP2 gradients (spin-resolved
Lagrangian 1-RDM + non-separable 2-RDM + unrestricted Z-vector on (A+B)).
Agreement to ~1e-6–1e-8 is expected on this minimal system; the regression gate
is a looser 1e-5 Ha/Bohr to cover packing / AO-slice assembly noise without
masking a missing response or 2-RDM term (those errors are typically ≥1e-3
Ha/Bohr).

Literature: Pople, Krishnan, Schlegel, Binkley, *Int. J. Quantum Chem. Symp.*
**13**, 225 (1979); Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure
Theory*, response / gradient chapters; PySCF `pyscf.grad.ump2`.

### Multi-minima note

Cold UHF from the core Hamiltonian often lands on a higher local solution for O₂. MINAO, PySCF's default, reaches the lower one. The
regression warm-starts from ROHF densities (same path as `ump2-o2-sto3g`) so
UHF lands on the PySCF minimum used for the pin.

### Fair wall twin (perf gate)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/pyscf_oracle/fair_bench.py --method ump2_grad --geom o2 \
    --basis sto-3g --spin 2 --repeat 3 -- ./build/regressions/reg_ump2-grad-o2-sto3g
```

| Side | median wall (s) |
|---|---|
| PySCF 2.14.0 UHF+UMP2+grad | 0.296 |
| Atomiverse `reg_ump2-grad-o2-sto3g` | 0.404 |
| **ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\)** | **1.37** |
| within_10x | **true** |


## O2 triplet ROMP2/STO-3G — e_corr + e_tot pins

Restricted open-shell Møller–Plesset second-order (ROMP2) on an ROHF
reference for triplet O₂ / STO-3G. Axis extension after `ump2-o2-sto3g`:
same geometry/basis/spin, but the **spin-pure** ROHF determinant instead of
a spin-contaminated UHF one. Product gate: `e_corr` (and consistency of
`e_tot`).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py romp2`.

### Python open-shell replay with PySCF 2.15.1

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python tools/pyscf_oracle/pin_scf.py romp2 --geom o2 --basis sto-3g --cart --charge 0 --spin 2 --conv-tol 1e-12
```

The converged ROHF reference gave −147.63216699068235 Ha.
`pyscf.scf.addons.convert_to_uhf` splits the occupations without another
SCF solve. In `pyscf/mp/mp2.py`, `MP2Base.kernel` can select iterative
amplitudes for this noncanonical reference. Set `exclude_t1=True` on
`mp.UMP2(mf)` to retain the 2.14.0 diagonal-denominator doubles sum.
The energy-only call uses `kernel(with_t2=False)`.

| PySCF 2.15.1 (Ha) | Same spin | Opposite spin | Correlation | Total |
|---|---:|---:|---:|---:|
| Diagonal denominators | −0.04701174217640009 | −0.049706974215507814 | −0.0967187163919079 | −147.72888570707426 |
| Default iterative diagnostic | — | — | −0.09788382387595722 | −147.7300508145583 |

Use the [Python example](../../../docs/tutorial/methods/scf-mp2.md#compare-ump2-and-romp2-on-triplet-oxygen)
to compare `scf.MP2(mf).run(frame)` against the diagonal row and the
[tight UHF pins](#tight-uhf-orbital-gradients). Check the reference first
within 1e-8 Ha and each channel, correlation and total within 1e-6 Ha.
For UHF also require 1e-9 relative on nonzero tight pins and 1e-12 Ha
on zero. Check channel addition, total addition and the converted Frame
total within 1e-12 Ha. The live comparison in
`benchmarks/scf/bench_open_shell_mp2.py` also covers the ethyl doublet
(9α, 8β) in spherical def2-TZVP using `benchmarks/systems/dft.json`.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | O₂, charge 0, spin \(2S=2\) (triplet, \(S=1\)) |
| Geometry (Å) | O(0, 0, 0); O(0, 0, 1.2075) — same as `o2_rohf_sto3g` |
| Basis | STO-3G |
| Angular convention | Cartesian (`cart=True`; STO-3G has no \(d\), cart flag is inert but recorded) |
| SCF | ROHF (9α, 7β), `conv_tol=1e-12` |
| Post-HF | `pyscf.mp.UMP2(mf_rohf).run()` (PySCF converts ROHF→UHF view then UMP2) |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Method note (PySCF convention)

PySCF has no separate `mp.ROMP2` class in 2.14.0. Calling `mp.MP2` /
`mp.UMP2` on an ROHF object:

1. Converts ROHF → UHF (`addons.convert_to_uhf`): shared spatial \(C\),
   occupations \(n_\alpha / n_\beta\), and **semi-canonical** orbital
   energies \(\varepsilon_i^\sigma = (C^\dagger F_\sigma C)_{ii}\) tagged as
   `mo_energy.mo_ea` / `mo_eb` (not the Roothaan \(F_{\mathrm{eff}}\)
   eigenvalues).
2. Runs raw (unprojected) UMP2 on that UHF-shaped view.

Atomiverse `ROHF::mp2` implements the same: true spin Focks
(`F_alpha_uncoupled_` / `F_beta_uncoupled_`) → diagonal MO energies →
`ump2_energy` kernel. Spin purity of the ROHF reference is preserved
(\(\langle S^2\rangle = S(S+1)\)); only the denominators are spin-resolved.

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py romp2 \
    --geom o2 --basis sto-3g --spin 2 --conv-tol 1e-12
```

Equivalent explicit script:

```python
import pyscf
from pyscf import gto, scf, mp

mol = gto.M(
    atom="O 0 0 0; O 0 0 1.2075",
    basis="sto-3g",
    spin=2,
    cart=True,
    unit="Angstrom",
)
mf = scf.ROHF(mol)
mf.conv_tol = 1e-12
e_hf = mf.kernel()           # -147.632166990682 Ha
m2 = mp.UMP2(mf).run()
## m2.e_corr  -> -0.096718716392 Ha
## m2.e_tot   -> -147.728885707074 Ha
## mf.spin_square() -> (2.0, 3.0)
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{ROHF}}\) | −147.632166990682 | 1e-8 Ha (reference only; not the product gate) |
| \(E_{\mathrm{corr}}\) (ROMP2) | −0.096718716392 | **1e-6 Ha** |
| \(E_{\mathrm{tot}}\) = \(E_{\mathrm{ROHF}}+E_{\mathrm{corr}}\) | −147.728885707074 | **1e-6 Ha** |

Cross-check vs `o2_rohf_sto3g/REFERENCE.md`: ROHF total matches
(−147.632166990682 Ha). Cross-check vs `ump2-o2-sto3g`: UHF is lower
(−147.633946785450) and UMP2 \(E_{\mathrm{corr}}\) differs
(−0.096393144130) because the reference orbitals/energies differ.

### Performance

Fair wall-time vs PySCF (same geometry/basis/method class; median of ≥3
runs). Command:

```bash
export LD_LIBRARY_PATH="$LIBRARY_PATH:$LD_LIBRARY_PATH"
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method romp2 --geom o2 --basis sto-3g --spin 2 --repeat 3 -- \
    ./build/regressions/reg_romp2-o2-sto3g
```

| Side | Median wall (s) | Notes |
|---|---|---|
| PySCF 2.14.0 | 0.118 | `ROHF` + `UMP2` (OMP_NUM_THREADS=1) |
| Atomiverse | 0.162 | `reg_romp2-o2-sto3g` (OMP_NUM_THREADS=1) |
| **ratio** \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\) | **1.37** | target ≤ 10.0 ✓ |

Recorded 2026-07-23 with `fair_bench.py --method romp2 --repeat 3`.
`within_10x=true`. No focused optimize pass required.

Gate: `within_10x` ⇔ ratio ≤ 10.0. Correct-but-slow is **not** shippable.

### Notes

- Product regression `reg_romp2-o2-sto3g.cpp` asserts **only** the hard-coded
  pins above — no live PySCF, no reading this file at ctest time.
- Domain path under `regressions/scf/`; slug = queue id `romp2-o2-sto3g`.


## H2O RMP2/STO-3G through the block-assembled dense ERI — e_corr / e_hf pins

Plain (canonical, non-RI) second-order Møller–Plesset on water / STO-3G, driven
through the public `RHF::mp2` path. Canonical RMP2 consumes the full N⁴ AO ERI
tensor materialized by `IntegralWorkspace::eri_dense`; this case is the end-to-end
witness for spec **scf-review-07-posthf-perf item 17** — the dense ERI tensor
is re-assembled from a per-AO scalar `native::eri` loop to a `native::eri_block`
shell-block engine (amortized Boys/R-table + OpenMP, 8-fold-symmetry scatter),
and the correlation energy must reproduce the cited PySCF value unchanged.

### What it gates

This witness uses the PySCF `water` preset geometry and pins the **exact**
PySCF RHF total energy **and** the plain-RMP2 correlation energy, so it gates
the block-assembled dense-ERI numbers rather than merely their sign. It is the
plain-RMP2 pin of the suite.

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py`.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet (\(2S=0\)) |
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) — pin_scf `water` preset |
| Basis | STO-3G (`sto-3g`), 7 AO, Cartesian (no \(d\); `cart=True` is a no-op) |
| Occupied spatial MOs | 5 |
| SCF | RHF, `conv_tol=1e-12` |
| Post-HF | `pyscf.mp.MP2(mf).run()` (plain RMP2, unit scales) |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23 (RHF + RMP2 channels), venv `~/work/.x86_64` |

Geometry, basis, SCF settings and PySCF version are identical to
`regressions/scf/mp2` (same `water` preset); the plain-RMP2
`e_corr` here is that case's `m2.e_corr` (before the Grimme SCS reweighting).

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py scs-mp2 \
    --geom water --basis sto-3g --conv-tol 1e-12
```

Equivalent explicit script:

```python
import pyscf
from pyscf import gto, scf, mp

mol = gto.M(
    atom="""
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""",
    basis="sto-3g",
    cart=True,
    unit="Angstrom",
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
e_hf = mf.kernel()                 # -74.963023138463 Ha
m2 = mp.MP2(mf).run()
## m2.e_corr -> -0.035545651647 Ha  (plain RMP2 = e_corr_os + e_corr_ss)
## m2.e_tot  -> -74.998568790110 Ha
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.963023138463 | 1e-7 Ha |
| \(E_{\mathrm{corr}}\) (plain RMP2) | **−0.035545651647** | **1e-7 Ha** (product gate) |
| \(E_{\mathrm{tot}}\) | −74.998568790110 | 1e-6 Ha |

Cross-check: \(E_{\mathrm{tot}} = E_{\mathrm{RHF}} + E_{\mathrm{corr}}\) recovers
the pin to machine precision.

### Atomiverse reproduction (PASS today, pre-rewrite scalar `eri_dense`)

Captured 2026-07-24 (GCC 14.3, `-DATV_BUILD_HF=ON`, double precision):

| Quantity | Atomiverse (Ha) | \(\Delta\) vs PySCF pin |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.963023138463072 | ~7e-14 |
| \(E_{\mathrm{corr}}\) | −0.035545651648477 | ~1.5e-12 |
| \(E_{\mathrm{tot}}\) | −74.998568790111548 | ~1.5e-12 |

Both the current scalar `eri_dense` and the block-assembled rewrite must land
inside the pins above (the ERI equivalence judge caps block-vs-scalar drift at
≤1e-12 per element — see `tests/cpu/scf/test_two_electron.cpp`).

### Notes

- Product regression `reg_posthf-eri-block-mp2.cpp` asserts the hard-coded RHF /
  RMP2 pins — no live PySCF, no reading this file at ctest time. Public path:
  ```cpp
  cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
  rhf.tol = 1e-12;
  auto m = rhf.mp2(frame);   // m.e_corr plain RMP2 through the dense ERI tensor
  ```
  Members, not a Config bag (iron law).
- Møller, C.; Plesset, M. S. *Phys. Rev.* **46**, 618 (1934). Values match
  PySCF 2.14.0 `pyscf.mp.MP2`.
- Domain path under `regressions/scf/` matches other Gaussian post-HF cases
  (`scs-mp2-h2o-sto3g`, `frozen-core-mp2-h2o`); slug = queue id
  `posthf-eri-block-mp2`.


## H₂ MP3/STO-3G — e_corr pin

Closed-shell third-order Møller–Plesset (RMP3) on H₂ / STO-3G. Product gate
is the total correlation energy \(E_{\mathrm{corr}}=E^{(2)}+E^{(3)}\)
(observable `e_corr`, tolerance **1e-6 Ha**).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py mp3`.

PySCF 2.14 does **not** ship `mp.MP3`. The pin rebuilds the Szabo–Ostlund /
Psi4NumPy closed-shell MP3 diagram sum on **PySCF RHF orbitals + MO ERIs**
(`ao2mo`), which is the same formula Atomiverse implements
(`RHF::mp3` → spin-orbital residual form of the same diagrams). Cross-check:
\(E^{(2)}\) matches `mp.MP2` to machine precision; \(E_{\mathrm{corr}}\) lies
between MP2 and FCI/CISD on this 2-electron system.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet (\(2S=0\)) |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — pin_scf `h2` preset |
| Basis | STO-3G (`sto-3g`) |
| Angular convention | Cartesian (`cart=True`; STO-3G has no \(d\), cart is a no-op) |
| SCF | RHF, `conv_tol=1e-12` |
| Post-HF | Canonical RMP3 (no frozen core) |
| AO / MO count | 2 / 2 |
| Occupied spatial MOs | 1 |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py mp3 \
    --geom h2 --basis sto-3g --conv-tol 1e-12
```

Equivalent explicit script (oracle formula):

```python
import numpy as np
from pyscf import gto, scf, ao2mo, mp

mol = gto.M(
    atom="""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""",
    basis="sto-3g",
    cart=True,
    unit="Angstrom",
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
e_hf = mf.kernel()                 # -1.116759307396 Ha
print("MP2 check", mp.MP2(mf).run().e_corr)

C, eps = mf.mo_coeff, mf.mo_energy
nmo, ndocc = C.shape[1], mol.nelectron // 2
eri_chem = ao2mo.restore(1, ao2mo.full(mol, C), nmo)
## Physicist <pq|rs> = (pr|qs)
MO = np.einsum("prqs->pqrs", eri_chem)
o, v = slice(0, ndocc), slice(ndocc, nmo)
eocc, evirt = eps[:ndocc], eps[ndocc:]
Dinv = 1.0 / (
    eocc.reshape(-1, 1, 1, 1)
    + eocc.reshape(-1, 1, 1)
    - evirt.reshape(-1, 1)
    - evirt
)
## Szabo:1996 / Psi4NumPy MP3.py — 12 spatial diagrams (E3 only) + MP2
## ... (see tools/pyscf_oracle/pin_scf.py method "mp3")
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396 | 1e-7 Ha (reference only) |
| \(E^{(2)}\) (RMP2) | −0.013138073590 | 1e-6 Ha (diagnostic; matches `mp.MP2`) |
| \(E^{(3)}\) | −0.004836072637 | 1e-6 Ha (diagnostic) |
| \(E_{\mathrm{corr}}=E^{(2)}+E^{(3)}\) | **−0.017974146227** | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}^{\mathrm{MP3}}\) | −1.134733453623 | 1e-6 Ha |

Cross-check: FCI/CISD correlation on the same geometry is −0.020524527092 Ha
(PySCF `fci.FCI` / `ci.CISD`); MP3 recovers ~87.6% of the correlation and
sits between MP2 and FCI as expected.

### Performance

Fair wall-time vs the offline oracle (same geom/basis/method class; median of
≥3 runs). Protocol: `tools/pyscf_oracle/fair_bench.py --method mp3`.

```bash
export OMP_NUM_THREADS=1
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method mp3 --geom h2 --basis sto-3g --repeat 5 \
    -- ./build/regressions/reg_mp3-h2-sto3g
```

Recorded 2026-07-23 (login node, `OMP_NUM_THREADS=1`, median of 5):

| Side | Median wall (s) | Notes |
|---|---|---|
| PySCF oracle (RHF + MP3 diagrams) | 0.01602 | `fair_bench.py --method mp3` |
| Atomiverse `reg_mp3-h2-sto3g` | 0.01241 | includes RHF + MP3 + asserts |
| **ratio** \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\) | **0.774** | gate ≤ 10.0 — **within_10x=true** |

### Notes

- Product regression `reg_mp3-h2-sto3g.cpp` asserts the hard-coded
  \(E_{\mathrm{corr}}\) (and \(E_{\mathrm{tot}}\), \(E^{(2)}\), \(E^{(3)}\))
  pins — no live PySCF, no reading this file at ctest time. Public path:
  ```cpp
  cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
  rhf.tol = 1e-12;
  auto r = rhf.mp3(frame);   // r.e_corr = E2+E3; r.e_corr_mp2 / e_corr_mp3
  ```
  Members / ctor args only — no Config bag (iron law).
- Literature: Szabo & Ostlund, *Modern Quantum Chemistry*, Table 6.2 /
  pp. 364–368 (third-order diagrams). Psi4NumPy
  `Moller-Plesset/MP3.py` is the spatial reduction used by the pin.
- Domain path under `regressions/scf/`; slug = queue id `mp3-h2-sto3g`.


## H₂ MP4(SDTQ)/STO-3G — e_corr pin

Closed-shell fourth-order Møller–Plesset MP4(SDTQ) on H₂ / STO-3G. Product gate
is the total correlation energy
\(E_{\mathrm{corr}}=E^{(2)}+E^{(3)}+E^{(4)}\)
(observable `e_corr`, tolerance **1e-6 Ha**).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
Pin helper: `tools/pyscf_oracle/pin_scf.py mp4`.

PySCF 2.14 does **not** ship `mp.MP4`. The pin rebuilds intermediate-normalization
Rayleigh–Schrödinger PT through order 4 on the full spin-orbital determinant
basis from **PySCF RHF orbitals + MO ERIs** (`ao2mo`). Cross-checks:
\(E^{(2)}\) matches `mp.MP2` to machine precision; \(E^{(2)}+E^{(3)}\) matches
the offline MP3 pin; \(E_{\mathrm{corr}}\) lies between MP3 and FCI/CISD on
this 2-electron system. Atomiverse implements the equivalent spin-orbital
SDTQ residual form (`RHF::mp4`).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet (\(2S=0\)) |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — pin_scf `h2` preset |
| Basis | STO-3G (`sto-3g`) |
| Angular convention | Cartesian (`cart=True`; STO-3G has no \(d\), cart is a no-op) |
| SCF | RHF, `conv_tol=1e-12` |
| Post-HF | Canonical RMP4(SDTQ) (no frozen core) |
| AO / MO count | 2 / 2 |
| Occupied spatial MOs | 1 |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py mp4 \
    --geom h2 --basis sto-3g --conv-tol 1e-12
```

### Pinned values

| Quantity | Pin (Ha) | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396 | 1e-7 |
| \(E^{(2)}\) | −0.013138073590 | 1e-6 |
| \(E^{(3)}\) | −0.004836072637 | 1e-6 |
| \(E^{(4)}\) | −0.001711078792 | 1e-6 |
| \(E_{\mathrm{corr}}=E^{(2)}+E^{(3)}+E^{(4)}\) | **−0.019685225019** | **1e-6** (product gate) |
| \(E_{\mathrm{tot}}=E_{\mathrm{RHF}}+E_{\mathrm{corr}}\) | −1.136444532416 | 1e-6 |

Notes for this 2e system: triples and true quadruple excitations vanish
(\(n_{\mathrm{occ}}^{\mathrm{SO}}=2\)); \(E^{(4)}\) is carried by the doubles
residual channel plus renormalization \(E_Q^{(4)}=-E^{(2)}\|\Psi^{(1)}\|^2\).
FCI / CCSD correlation on the same geometry is −0.020524527092 Ha.

### Fair wall twin

```bash
python tools/pyscf_oracle/fair_bench.py --method mp4 --geom h2 --basis sto-3g \
    --repeat 3 ./build/regressions/reg_mp4-h2-sto3g
```

| Field | Value |
|---|---|
| \(T_{\mathrm{pyscf}}\) median (s) | 0.747 (det-space RSPT-4 twin) |
| \(T_{\mathrm{atv}}\) median (s) | 0.023 |
| ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\) | **0.031** |
| within_10x | **true** |
| perf_exempt | false |
| Fair-bench date | 2026-07-23 |

## Public canonical RMP2 energy components

Run `python -m tools.pyscf_oracle.pin_rmp2` with PySCF 2.15.1 and eight
threads. The input is the neutral singlet water and eight-water chain
specified above (use w=0 for water). Both use Cartesian STO-3G. Repeat
water with one frozen occupied orbital in STO-3G and Cartesian 6-31G*.
Use the RHF controls above with `conv_tol_grad=1e-8`, then PySCF
`mp/mp2.py` (`MP2Base.kernel`, `RMP2.ao2mo`, `kernel`) with
`with_t2=False`. Freezing excludes orbitals only from correlation.

Compare each printed energy in Hartree with an absolute tolerance of
1e-6 Ha. For FP64 CUDA against CPU require relative error at most 1e-9
for each component, with exact equality at zero.

| PySCF | System | Basis | Frozen | RHF | Total | Correlation | Opposite spin | Same spin |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.15.1 | water | STO-3G | 0 | -74.96302313846287 | -74.99856879013433 | -0.03554565167145611 | -0.033515820108336945 | -0.0020298315631191656 |
| 2.15.1 | water_chain8 | STO-3G | 0 | -599.6949297548852 | -599.9800849170757 | -0.2851551621905644 | -0.2688466879657287 | -0.016308474224835705 |
| 2.15.1 | water | STO-3G | 1 | -74.96302313846294 | -74.99846907968485 | -0.03544594122190882 | -0.03342671149347248 | -0.0020192297284363364 |
| 2.15.1 | water | 6-31G* | 1 | -76.01050498825711 | -76.19662452851072 | -0.18611954025360813 | -0.1384888817393655 | -0.04763065851424264 |

### CUDA primitive screening for s/p integrals

For each Cartesian Gaussian of exponent \(a\), reserve \(a/16\) to
bound the angular factor. Its absolute value times the reserved Gaussian
is at most \(h=1\) for s or \(h=\sqrt{8/a}\) for p, by maximizing
\(r\exp(-ar^2/16)\). The positive Coulomb kernel then permits an ssss
bound with exponents scaled by \(15/16\). Since \(F_0\le1\), applying
the arithmetic–geometric mean inequality to the two pair sums and their
total bounds the prefactor constant by
\(2\pi^{5/2}(16/15)^{5/2}/8 < 6\).

Write \(u=ab|A-B|^2/(a+b)+cd|C-D|^2/(c+d)\). For a quartet of
contracted shells compute
\(B=6\prod_{S}\sum_{i\in S}|c_i|h_i a_i^{-5/8}\).
Omit primitive terms only when \(B\exp(-15u/16)<10^{-29}\) Ha.
The product of sums already covers all omitted terms together, leaving
a factor of ten margin below \(10^{-28}\) Ha per AO integral.
The kernel computes the bound in linear time in the contraction length,
then visits at most the original fourth power of that length. Lanes share
a ket pair and traverse bra diagonals to group similar distances. Extreme
inputs retain the unscreened recurrence. No UHF cache or channel error
check changes.

## Cartesian RHF-MP2 Hessian

Reproduce [the four input decks and signed gradients](mp2-hessian.jsonl)
from the repository root with PySCF 2.15.1.

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  python -B -m tools.pyscf_oracle.pin_mp2_hessian > mp2-hessian.jsonl
```

Each line contains the species and positions (Å), Cartesian basis,
SCF controls, convergence and cycles, and gradients in Ha/Bohr indexed
by displaced coordinate, sign (+ then −), atom and axis. Water and
distorted water use STO-3G and 6-31G. Use MINAO, a 200-cycle cap,
energy tolerance 1e-12 Ha and residual tolerance 1e-10. Atomiverse uses
the DIIS error Frobenius norm and PySCF the orbital gradient norm.
Neither imposes a separate density stopping test.

PySCF `mp/mp2.py::kernel` and `grad/mp2.py::Gradients.kernel` give the
total gradient at each fresh geometry. Central differences give
\(H_{ij}=[g_i(R+h e_j)-g_i(R-h e_j)]/(2h)\) with \(h=10^{-4}\) Bohr.
The record keeps this raw matrix, max absolute antisymmetry and the
symmetric average. PySCF reported Krylov residual warnings during
response solves. These affect the raw symmetry residual, so retain both
matrices. Compare every element of the symmetric average, including zeros,
to `scf.MP2Hessian(mp2).run(frame)` times
`(1/1.8897261245650618)**2 / 27.211386245988`. The absolute bound is
1e-5 Ha/Bohr². Require finite symmetric output and unchanged coordinates.
Negating the public matrix must fail the comparison.

The live rows in `benchmarks/scf/bench_mp2_hessian.py` also cover the
eight-water chain with six DIIS vectors in both programs. The public
method differences forces with the opposite sign. In each restricted
gradient the nonseparable pair density starts with
\(P_{ij}=C_v T_{ij} C_v^T\). Transform \(4P_{ij}-2P_{ij}^T\) over
the first occupied index, add the first AO-pair exchange, transform the
second occupied index and average over the last AO pair. The half factor
accounts for dense summation over both orders. Each transform costs at
most O(N⁵) for N basis functions with O(N⁴) storage. Contracting the
last pair in contiguous panels gives the orbital Lagrangian. The
first-centre ERI derivative preserves ket exchange symmetry, so one
screened ket block supplies both orders. Each atom owns its derivative
slice. The Z-vector solve and the nuclear term use the analytic gradient
conventions above.
