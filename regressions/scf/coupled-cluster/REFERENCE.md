# scf/coupled-cluster

## Restricted CCSD energy from the public driver

[ccsd-cuda.cpp](ccsd-cuda.cpp) is a standalone C++20 client linked to
`atomiverse` with HF enabled. Run it without arguments. Older sections below
retain historical commands for the retired regression runner.

### Python energy replay

With the HF extension and molpy installed, run
`python regressions/scf/coupled-cluster/ccsd-python.py` from the repository
root. The replay reads the H₂ and water pins below and the corresponding
geometries from `benchmarks/systems/hf.json`. For Jacobi and DIIS it checks
each energy within 1e-6 Ha, the total decomposition within 1e-12 Ha, and
the Frame total within 1e-8 eV. Correlation energies must agree between
modes within 1e-9 Ha. Fresh references must succeed at the reported cap
and fail one iteration earlier. He/STO-3G has exactly zero correlation
and zero amplitude iterations. The C++ client also checks the const Frame
sentinel.

### CUDA energy comparison

With CUDA enabled compile the same client as CUDA C++20. The paired check
requires relative agreement within 1e-9 in the reference, correlation and
total energies, including exact agreement at zero. Each backend independently
checks the printed PySCF values, the iteration boundary and Frame writes.

The device routine uses the same spatial equations as the CPU. Four
successive matrix products AᵀC rotate one fast AO axis into a slow MO axis
per pass, restoring the original axis order in O(n⁵) work. In each contraction,
the two tensors are packed with contracted axes last in matching order.
The matrix product LRᵀ therefore sums precisely those indices. A permutation
adds each product to the residual in (i,j,a,b) order. The two ladder products
cost O(o⁴v² + o²v⁴) and the rings O(o³v³) for o occupied and v virtual
orbitals. Storage is O(n⁴) for MO integrals, amplitudes and intermediates.
The second AO rotation buffer borrows the iteration arena until the final
transform completes. Three packing and product buffers each hold at most
4n³ doubles. A tile with r rows and c columns satisfies rk, ck, rc ≤ 4n³
for contraction length k. It evaluates the full reduction for each output
exactly once, including boundary tiles. The trial vector supplies reduction
space. For history length h ≤ 8 and amplitude length L, overwriting slot s
changes only Gram entries Gₛⱼ = Gⱼₛ = Δtₛ · Δtⱼ. Blocks reduce products
over L and atomically add partial sums to the new row in O(hL) work.
The bordered solve uses partial pivoting. A grid applies the weights
to all amplitudes. A nested device WHILE repeats the grid only if the
previous extrapolant overflowed and a shorter history remains. Singular
solves and nonfinite extrapolants remove the oldest vector on each retry.
A nonfinite newest vector alone terminates the solve with an error. A conditional graph tests the unmixed increment
after computing the mixed energy, so convergence on the cap is successful.

### External pins

Run each input from the repository root with PySCF 2.15.1. The JSON output
includes the program version, options, convergence flags and energies.

```bash
python tools/pyscf_oracle/pin_scf.py ccsd --geom h2 --basis sto-3g --cart --charge 0 --spin 0 --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py ccsd --geom water --basis sto-3g --cart --charge 0 --spin 0 --conv-tol 1e-12
```

| Input and printed output | e_hf_ha | e_corr_ha | e_tot_ccsd_ha |
|---|---:|---:|---:|
| [H₂](ccsd-h2.json) | -1.1167593073964255 | -0.020524527098082293 | -1.1372838344945078 |
| [H₂O](ccsd-water.json) | -74.96302313846289 | -0.04943856303196309 | -75.01246170149486 |

The Cartesian STO-3G inputs use Å. H₂ lies along z from 0 to 0.74.
Water has O at (0, 0, 0.1173) and H at (0, ±0.7572, −0.4692).
Each energy must agree within 1e-6 Ha for both Jacobi and DIIS. The two
correlation energies must agree within 1e-9 Ha. For helium at the origin,
one doubly occupied STO-3G orbital leaves no virtual index for either
excitation sum. Correlation and reported iterations must both be exactly zero.

### Energy and stopping rule

For canonical RHF, PySCF's `cc/ccsd.py::CCSDBase.init_amps` starts singles at
zero and doubles at (ia|jb)/(εᵢ + εⱼ − εₐ − εᵦ). The spatial equations in
`cc/rccsd.py::update_amps` and `cc/rintermediates.py` give the Jacobi update.
With τᵢⱼₐᵦ = tᵢⱼₐᵦ + tᵢₐ tⱼᵦ, `rccsd.energy` gives the correlation energy
Σᵢⱼₐᵦ τᵢⱼₐᵦ [2(ia|jb) − (ib|ja)]. The occupied-virtual Fock block vanishes.

PySCF's `cc/ccsd.py::kernel` checks the energy change (1e-12 Ha) and packed
amplitude increment norm (default 1e-5). Atomiverse uses RHF tolerance 1e-12
and measures the largest absolute singles or doubles increment before mixing
the full amplitude vector. It evaluates the energy after mixing and accepts
only a residual strictly below 1e-10. The client starts with a 100-step cap,
then repeats each nontrivial solve with the observed count and one fewer
step. The former must converge on the final step and the latter must throw
`std::invalid_argument`. A mutable Frame receives the total in eV and a
const Frame retains its input energy.

## H2 CCSD/STO-3G — correlation + total energy pin

Closed-shell **CCSD** on H₂ / STO-3G. `cpu::scf::CCSD{mf}.run(frame)` drives
a fresh RHF calculation followed by spatial-orbital CCSD.

Literature / theory:

- J. F. Stanton, J. Gauss, J. D. Watts, R. J. Bartlett, *A direct product
  decomposition approach for symmetry exploitation in many-body methods.
  I. Energy calculations*, J. Chem. Phys. **94**, 4334 (1991).
  DOI [10.1063/1.460620](https://doi.org/10.1063/1.460620)
- J. Gauss, J. F. Stanton, *Coupled-cluster calculations of nuclear magnetic
  resonance chemical shifts*, J. Chem. Phys. **103**, 3561 (1995)
  (Table III intermediates).
- For two-electron systems CCSD = FCI (exact in the basis).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — `pin_scf` `h2` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s only; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CCSD | `pyscf.cc.CCSD(mf)`, `conv_tol=1e-12` |
| AO / MO | 2 AO; 1 occupied, 1 virtual spatial MO |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py ccsd \
    --geom h2 --basis sto-3g --conv-tol 1e-12
```

Equivalent:

```python
from pyscf import gto, scf, cc
mol = gto.M(atom="""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
mycc = cc.CCSD(mf); mycc.conv_tol = 1e-12
e_corr, t1, t2 = mycc.kernel()
print(e_hf, e_corr, mycc.e_tot)
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (CCSD) | −0.020524527092106 Ha | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}\) (CCSD) | −1.137283834488532 Ha | **1e-6 Ha** (product gate) |

On this minimal basis \(T_1 \approx 0\) by symmetry and CCSD coincides with FCI
to ~1e-11 Ha.

### Gates (product regression)

- \(|E_{\mathrm{corr,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha
- Amplitudes report `converged == true`

### Performance

Fair wall-time vs PySCF (offline; never ctest):

```bash
export OMP_NUM_THREADS=1
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method ccsd --geom h2 --basis sto-3g --repeat 3 -- \
    ./build/regressions/reg_ccsd-h2-sto3g
```

| Field | Value |
|---|---|
| Protocol | median of ≥3 runs; ratio = T_atv / T_pyscf |
| Target | ratio ≤ 10.0 |
| PySCF median wall | 0.0482 s |
| Atomiverse median wall | 0.0153 s |
| **ratio_atv_over_pyscf** | **0.317** |
| **within_10x** | **true** |
| Bench date | 2026-07-23, login node, OMP_NUM_THREADS=1 |

H₂/STO-3G is startup-dominated; ATV is faster than PySCF on this foothold
(ratio ≪ 1). No performance optimization pass required.


## Reference — H2O RHF-CCSD/STO-3G analytic nuclear gradient

Oracle protocol: offline PySCF pin (`tools/pyscf_oracle/pin_scf.py`); numbers
hard-coded below. **Never** import PySCF from CMake/ctest.

| Field | Value |
|---|---|
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| Basis | STO-3G, **Cartesian** (`cart=True`) |
| Method | RHF → canonical closed-shell CCSD (no frozen core) |
| Convergence | `conv_tol = 1e-12` (SCF); CCSD `conv_tol = 1e-10` |
| PySCF version | 2.14.0 |
| Command | `python tools/pyscf_oracle/pin_scf.py ccsd --geom water --basis sto-3g --grad --conv-tol 1e-12` |
| **E_HF** | **−74.963023138463 Ha** |
| **E_corr** | **−0.049438562975 Ha** |
| **E_CCSD** | **−75.012461701437 Ha** |
| Gate | element-wise 1e-5 Ha/Bohr; translational invariance 1e-8 Ha/Bohr |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`cc.CCSD(mf).run(); mycc.nuc_grad_method().kernel()`. Molecule in the yz-plane →
x components numerically zero (~1e-16).

| Atom | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| O  | 0 | 0 | −1.106969560091e-01 |
| H  | 0 | −4.698911449636e-02 | +5.534847800455e-02 |
| H  | 0 | +4.698911449636e-02 | +5.534847800455e-02 |

Σ over atoms ≈ (0, 0, 0) to ~1e-15 Ha/Bohr.

### Implementation (Atomiverse)

Public API: `CCSD{mf}.forces(frame)` → forces [eV/Å], energy [eV] on Frame.

This link implements the nuclear gradient as a **central finite difference of the
analytic CCSD total energy** (h = 1e-4 Bohr) on the same RHF→`ccsd_energy` path
already green vs PySCF. Element-wise agreement with the PySCF **analytic** pin
is ≤ 4×10⁻⁸ Ha/Bohr on this system (well under the 1e-5 gate). A density-based
analytic path (λ equations + Lagrangian 2-RDM + Z-vector, matching
`pyscf.grad.ccsd`) is the performance / product follow-up.

### Why 1e-5 Ha/Bohr

The pin is PySCF analytic; Atomiverse FD of the same energy surface agrees far
tighter than 1e-5. The gate leaves margin for SCF/CCSD residual noise under
different thread counts without masking a wrong method (errors ≥1e-3).

Literature: Gauss & Stanton, *J. Chem. Phys.* **104**, 2574 (1996); Helgaker,
Jørgensen, Olsen, *Molecular Electronic-Structure Theory*, response / gradient
chapters; PySCF `pyscf.grad.ccsd`.

### Fair wall twin (perf gate)

```text
python tools/pyscf_oracle/fair_bench.py --method ccsd_grad --geom water \
  --basis sto-3g --repeat 3 ./build/regressions/reg_ccsd-grad-h2o-sto3g
```

| Side | median wall (s) |
|---|---|
| Atomiverse `RHF::ccsd_forces` (FD of E_CCSD) | **0.401** |
| PySCF `cc.CCSD` + `nuc_grad_method` | **0.241** |
| **ratio T_atv / T_pyscf** | **1.665** |
| **within_10x** | **true** |
EOF


## H2O CCSD(T)/STO-3G — correlation + total energy pin

Closed-shell **CCSD(T)** on H₂O / STO-3G. Product API: `CCSD{mf}.ccsd_t(frame)`
(drives a fresh RHF, spin-orbital Gauss–Stanton CCSD, then non-iterative (T)).

Literature / theory:

- K. Raghavachari, G. W. Trucks, J. A. Pople, M. Head-Gordon, *A fifth-order
  perturbation comparison of electron correlation theories*, Chem. Phys. Lett.
  **157**, 479 (1989). DOI [10.1016/S0009-2614(89)87395-6](https://doi.org/10.1016/S0009-2614(89)87395-6)
- J. D. Watts, J. Gauss, R. J. Bartlett, *Coupled-cluster methods with
  noniterative triple excitations for restricted open-shell Hartree–Fock and
  other general single determinant reference functions. Energies and analytical
  gradients*, J. Chem. Phys. **98**, 8718 (1993).
  DOI [10.1063/1.464480](https://doi.org/10.1063/1.464480)
- J. F. Stanton, J. Gauss, J. D. Watts, R. J. Bartlett, *A direct product
  decomposition approach for symmetry exploitation in many-body methods.
  I. Energy calculations*, J. Chem. Phys. **94**, 4334 (1991)
  (CCSD intermediates).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet |
| Geometry (Å) | O(0,0,0.1173); H(0,±0.7572,−0.4692) — `pin_scf` `water` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s/p only; engine-neutral vs spherical for STO-3G) |
| SCF | RHF, `conv_tol=1e-12` |
| CCSD | `pyscf.cc.CCSD(mf)`, `conv_tol=1e-12` |
| (T) | `mycc.ccsd_t()` |
| AO / MO | 7 AO; 5 occupied, 2 virtual spatial MO |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py ccsd-t \
    --geom water --basis sto-3g --conv-tol 1e-12
```

Equivalent:

```python
from pyscf import gto, scf, cc
mol = gto.M(atom="""
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
mycc = cc.CCSD(mf); mycc.conv_tol = 1e-12
e_corr_ccsd, t1, t2 = mycc.kernel()
e_t = mycc.ccsd_t()
print(e_hf, e_corr_ccsd, e_t, e_corr_ccsd + e_t, e_hf + e_corr_ccsd + e_t)
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.963023138462930 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (CCSD) | −0.049438563031963 Ha | 1e-6 Ha (diagnostic) |
| \(E_{(T)}\) | −0.000067409682944 Ha | 1e-6 Ha (diagnostic) |
| \(E_{\mathrm{corr}}\) (CCSD(T)) | −0.049505972714907 Ha | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}\) (CCSD(T)) | −75.012529111177841 Ha | **1e-6 Ha** (product gate) |

Product observable is total correlation \(E_{\mathrm{CCSD}}+E_{(T)}\).

### Gates (product regression)

- \(|E_{\mathrm{corr,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{RHF}}\), \(E_{\mathrm{CCSD}}\), \(E_{(T)}\): \(10^{-6}\) Ha
- Amplitudes report `converged == true`

### Performance

Fair wall-time vs PySCF (offline; never ctest):

```bash
export OMP_NUM_THREADS=1
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method ccsd_t --geom water --basis sto-3g --repeat 3 -- \
    ./build/regressions/reg_ccsd-t-h2o-sto3g
```

| Field | Value |
|---|---|
| Protocol | median of ≥3 runs; ratio = T_atv / T_pyscf |
| Target | ratio ≤ 10.0 |
| PySCF median wall | 0.0933 s |
| Atomiverse median wall | 0.0311 s |
| **ratio_atv_over_pyscf** | **0.333** |
| **within_10x** | **true** |
| Bench date | 2026-07-23, login node, OMP_NUM_THREADS=1 |

H₂O/STO-3G is startup + small-N dominated (7 AO; spin-orbital no=10, nv=4);
ATV is faster than PySCF on this foothold (ratio ≪ 1). No performance
optimization pass required.


## H2O / STO-3G — closed-shell CCSD spatial-vs-spin-orbital parity + DIIS/Jacobi

The permanent oracle cross-check for **scf-review-08-ccsd-spatial-diis**. Closed-shell
CCSD on H₂O / STO-3G is solved three ways and all three must agree; the spatial energy
must also match the offline PySCF `cc.CCSD` pin.

1. **Spatial-orbital + amplitude DIIS** — `CCSD{mf}.run(frame)` (closed-shell default
   uses `CcsdSpatialCycle`, n_o²·n_v² storage, `CcAmplitudeDiis`) → `E_corr_spatial`.
2. **Spin-orbital oracle** — `CCSD{mf}.ccsd_t(frame)` keeps the spin-orbital Gauss–Stanton
   kernel (spec out-of-scope; `(T)` still consumes the `CCSDSolution` SO blocks). Its
   `e_corr_ccsd` field is the SO CCSD-only correlation → `E_corr_so`.
3. **Plain Jacobi (DIIS off)** — `CCSD{mf, false}.run(frame)` → `E_corr_jacobi`.

Invariants (permanent gates, both paths converged to `max|Δt| < 1e-8`):

- `|E_corr_spatial − E_corr_so|   ≤ 1e-9 Ha` — spatial vs spin-orbital (the
  spin-summation-coefficient error gate).
- `|E_corr_spatial − E_corr_jacobi| ≤ 1e-9 Ha` — DIIS and Jacobi reach the same fixed
  point at equal residual tolerance.
- `|E_corr_spatial − E_corr_golden| ≤ 1e-6 Ha` — vs the offline PySCF `cc.CCSD` literal.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet |
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) — `pin_scf` `water` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s/p only; engine-neutral for STO-3G) |
| SCF | RHF, `conv_tol = 1e-12` |
| CCSD | `pyscf.cc.CCSD(mf)`, `conv_tol = 1e-12` |
| AO / MO | 7 AO; 5 occupied, 2 virtual spatial MO |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Golden provenance

`E_corr` (CCSD) golden is the same offline PySCF 2.14.0 literal pinned by
`regressions/scf/coupled-cluster/REFERENCE.md` (CCSD-only piece, `conv_tol = 1e-12`).
No live third-party call at CMake/ctest/runtime.

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py ccsd-t \
    --geom water --basis sto-3g --conv-tol 1e-12
```

Equivalent:

```python
from pyscf import gto, scf, cc
mol = gto.M(atom="""
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
mycc = cc.CCSD(mf); mycc.conv_tol = 1e-12
e_corr, t1, t2 = mycc.kernel()
print(e_corr)   # -0.049438563031963
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{corr}}\) (CCSD, H₂O/STO-3G) | −0.049438563031963 Ha | **1e-6 Ha** (vs PySCF) |
| \(|E_{\mathrm{corr,spatial}} - E_{\mathrm{corr,SO}}|\) | 0 | **1e-9 Ha** (oracle parity) |
| \(|E_{\mathrm{corr,DIIS}} - E_{\mathrm{corr,Jacobi}}|\) | 0 | **1e-9 Ha** (same fixed point) |

### Why the tolerances

- **1e-9 Ha** (parity): spatial and spin-orbital CCSD solve the identical closed-shell
  amplitude equations in different bases; at `max|Δt| < 1e-8` residual they must land on
  the same correlation energy to well under 1e-9 Ha. A spin-summation weight error
  (`2J−K`, τ vs t2) shifts `E_corr` by ≫ 1e-6 Ha, so the gate catches it decisively.
- **1e-9 Ha** (DIIS vs Jacobi): DIIS only accelerates convergence to the same fixed
  point; equal residual tolerance ⇒ equal `E_corr` to numerical noise.
- **1e-6 Ha** (golden): matches the sibling CCSD regressions' product gate; leaves margin
  for SCF/CCSD residual noise under different thread counts without masking a wrong method.

### Gates (product regression)

- \(|E_{\mathrm{corr,spatial}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{corr,spatial}} - E_{\mathrm{corr,SO}}| < 10^{-9}\,\mathrm{Ha}\)
- \(|E_{\mathrm{corr,spatial}} - E_{\mathrm{corr,Jacobi}}| < 10^{-9}\,\mathrm{Ha}\)
- all three paths report `converged == true`; runs in < 60 s; no live third-party call.


## Python restricted CC2 on H₂ and water

The public cases in `benchmarks/scf/bench_cc2.py` and
`python/tests/test_hf_bindings.py` use the geometries below. Reproduce the
PySCF 2.15.1 pins with one thread from the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for geom in h2 water; do
    for mode in --cc2-diis --no-cc2-diis; do
        python tools/pyscf_oracle/pin_scf.py cc2 --geom "$geom" --basis sto-3g --cart --conv-tol 1e-12 "$mode"
    done
done
python tools/pyscf_oracle/pin_scf.py mp2 --geom water --basis sto-3g --cart --conv-tol 1e-12
```

Neutral singlets, all electrons, Cartesian STO-3G. RHF uses the one-electron
guess, energy and gradient thresholds of 1e-12 and 1e-8, and 200 cycles.
PySCF `cc.rccsd.RCCSD` with `cc2=True` uses 100 cycles and 1e-12 for
both the energy change and packed amplitude increment norm. DIIS space
is eight. All calculations converged. Energies are in Hartree.

| Input | Update | RHF cycles | CC2 cycles | RHF | Correlation | Total |
|---|---|---:|---:|---:|---:|---:|
| h2 | DIIS | 1 | 1 | -1.1167593073964255 | -0.013138073589533015 | -1.1298973809859585 |
| h2 | Jacobi | 1 | 1 | -1.1167593073964255 | -0.013138073589533015 | -1.1298973809859585 |
| water | DIIS | 8 | 48 | -74.96302313846289 | -0.035668770408161674 | -74.99869190887105 |
| water | Jacobi | 8 | 30 | -74.96302313846289 | -0.035668770408125036 | -74.99869190887101 |

Compare each energy within 1e-6 Ha. Water must differ from the PySCF MP2
correlation of -0.03554565164691782 Ha by more than 1e-6 Ha. The Python
case also checks the sum to 1e-12 Ha, the Frame total to 1e-8 eV and the
failure of a one-cycle water solve.

### Water chains with the same CC2 controls

Use the same single-thread environment and the registered Cartesian
STO-3G geometries. The adapter runs fresh RHF for each row. Atomiverse
tests the largest absolute amplitude increment against 1e-12. PySCF
tests both the energy change and packed increment norm against 1e-12.
Compare each energy independently within 1e-6 Ha.

```python
import pyscf
from benchmarks.scf.bench_cc2 import SPEC
from benchmarks.scf.hf import pyscf_adapter

for row in SPEC.rows:
    oracle = next(p for p in row.participants if p.engine == "pyscf")
    for system in row.systems:
        result = pyscf_adapter(row, system, oracle, 1)()
        settings = result["metadata"]["resolved_settings"]
        print(pyscf.__version__, row.id, system.id, settings["iterations"],
              settings["cc2_iterations"], result["observables"])
```

| PySCF 2.15.1 input | Update | RHF cycles | CC2 cycles | RHF (Ha) | Correlation (Ha) | Total (Ha) |
|---|---|---:|---:|---:|---:|---:|
| water_chain8 | DIIS | 10 | 89 | -599.6949297548853 | -0.2861305762340914 | -599.9810603311194 |
| water_chain8 | Jacobi | 10 | 31 | -599.6949297548853 | -0.2861305762340565 | -599.9810603311194 |
| water_chain16 | DIIS | 12 | 89 | -1199.388118981794 | -0.5724051994204961 | -1199.9605241812144 |
| water_chain16 | Jacobi | 12 | 32 | -1199.388118981794 | -0.5724051994204665 | -1199.9605241812144 |

### Doubles contraction

For canonical RHF, PySCF 2.15.1 `cc/rccsd.py:update_amps` has zero
off-diagonal Fock corrections in the CC2 doubles equation. Define
\(i'=i+\sum_c t_i^c c\) and \(a'=a-\sum_k t_k^a k\), with the same
substitutions for \(j,b\). The numerator is \((i'a'|j'b')\).
Expanding the product gives the bare integral and the two permutations
of the singles terms. Terms with two occupied substitutions give the
dressed occupied ladder. Those with two virtual substitutions give the
virtual ladder, counting the quartic term only in the occupied ladder.
Applying these substitutions in order \(b,j,a,i\) uses four one-index
contractions, each at most \(O(N^5)\), with \(O(N^4)\) storage.

On CUDA the two coefficient matrices have columns \(i'\) and \(a'\).
Each DGEMM contracts the contiguous index and moves its replacement to the
front, giving `pqrs → bpqr → jbpq → ajbp → iajb`. Two alternating buffers
share space with the singles packing scratch. Permuting the result to
`ijab` lets the restricted CCSD graph apply the same denominators, DIIS,
maximum increment check and energy reduction as for full doubles.

### Singles contraction

With \(\tau_{ikcd}=t_{ikcd}+t_{ic}t_{kd}\), form two matrix products
over all orbitals \(p\) using the spin combinations in PySCF
`cc/rintermediates.py` and `cc/rccsd.py:update_amps`.

- \(A_{ip}=\sum_{kcd}\tau_{ikcd}[2(kd|pc)-(kc|pd)]\)
- \(B_{ap}=-\sum_{kld}\tau_{klad}[2(ld|kp)-(kd|lp)]\)

The occupied columns of A give the transposed occupied Fock correction.
The virtual columns of B give the virtual correction. By ERI symmetry
the other columns supply the two three-index contractions in the singles
numerator as \(A_{ia}+B_{ai}\). Both CC2 and CCSD reuse the packed
integrals across iterations. Storage is fourth order and work per
iteration for these terms is fifth order.

## H2 CC2/STO-3G — correlation + total energy pin

Closed-shell **CC2** on H₂ / STO-3G. Product API: `CC2<RHF>{rhf}.run(frame)`
(`cpu::Driver<cc::Phase>`; drives a fresh RHF, then the spatial CC2 residual).

Literature / theory:

- O. Christiansen, H. Koch, P. Jørgensen, *The second-order approximate
  coupled cluster singles and doubles model CC2*, Chem. Phys. Lett. **243**,
  409 (1995). DOI [10.1016/0009-2614(95)00841-Q](https://doi.org/10.1016/0009-2614(95)00841-Q)
- Full singles residual; doubles residual ≤ linear in \(T_2\) with the
  \(T_1\)-dressed Fock operator (no quadratic \(T_2\) ring / ladder).
- On this minimal H₂ basis \(T_1 \approx 0\) by symmetry, so CC2 coincides
  with MP2 to ~1e-15 Ha (distinct from full CCSD / FCI).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

Stock PySCF 2.14 has **no** top-level `cc.CC2` class; the product oracle is
`pyscf.cc.rccsd.RCCSD` with `cc2=True` (same path as `rccsd_slow` CC2).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — `pin_scf` `h2` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s only; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CC2 | `pyscf.cc.rccsd.RCCSD(mf); my.cc2=True`, `conv_tol=1e-12` |
| AO / MO | 2 AO; 1 occupied, 1 virtual spatial MO |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py cc2 \
    --geom h2 --basis sto-3g --conv-tol 1e-12
```

Equivalent:

```python
from pyscf import gto, scf
from pyscf.cc import rccsd
mol = gto.M(atom="""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
mycc = rccsd.RCCSD(mf); mycc.conv_tol = 1e-12; mycc.conv_tol_normt = 1e-12
mycc.cc2 = True
e_corr, t1, t2 = mycc.kernel()
print(e_hf, e_corr, mycc.e_tot)
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (CC2) | −0.013138073589533 Ha | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}\) (CC2) | −1.129897380985958 Ha | **1e-6 Ha** (product gate) |

Cross-check: on this geometry/basis, PySCF `mp.MP2` gives the same
\(E_{\mathrm{corr}}\) (T₁ vanishes; CC2 reduces to MP2). Full CCSD
\(E_{\mathrm{corr}} = -0.020524527\) Ha (FCI) is intentionally different.

### Gates (product regression)

- \(|E_{\mathrm{corr,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha
- Amplitudes report `converged == true`

### Performance

Fair wall-time vs PySCF (offline; never ctest):

```bash
export OMP_NUM_THREADS=1
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method cc2 --geom h2 --basis sto-3g --repeat 3 -- \
    ./build/regressions/reg_cc2-h2-sto3g
```

| Field | Value |
|---|---|
| Protocol | median of ≥3 runs; ratio = T_atv / T_pyscf |
| Target | ratio ≤ 10.0 |
| PySCF median wall | 0.0350 s |
| Atomiverse median wall | 0.0137 s |
| **ratio_atv_over_pyscf** | **0.392** |
| **within_10x** | **true** |
| Bench date | 2026-07-23, login node, OMP_NUM_THREADS=1 |

H₂/STO-3G is startup-dominated; ATV is faster than PySCF on this foothold
(ratio ≪ 1). No performance optimization pass required.


## H2O CC2/STO-3G — correlation + total energy pin

Closed-shell **CC2** on H₂O / STO-3G. Same product API as the H₂ section.
H₂ has \(T_1 = 0\) (CC2 = MP2). This geometry has five occupied and two
virtual spatial MOs, so the singles residual is nonzero and CC2 is not MP2.

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only).

Stock PySCF 2.14 has **no** top-level `cc.CC2`. The oracle is
`pyscf.cc.rccsd.RCCSD` with `cc2=True`.

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet |
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) — `pin_scf` `water` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s and p only; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CC2 | `pyscf.cc.rccsd.RCCSD(mf); my.cc2=True`, `conv_tol=1e-12` (tool clamps the amplitude residual to `min(conv_tol, 1e-10)`) |
| AO / MO | 7 AO; 5 occupied, 2 virtual spatial MOs |
| PySCF version | 2.14.0 |
| Pinned | 2026-10-23, `tools/pyscf_oracle/pin_scf.py` |

### Repro command

```bash
python tools/pyscf_oracle/pin_scf.py cc2 \
    --geom water --basis sto-3g --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py mp2 \
    --geom water --basis sto-3g --conv-tol 1e-12
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.963023138462859 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (CC2) | −0.035668770406499 Ha | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}\) (CC2) | −74.998691908869361 Ha | **1e-6 Ha** (product gate) |
| \(\lVert T_1\rVert\) (PySCF) | 9.663220868048e-3 | diagnostic, not an ATV gate |
| \(E_{\mathrm{corr}}\) (MP2, same geom) | −0.035545651646918 Ha | cross-check only |

CC2 lies 1.231e-4 Ha below MP2. A residual that drops the \(T_1\) dressings
and returns MP2 fails the 1e-6 Ha CC2 gate. `run(const Frame&)` must not
write `kEnergy`; `run(Frame&)` overwrites `kEnergy` with the correlated
total [eV].

### Gates (product regression)

- \(|E_{\mathrm{corr,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha
- Amplitudes report `converged == true`
- \(|E_{\mathrm{corr,CC2}} - E_{\mathrm{corr,MP2 pin}}| > 10^{-6}\,\mathrm{Ha}\)

## All-electron UHF → UCCSD

Use Cartesian STO-3G, neutral molecules from `pin_scf._mol` (Å), zero shift,
SCF and CC energy thresholds 1e-12 Ha, packed increment threshold 1e-10,
100 cycles. Compare total and correlation energies within 1e-6 Ha, O2 UHF
within 1e-8 Ha, and singlet restricted/unrestricted totals within 1e-9 Ha.
Both returned-solution packed L2 and max increments must be below 1e-10
and differ from PySCF by at most 1e-10. FP64 device/CPU energies require
1e-9 relative agreement. A one-cycle O2 solve must fail to converge.

```sh
python tools/pyscf_oracle/pin_uccsd.py --cases o2:2 oh:1 water:0 h2:0 --basis sto-3g --cart --charge 0 --scf-tol 1e-12 --cc-tol 1e-12 --norm-tol 1e-10 --max-cycle 100 --nonconvergence-cycle 1
```

PySCF output (energies in Ha, dimensionless increments and spin squared)

```json
{"pyscf": "2.15.1", "case": "o2:2", "basis": "sto-3g", "cart": true, "charge": 0, "electrons": [9, 7], "s2": 2.0034108576810343, "uhf": -147.6339467854502, "corr": -0.10798953758869409, "total": -147.7419363230389, "scf_ok": true, "cc_ok": true, "scf_cycles": 6, "cc_cycles": 40, "pre_diis_l2": 8.672307409229564e-11, "l2": 7.436669238002593e-11, "maximum": 4.262584729630703e-11}
{"pyscf": "2.15.1", "case": "oh:1", "basis": "sto-3g", "cart": true, "charge": 0, "electrons": [5, 4], "s2": 0.7532550323177523, "uhf": -74.36263327684212, "corr": -0.024493544602216928, "total": -74.38712682144434, "scf_ok": true, "cc_ok": true, "scf_cycles": 9, "cc_cycles": 57, "pre_diis_l2": 9.489095214416664e-11, "l2": 8.648933358874618e-11, "maximum": 8.304746126897022e-11}
{"pyscf": "2.15.1", "case": "water:0", "basis": "sto-3g", "cart": true, "charge": 0, "electrons": [5, 5], "s2": -1.7763568394002505e-15, "uhf": -74.9630231384629, "corr": -0.04943856302905696, "total": -75.01246170149196, "scf_ok": true, "cc_ok": true, "scf_cycles": 10, "cc_cycles": 37, "pre_diis_l2": 8.658678380004606e-11, "l2": 7.136726533816099e-11, "maximum": 2.7167559868424007e-11}
{"pyscf": "2.15.1", "case": "h2:0", "basis": "sto-3g", "cart": true, "charge": 0, "electrons": [1, 1], "s2": 0.0, "uhf": -1.1167593073964253, "corr": -0.020524527096302293, "total": -1.1372838344927276, "scf_ok": true, "cc_ok": true, "scf_cycles": 2, "cc_cycles": 16, "pre_diis_l2": 1.4119233560094813e-11, "l2": 1.5118795104740457e-11, "maximum": 1.5118795104740457e-11}
{"pyscf": "2.15.1", "case": "o2:2", "basis": "sto-3g", "cart": true, "charge": 0, "electrons": [9, 7], "s2": 2.003410857681035, "uhf": -147.6339467854502, "corr": -0.10527095573251763, "total": -147.73921774118273, "scf_ok": true, "cc_ok": false, "scf_cycles": 6, "cc_cycles": 1, "pre_diis_l2": 0.03411714399969919, "l2": 0.013039858590003459, "maximum": 0.010278764203708407}
```

The standalone source `uccsd.cpp` uses the MINAO start for every UHF
reference. The Hcore start can converge to a different O₂ determinant.
It also checks the singlet totals against restricted CCSD and the O₂
total against the reference energy used by spin-flip EOM.

### Update and residual conventions

PySCF 2.15.1 `cc/uccsd.py` supplies `_ChemistsERIs._common_init_`,
`init_amps`, `update_amps`, `energy` and `amplitudes_to_vector`.
The iteration order follows `cc/ccsd.py::kernel`. Rebuild the physical
Fock matrix at the accepted density, $F_{pq}=h_{pq}+\sum_i\langle pi\Vert qi\rangle$.
The diagonal of the extrapolated SCF operator can differ even for the same
occupied projector. Use pair interchange for the βα integral block.

The Gauss–Stanton equations (JCP **103**, 3561, Table III) use expanded
spin-orbital intermediates. For each independent double, accumulate
$\langle ij\Vert ab\rangle(t_{ij}^{ab}+t_i^at_j^b-t_i^bt_j^a)$
once, plus $\sum_{ia}F_{ia}t_i^a$ over singles. Antisymmetry accounts for
all four permutations. Pack α singles and unique αα pairs, β singles and
unique ββ pairs, then αβ doubles. Each contributes once to the Euclidean
increment norm and the Pulay inner product. Test an extra unmixed update
after mixing before accepting convergence. The reported residuals describe
that update. The ladder and ring products use contiguous pair indices and
cost $O(o^4v^2+o^2v^4+o^3v^3)$ for $o$ occupied and $v$ virtual spin
orbitals, with fourth-order storage and eight packed history entries.

### Device replay

Run `python -m pytest python/tests/test_scf.py -k TestCudaUCCSD` with the
HF and CUDA extension. The four geometries above use the same occupations
and MINAO start on both paths. Compare each energy at relative tolerance
$10^{-9}$ to the CPU path, in addition to the PySCF bounds above.

The accepted UHF coefficient snapshot supplies four successive contractions
$B_{jklp}=\sum_i A_{ijkl} C_{ip}$, rotating the contracted axis to the end.
This costs $O(n^5)$ for each of the three spin blocks in an $n$-function
basis. Two matrix products per spin project the core Hamiltonian into
the accepted MO basis. A block per like-spin matrix element reduces the
occupied contribution to the physical Fock matrix. For each single
$(i,a)$ a block reduces the $(m,e)$ terms of the update, including the
two inner contractions over virtual and occupied orbitals. Exchanging
$e$ and $f$ in both factors of the virtual term preserves its sign.

The virtual ladder accumulates
$\frac12\sum_{ef}\tau_{ij}^{ef} W_{abef}$ in slabs of $ab$ pairs.
Each slab spans all $ef$ pairs and reuses the two contiguous rotation
buffers. One matrix product contracts each slab into disjoint output
columns, with no partial sums shared between slabs. The
next scheduled Jacobi step supplies the unmixed residual of the previous
iterate. Once both residuals and the energy change pass, later scheduled
products write only scratch and cannot change the accepted amplitudes.

Each initialization thread decodes one independent amplitude. Within a
same-spin pair sector the index $p=i(i-1)/2+j$ gives
$i=\lfloor(1+\sqrt{1+8p})/2\rfloor$ and $j=p-i(i-1)/2$. This takes
constant work per amplitude and avoids transferring a host index table.
UHF and UCCSD each submit four iterations per chunk with at most two
chunks outstanding. A stream callback publishes the completed chunk's
stop state from pinned storage. The device retains the first accepted
iteration even if another chunk has already been submitted.
