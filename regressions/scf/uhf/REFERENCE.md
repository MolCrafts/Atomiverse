# scf/uhf

## Balanced MINAO and the O₂ Hcore control

The external oracle is PySCF 2.15.1. Run from the repository root with
single-threaded BLAS for repeatable output. Table generation also uses
clang-format 23.1.8 and the repository style.

```bash
python tools/gen_minao_data.py --check src/cpu/scf/minao_data.cpp
python tools/pyscf_oracle/pin_minao.py --input tools/pyscf_oracle/inputs/minao.json > regressions/scf/uhf/minao-pyscf-2.15.1.jsonl
```

Each input row gives the case name, ordered coordinates in Å, charge and
twice the spin. Each corresponding output line gives the program version,
AO labels, overlap, spectrum, rank, initial spin matrices and traces, final
energy in Ha and analytic gradient in Ha/Bohr. Lines 1–12 include the full
tagged MINAO occupations, occupied subset and total density. For example,
line 5 gives HeH⁺ a projected trace of 2.97995189850125 electrons. Line 13
uses the Hcore start for triplet O₂. Its energy is −147.37855914166414 Ha,
compared with −147.6339467854502 Ha from MINAO on line 12.

`minao.cpp` is a standalone replay linked against the HF-enabled
`atomiverse` target. It uses fresh UHF instances for `run` and `forces`.
Both calculations use Cartesian all-electron STO-3G, zero damping, CDIIS
from cycle 1, 200 cycles maximum, energy tolerance 1e-12 Ha and orbital
gradient tolerance 1e-8. Compare |ΔE| < 1e-8 Ha, each |Δg| < 1e-6 Ha/Bohr
and each |Σg| < 1e-8 Ha/Bohr. Convergence alone cannot verify a seed.

### Public Python convergence and spin replay

With the HF-enabled package installed, run the following from the repository
root. Each record includes the nuclear charges and ordered positions in Å.

```bash
python regressions/scf/uhf/minao.py
```

The replay constructs a fresh `atomiverse.UHF` for each `run(frame)` and
`forces(frame)`. It uses the settings above and eight CDIIS vectors. The
first energy has no predecessor. Subsequent CPU steps require both the
energy change and the combined Frobenius norm of the two spin residuals
to be strictly below their limits. A run that reaches its budget without
converging has no valid `spin_square()` result.

The replay converts forces from eV/Å to gradients by dividing by
−(27.211386245988 × 1.8897261245650618). It applies the bounds above and
requires an absolute error below 1e-9 in ⟨S²⟩ after each call. PySCF
2.15.1 supplies the final values through `scf/hf.py:kernel`,
`grad/uhf.py` and `scf/uhf.py:spin_square`. For occupied spin orbitals
the latter evaluates (Nα − Nβ)²/4 + (Nα + Nβ)/2 − ‖Cαᵀ S Cβ‖²_F.
The MINAO seed uses `breaksym=0` even for open shells. The O₂ Hcore
control occupies the two spin channels separately.

### CUDA ground-state replay

Run `python regressions/scf/uhf/minao.py --cuda` with CUDA 12.4 or later.
This checks the same PySCF limits on both public calls for the twelve
balanced MINAO cases. The polarized Hcore control remains CPU-only.
The dense STO-3G s/p path accepts H through O and at most 215 orbitals.
It requires the built-in convergence criterion. For example, after preparing
the OH Frame as in the replay, use

```python
from atomiverse import CudaUHF

solver = CudaUHF("STO-3G", 5, 4, tol=1e-12, max_iter=200)
solver.conv_tol_grad = 1e-8
forces = solver.forces(frame)
print(solver.energy(), solver.spin_square(), solver.iterations())
```

The CUDA graph checks both spin channels together. Density change and
energy change in Ha must each fall below `tol`. The orthonormal commutator
has two opposite off-diagonal blocks per spin, so its combined norm must
fall below both √tol and √2 times a positive occupied-virtual
`conv_tol_grad` (zero disables that extra bound). A candidate must pass
again without extrapolation or shift. This step counts against the budget
and leaves the eight-vector history unchanged. Failure resumes ordinary
mixing unless the budget is exhausted or either eigensolver failed.

The graph captures the initial step and all startup and ring positions
once. It selects one mixer on each pass. Batched cuBLAS LU solves the
same bordered Pulay system with preallocated scratch. Above 32 orbitals
the cooperative Jacobi solver diagonalizes QᵀF′Q in the previous
orthonormal orbital basis Q after step zero. Back-rotation and a polar
refinement U(3I − UᵀU)/2 prevent accumulated orthogonality drift.
These dense products cost O(n³) per spin with O(n²) scratch. Because
C = XC′ and XᵀSX = I, the occupied overlap for spin squared is simply
C′αᵀC′β, computed on demand in O(n Nα Nβ).

### Initial energies for F, Ne and Na through Cl

Generate the twelve records with PySCF 2.15.1 and one BLAS thread. Run
the replay with the HF-enabled Python package.

```bash
{
  python tools/pyscf_oracle/pin_minao.py --input tools/pyscf_oracle/inputs/minao-second-row.json --basis 6-31g --initial-only &&
  python tools/pyscf_oracle/pin_minao.py --input tools/pyscf_oracle/inputs/minao-ne.json --basis def2-tzvppd --initial-only
} > regressions/scf/uhf/minao-second-row-pyscf-2.15.1.jsonl
python regressions/scf/uhf/minao_second_row.py
```

Lines 1–8 contain F and Na–Cl, lines 9–11 NaCl, HCl and Na⁺, and
line 12 Ne in Cartesian def2-TZVPPD because 6-31G lacks Ne here.
The occupied Ne–Cl columns come from the same pinned PySCF ANO-RCC
file below. The independent Basis Set Exchange check covers H–F only.

For each input density, PySCF `scf/hf.py:energy_tot` and
`scf/uhf.py:energy_elec` give the nuclear repulsion plus
½ Σσ Tr[(h + Fσ) Pσ]. Compare `initial_ha` to `UHF.energy()` after one
undamped iteration within 1e-9 Ha. For example Na and Na⁺ both give
−161.78346344062143 Ha with Tr(PS) = 10.99943909491162. Check the
unmixed Hcore value for polarized systems. At equal spin populations
the native Hcore start mixes frontier orbitals, so use it only to detect
fallback. The replay reads both spin matrices and the AO metric with
`UHF.initial_density(frame, with_overlap=True)` and checks the entries
and traces at the limits below. Passing `--force-hcore` must fail the
MINAO seed comparison before the energy check.
The `guess.631g.seed.minao` benchmark measures a cold start with no SCF
iterations. Each participant returns both spin densities in unit-normalized
AO coordinates and their projected electron counts.
The initial-energy benchmark compares one native iteration with PySCF
`max_cycle=0` on the same initial density. The Hcore row uses only polarized
atoms to match the unmixed PySCF control. Neither is a converged solve.
For Cartesian d and f components, PySCF retains nonunit diagonal
overlaps. Use Dᵢᵢ = √(Sᵢᵢ/Sᵢᵢᴾʸˢᶜᶠ) for the coordinate change below.

### Projection and comparison

PySCF `scf/hf.py:init_guess_by_minao` uses `ano` (ANO-RCC), distinct
from the Molpro `minao` basis. For each neutral atom, `scf/atom_hf.py:frac_occ`
uses `NRSRHF_CONFIGURATION`. A channel of population q and degeneracy
d = 2ℓ + 1 has floor(q/(2d)) filled radial columns and a remaining
occupation (q mod 2d)/d on each angular component. The generator keeps
primitive-major coefficients and drops only columns with exactly zero
weight. Ghosts supply target orbitals only.

For target overlap S and cross-overlap B, `scf/addons.py:project_mo_nr2nr`
uses `_project_solve` with eigenvalues strictly above 1e-6. Require full
rank here. On that domain the projection is the solution of SC = B.
Solve all occupied columns together. The density P = C diag(f) Cᵀ is a
sum of terms fⱼ cⱼ cⱼᵀ, so omitting zero terms is exact. For n target and
m retained auxiliary AOs this takes O(n³ + n²m) work after overlap
construction and O(n² + nm) storage. Singular targets are a rejection
control. No truncated-rank equivalence is assumed.

Use `scf/uhf.py:UHF.init_guess_by_minao(breaksym=0)` and compare both
spin matrices before the first Fock build, each equal to P/2 here.
PySCF normalizes STO-3G contractions. For the rounded contractions used
by `ShellList`, set Dᵢᵢ = √Sᵢᵢ and compare DPD and D⁻¹SD⁻¹ to PySCF.
This change of AO coordinates preserves Tr(PS) without adjusting charge.
The replay checks that CUDA UHF rejects fluorine by atomic number at setup
because its target STO-3G basis is absent. A missing auxiliary entry on a
supported target instead logs the atomic number and retains Hcore.

Absolute limits are 1e-12 per occupation, 1e-9 per normalized overlap or density entry and
1e-9 electrons per trace. A negative control perturbs one B p occupation
by 0.1 with the pins fixed. Both occupation and seed checks must fail.
The final oracle calls `UHF.kernel(dm0=seed)` and
`nuc_grad_method().kernel()` (`grad/uhf.py`, `grad/rhf.py`).

For a separate FP64 force comparison between implementations, tighten
the orbital-gradient and density-residual thresholds to 1e-13 each.
The 1e-8 orbital-gradient setting suffices for the external oracle but
can leave iteration error above the relative force threshold.
Require relative errors below 1e-9 for energy and every nonzero force.
For symmetry zeros (reference magnitude below 1e-12 Ha/Bohr), require
absolute agreement within 1e-9 Ha/Bohr. The seed comparison uses the
original criteria regardless of the final convergence thresholds.

### Paired device replay

Compile the same `minao.cpp` as CUDA C++20 (CMake source property
`LANGUAGE CUDA`) and link against the CUDA and HF enabled `atomiverse`
target with separable compilation. This selects the tighter thresholds
above for rows 1–12 and checks both device execution flags on the force
path. Before either solver runs, represent the paired coordinates in
`cuda::mixed_t`, matching Frame upload (FP32 for single, FP64 otherwise).
This avoids comparing gradients at two different geometries. Keep the
original PySCF pins and limits in every mode. Row 13 remains the explicit CPU Hcore control. Fluorine has auxiliary
data but no STO-3G target in this pack.

The device projection normalizes each packed radial contraction once.
Each thread computes one cross-overlap at column-major offset i + nj
from current device centers. Cholesky factorization and a multi-column
solve give C for positive definite S. Scale column j by its occupation
and multiply by Cᵀ into the expired factor buffer. Each spin receives
(P + Pᵀ)/4. This has the same asymptotic cost as the CPU projection.
The matrix unit checks each spin against the CPU projection to 2e-12,
including a basis-only center between occupied centers. That last case
tests internal packing only. Public CUDA UHF has no ghost selector.

### ANO-RCC data provenance

PySCF 2.15.1 (Copyright 2014-2024 The PySCF Developers, Apache-2.0)
supplies the offline reader and `gto/basis/ano.dat` dated 2019-01-21,
SHA-256 `940e3cd63db8105254ea971d1397b87625602d478dc0415c169b8d7839abe4c3`.
No PySCF implementation is copied. The occupied H–F exponents and
coefficients were independently matched exactly to the
[Basis Set Exchange ANO-RCC revision 0](https://github.com/MolSSI-BSE/basis_set_exchange/blob/master/basis_set_exchange/data/ano/bse_v0/ANO-RCC.0.json)
(SHA-256 `244f3e07c91962d52d4711a3d0d40d03f1f91b9b6388d958663a2531f867887f`).
The generated table selects occupied columns, changes storage order and
adds neutral occupations. Omit `--check` to regenerate it.

- H, He — Widmark, Malmqvist and Roos, Theor. Chim. Acta **77**, 291–306 (1990).
- Li, Be — Roos, Veryazov and Widmark, Theor. Chem. Acc. **111**, 345–351 (2003).
- B–F — Roos, Lindh, Malmqvist, Veryazov and Widmark, J. Phys. Chem. A **108**, 2851–2858 (2004).
- Basis Set Exchange — Pritchard et al., J. Chem. Inf. Model. **59**, 4814–4820 (2019).

Retain the [Basis Set Exchange BSD-3-Clause notice](https://github.com/MolSSI-BSE/basis_set_exchange/blob/master/LICENSE)
with source and binary distributions of the table.

```
Copyright (c) 2020 The Molecular Sciences Software Institute, Virginia Tech

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived
from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```


### Direct Coulomb and exchange at the initial density

The direct and cached Coulomb kernels reuse Gaussian products across shell quartets,
following the pair preparation in libcint's `CINTset_pairdata`. This costs
one record per primitive pair in the surviving shell pairs. The number of
product preparations grows quadratically with the shell count at fixed
contraction length, while the quartet traversal remains at most quartic.

For a primitive pair of exponent $g$, product center $P$, prefactor $c$
and total angular momentum $L$, every Cartesian component is bounded by
$M \exp(-g|x-P|^2/2)$ with
$M=|c|\prod_{X=A,B}(|P-X|+\sqrt{L/g})^{l_X}$.
This follows by bounding each power $r^k\exp(-gr^2/2)$ for $k\le L$
at its maximum. The envelope's Coulomb norm is
$M\sqrt{8\pi^{5/2}/g^{5/2}}$. For a shell pair with Schwarz bound $Q$
and $N$ primitive pairs, omitting products below $\epsilon Q/N$ in
this norm bounds their combined norm by $\epsilon Q$ (FP64 machine
epsilon). Cauchy–Schwarz then bounds the omitted quartet contributions
before contraction. The shell and density screening thresholds are unchanged.

## UHF / STO-3G — H₂⁺, H₂, H₂O⁺

Out-of-library consumer of `cpu::scf::UHF` and, when CUDA is on,
`cuda::scf::UHF`. Same geometry and the same PySCF numbers on both.

### Oracle

PySCF 2.14.0, offline:

```bash
python tools/pyscf_oracle/pin_scf.py uhf --geom h2 --basis sto-3g --charge 1 --spin 1 --grad --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py uhf --geom h2 --basis sto-3g --charge 0 --spin 0 --grad --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py uhf --geom water --basis sto-3g --charge 1 --spin 1 --grad --conv-tol 1e-12
```

`oracle: pyscf`. Cartesian STO-3G. Energies are `e_tot_ha`. Gradients are
`grad_ha_bohr` from `nuc_grad_method().kernel()` (∂E/∂R).

| System | Electrons (α, β) | Charge | E [Ha] |
| --- | --- | --- | --- |
| H₂⁺ at 0.74 Å | (1, 0) | +1 | −0.538205447565 |
| H₂ at 0.74 Å | (1, 1) | 0 | −1.116759307396 |
| H₂O⁺ (oracle water geometry) | (5, 4) | +1 | −74.655898713621 |

H₂⁺ gradient [Ha/Bohr], atoms along z: (0, 0, +0.191355066881) and
(0, 0, −0.191355066881).

H₂ gradient: (0, 0, −0.027679600707) and (0, 0, +0.027679600707).

H₂O⁺ gradient, atoms O, H(+y), H(−y):

| Atom | x | y | z |
| --- | --- | --- | --- |
| O | 0 | 0 | −0.095196667501 |
| H | 0 | −0.084875484950 | +0.047598333750 |
| H | 0 | +0.084875484950 | +0.047598333750 |

Gates: |ΔE| < 1e-8 Ha, element-wise |Δg| < 1e-6 Ha/Bohr, |Σ g| < 1e-8 Ha/Bohr.

The CUDA path is device s/p integrals and `launch_uhf_forces_sp`. It throws
if the basis is outside STO-3G l ≤ 1.


## CUDA UHF / STO-3G — O₂ and OH

Out-of-library consumer of `cpu::scf::UHF` and, when CUDA is on,
`cuda::scf::UHF`. Same geometry and the same PySCF numbers on both.
The device leg must report `last_scf_on_device` and `last_force_on_device`.

### Oracle

PySCF 2.14.0, offline (`oracle: pyscf`):

```bash
python tools/pyscf_oracle/pin_scf.py uhf --geom o2 --basis sto-3g --spin 2 --grad --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py uhf --geom oh --basis sto-3g --spin 1 --grad --conv-tol 1e-12
```

Cartesian STO-3G. Energies are `e_tot_ha`. Gradients are `grad_ha_bohr`
from `nuc_grad_method().kernel()` (∂E/∂R). PySCF's default initial guess
is MINAO (`UHF.init_guess_by_minao`: spin-averaged, because `_break_dm_spin_symm`
does not run when `mol.spin != 0`). The core-Hamiltonian guess is a different
O₂ minimum (−147.378559141664 Ha) and is not the pin.

OH uses r(O–H) = 0.96966 Å along z (the experimental equilibrium distance).
O₂ uses the repository geometry r(O–O) = 1.2075 Å.

| System | Electrons (α, β) | Charge | Spin (2S) | E [Ha] |
| --- | --- | --- | --- | --- |
| O₂ triplet | (9, 7) | 0 | 2 | −147.633946785450 |
| OH doublet | (5, 4) | 0 | 1 | −74.362633276842 |

O₂ gradient [Ha/Bohr], atoms along z: (0, 0, +0.024814046022) and
(0, 0, −0.024814046022).

OH gradient [Ha/Bohr]: (0, 0, +0.056145481913) and (0, 0, −0.056145481913).

Gates: |ΔE| < 1e-8 Ha, element-wise |Δg| < 1e-6 Ha/Bohr, |Σ g| < 1e-8 Ha/Bohr.
Same thresholds as the STO-3G UHF gradient cases.

The CPU call sets `init_guess = MINAO`, no damping, and CDIIS from iteration 1
(PySCF `diis_start_cycle = 1`, `damp = 0`). The `UHF` constructor's historical
Hcore guess plus 0.7 damping is the other O₂ basin. The CUDA path packs the
same spin-averaged MINAO density once at setup; the SCF and the analytic
gradient stay on device (`launch_eri_sp`, `launch_uhf_forces_sp`).


## Reference — O₂ UHF/STO-3G analytic nuclear Hessian

### Method

Analytic UHF nuclear Hessian via unrestricted coupled-perturbed Hartree–Fock
(CPHF) linear response, HF/STO-3G on triplet O₂ (charge 0, \(2S=2\)). Public
API: `cpu::scf::UHF{BasisSet::STO3G, 9, 7}.hessian(frame, &guess)` with ROHF density warm-start
(same multi-minima path as `ump2-o2-sto3g` / `o2_rohf_sto3g`). Observable is
the dense Cartesian Hessian in eV/Å² (Frame/vib contract).

### Geometry

| Atom | x [Å] | y [Å] | z [Å] |
|---|---|---|---|
| O | 0.0 | 0.0 | 0.0 |
| O | 0.0 | 0.0 | 1.2075 |

20 Å cubic box (gas phase; the box does not enter the molecular SCF).
Same geometry as `o2_rohf_sto3g`, `ump2-o2-sto3g`, `o2_rohf_grad`.

### Pinned PySCF oracle

PySCF **2.14.0** (`~/work/.x86_64/bin/python`), run 2026-07-23, commands
verbatim:

```python
import numpy as np
from pyscf import gto, scf, hessian

mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2,
            cart=True, unit="Angstrom", verbose=0)
mf = scf.UHF(mol)
mf.conv_tol = 1e-12
e = mf.kernel()                       # -147.633946785450 Ha
h = hessian.UHF(mf).kernel()          # (natm,natm,3,3) Ha/Bohr^2
## Flatten to [3N,3N] and convert to eV/Å²:
##   HA_TO_EV = 27.211386245988
##   BOHR_IN_A = 0.529177210903
##   H_ev = H_ha * HA_TO_EV / BOHR_IN_A**2
```

Offline pin helper (optional extension):

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python - <<'PY'
## (script above)
PY
```

Pinned values at this geometry (eV/Å²). Off-axis elements are numerically
zero (\(\lesssim 10^{-14}\)); only the Cartesian-diagonal / stretch blocks
are product-gated.

| Element (row, col) | atoms/axes | Value [eV/Å²] |
|---|---|---|
| \(H_{xx}(0,0)\) | O1-x / O1-x | −1.0567201218 |
| \(H_{yy}(1,1)\) | O1-y / O1-y | −1.0567201218 |
| \(H_{zz}(2,2)\) | O1-z / O1-z | +135.7176127486 |
| \(H_{xx}(0,3)\) | O1-x / O2-x | +1.0567201218 |
| \(H_{yy}(1,4)\) | O1-y / O2-y | +1.0567201218 |
| \(H_{zz}(2,5)\) | O1-z / O2-z | −135.7176127486 |
| \(H_{xx}(3,3)\) | O2-x / O2-x | −1.0567201219 |
| \(H_{yy}(4,4)\) | O2-y / O2-y | −1.0567201220 |
| \(H_{zz}(5,5)\) | O2-z / O2-z | +135.7176127485 |

Reference energy (not the product gate): \(E_{\mathrm{UHF}} = -147.633946785450\) Ha.

One real stretch frequency from the same Hessian (thermo analysis, not
gated): \(\nu \approx 2147.91\) cm⁻¹.

### Tolerance and its rationale

**1e-5 eV/Å² per gated element.** Analytic UHF CPHF and PySCF `hessian.UHF`
evaluate the same closed-form second derivatives; residual differences are
SCF/CPHF convergence noise. The stretch blocks are \(\sim 10^2\) eV/Å², so
1e-5 is a relative \(\sim 10^{-7}\) band — tight enough to catch a sign or
spin-channel error in the response or skeleton 2e pieces. Off-axis elements
are asserted only to be \(\lvert H_{ij}\rvert < 10^{-3}\) (near zero by
symmetry on this collinear geometry).

### References

- J. A. Pople, R. Krishnan, H. B. Schlegel, J. S. Binkley,
  *Int. J. Quantum Chem. Symp.* **13**, 225 (1979),
  DOI 10.1002/qua.560160825 — CPHF and analytic HF second derivatives.
- Y. Yamaguchi, Y. Osamura, J. D. Goddard, H. F. Schaefer,
  *A New Dimension to Quantum Chemistry: Analytic Derivative Methods in
  Ab Initio Molecular Electronic Structure Theory* (Oxford, 1994) —
  unrestricted Hessian.
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure
  Theory* (Wiley, 2000), response-theory chapter.

### What is checked

`cpu::scf::UHF{BasisSet::STO3G, 9, 7}` with ROHF warm-start → `uhf.hessian(frame, &guess)`
returns a 6×6 Hessian in eV/Å². Product gate: the nine Cartesian-diagonal /
stretch elements above within **1e-5 eV/Å²** of the pinned PySCF values;
failure prints got / want / tol and exits non-zero. ≤ 60 s, single node.


## N₂ ΔSCF (IMOM) / STO-3G — vertical α HOMO→LUMO pin

Closed-shell **ΔSCF** electronic excitation for N₂ at the experimental bond
length, with **IMOM** (initial maximum-overlap) occupation locking on the
non-Aufbau UHF re-SCF. Product API: `UHF::delta_scf(frame, from, to,
MomStyle::IMOM)` on a `UHF{basis, n_alpha, n_beta}`.

Literature / theory:

- A. T. B. Gilbert, N. A. Besley, P. M. W. Gill, *Self-Consistent Field
  Calculations of Excited States Using the Maximum Overlap Method (MOM)*,
  J. Phys. Chem. A **112**, 13164 (2008).
  DOI [10.1021/jp801738f](https://doi.org/10.1021/jp801738f)
- G. M. J. Barca, A. T. B. Gilbert, P. M. W. Gill, *Simple Models for
  Difficult Electronic Excitations*, J. Chem. Theory Comput. **14**, 1501
  (2018). DOI [10.1021/acs.jctc.7b00994](https://doi.org/10.1021/acs.jctc.7b00994)
  (IMOM = frozen initial reference)
- Implementation twin: PySCF `scf.addons.mom_occ_(uhf, (C,C), (occ_a,occ_b))`
  on a RHF-seeded α HOMO→LUMO promotion (IMOM; reference orbitals fixed).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | N₂, charge 0, singlet ground |
| Geometry (Å) | N(0,0,0); N(0,0,1.0977) — experimental bond length |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| Ground SCF | RHF → UHF warm-start, `conv_tol=1e-12` |
| Excited SCF | UHF, α occupation promote HOMO→LUMO (indices 6→7), β Aufbau; IMOM via `mom_occ_` |
| AO / MO | 10 AO; 7 occupied spatial MOs (14 e) |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py delta-scf \
    --geom n2 --basis sto-3g --conv-tol 1e-12
## optional: --from-mo 6 --to-mo 7  (defaults = HOMO/LUMO)
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{ground}}\) (RHF/UHF) | −107.495893307834 Ha | 1e-6 Ha |
| \(E_{\mathrm{excited}}\) (UHF-IMOM) | −107.192823826964 Ha | 1e-6 Ha |
| ΔE = \(E_{\mathrm{ex}}-E_{\mathrm{gs}}\) | 0.303069480870 Ha = **8.246940703328 eV** | **1e-4 eV** (product gate) |
| ⟨S²⟩ (excited, diagnostic) | ≈ 1.017 | (spin-contaminated Ms=0 single) |

CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)
(`units::kHartreeInEv`) — both sides of the eV gate use the same factor.

This is a **textbook minimal** ΔSCF foothold (not a spectroscopic band
assignment): STO-3G N₂ TDA S1 is ~9.13 eV on the same geometry; the ΔSCF
IMOM root is a single-determinant estimate of the HOMO→LUMO promotion.

### Gates (product regression)

- ΔE: \(|\Delta E_{\mathrm{ours}}-\mathrm{pin}| < 10^{-4}\,\mathrm{eV}\).
- \(E_{\mathrm{ground}}\) and \(E_{\mathrm{excited}}\): \(10^{-6}\) Ha.
- \(E_{\mathrm{excited}} > E_{\mathrm{ground}}\).

### Performance

Fair wall-time protocol (`tools/pyscf_oracle/fair_bench.py`): same geom/basis,
median of ≥3 runs, ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\), target ≤ 10.

```bash
bash -lc '
  module load buildenv-gcc/2026.03-mpich
  export OPENBLAS_ROOT=$OPENBLASDIR
  export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
  export LD_LIBRARY_PATH=$LIBRARY_PATH:$LD_LIBRARY_PATH
  ~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method delta_scf --geom n2 --basis sto-3g --repeat 3 \
    -- -- ./build/regressions/reg_delta-scf-n2
'
```

| Metric | Value |
|---|---|
| \(T_{\mathrm{pyscf}}\) median (s) | 0.0283 |
| \(T_{\mathrm{atv}}\) median (s) | 0.2217 |
| ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\) | **7.83** |
| within_10x | **true** |
| Notes | `OMP_NUM_THREADS=1`; ATV path = RHF warm-start + ground UHF + IMOM UHF (three SCF loops); PySCF twin = RHF + `mom_occ_` UHF |

### Public API (no Config bags)

```cpp
cpu::scf::UHF uhf(cpu::scf::BasisSet::STO3G, /*n_alpha=*/7, /*n_beta=*/7);
uhf.tol = 1e-12;
auto r = uhf.delta_scf(frame, /*from=*/6, /*to=*/7, cpu::scf::MomStyle::IMOM);
// r.delta_e_ev [eV]; r.e_ground / r.e_excited [Ha]
```

Members only: `MomStyle mom`, `set_mom_reference(det)`,
`SlaterDeterminant::with_occupation` — no `DeltaScfConfig`, no factories.


## Reference — N2 RHF/6-31G* 电离能:Koopmans 与 ΔSCF

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md(外部运行、钉定);
钉定脚本:`tools/pin_charges_oracle.py`(只在外部 venv 里跑,绝不进
CMake/ctest)。

| 字段 | 值 |
|---|---|
| 几何 (Å) | N(0,0,0); N(0,0,1.0977)(实验键长)|
| 基组 | 6-31G* (cartesian-6d) |
| PySCF 版本 | 2.14.0,`conv_tol = 1e-12` |
| E(N₂) RHF | −108.942662347983 Ha |
| **−ε_HOMO** | **0.611756029712 Ha = 16.64672961 eV**(`mf.mo_energy[nocc−1]`)|
| E(N₂⁺) UHF | −108.365971102534 Ha(`charge=1, spin=1`;⟨S²⟩ ≈ 0.766)|
| **ΔSCF IP** | **15.69256822 eV** = (E₊ − E₀)×27.211386245988 |
| 对照容差 | 各 ≤1e-3 eV |

物理背景(Szabo & Ostlund, *Modern Quantum Chemistry*, §3.3):HF 极限的
N₂ Koopmans IP ≈ 17.3 eV,实验 15.58 eV —— 冻结轨道高估;6-31G* 下
−ε_HOMO = 16.65 eV(基组未到极限,数值随基组走,故对照钉在**同基组**的
PySCF 值上,文献带只作宽松 sanity:15.5–17.5 eV)。ΔSCF 让阳离子轨道弛豫,
15.69 eV 低于 Koopmans 且更接近实验 —— 回归同时断言 ΔSCF < Koopmans。

阳离子只经构造参数配置:`cpu::scf::UHF uhf{Pople631Gs, 7, 6, /*charge=*/1}`。

`n2_ionization` 声明 **4 个 CPU 线程**；同一 case 按最高声明线程数运行。
完整 section 包含中性 RHF、轨道观察器和阳离子 UHF，并强制检查 **≤60 秒**。
基组、SCF 收敛控制、PySCF 参考值和各 1e-3 eV 容差保持不变。

引文:
- Koopmans, *Physica* **1**, 104 (1934), DOI 10.1016/S0031-8914(34)90011-2。
- Szabo & Ostlund, *Modern Quantum Chemistry* (Dover 1996), §3.3(N₂ 讨论:
  −ε_HOMO ≈ 17.3 eV vs 实验 15.6 eV)。
- 实验垂直 IP 15.58 eV:NIST WebBook (N₂)。

## UHF ΔSCF with live and frozen references

External reference from PySCF 2.15.1, neutral singlets, Cartesian STO-3G,
coordinates in Å from the geometry table in `tools/pyscf_oracle/pin_scf.py`.
For each row run both styles. The versioned stdout files in `delta-scf/`
include the spin masks, orbital energies, AO labels, spin densities and
convergence flags. Energy columns below reproduce the MOM and IMOM outputs,
which agree for these roots.

| File prefix | Geometry | α from → to | Ground (Ha) | Excited (Ha) | Gap (eV) |
| --- | --- | --- | ---: | ---: | ---: |
| n2 | n2 | 6 → 7 | -107.49589330783435 | -107.19282382696427 | 8.246940703326782 |
| water | water | 4 → 5 | -74.9630231384629 | -74.55005175261617 | 11.237523888816344 |
| water3 | water | 3 → 5 | -74.9630231384629 | -74.40648529753939 | 15.144166149877881 |

```sh
python tools/pyscf_oracle/pin_scf.py delta-scf --geom "$geom" --basis sto-3g \
  --conv-tol 1e-12 --from-mo "$from" --to-mo "$to" --mom-style "$style"
```

PySCF `scf/uhf.py` supplies ground-state `get_occ`, `make_rdm1`, `get_veff`
and `energy_elec` after an RHF warm start. For the excited solve,
`scf/addons.py:mom_occ_` selects each spin independently. IMOM retains
the promoted occupied columns R. MOM reinstalls the selector with the
chosen columns after each `get_occ` in `scf/hf.py:kernel`, including the
final convergence check. The two-rotation DensityStage unit distinguishes
the policies. Water 3 → 5 finishes with α mask 1111010 and β mask 1111100,
so publishing Aufbau occupations would fail even at the right energy.

The CPU selector uses symmetry of S to form B = S R once for IMOM or
once per MOM selection. Squared column norms of Bᵀ C give the same
projection scores as Rᵀ S C. For n basis functions and k occupied
orbitals the matrix products cost O(n²k). Gathering the chosen columns
for the density and spin diagnostic preserves the original MO indices.

Compile `delta-scf.cpp` as a standalone C++20 executable linked to
`atomiverse` with HF enabled. Pipe stdout to
`python regressions/scf/uhf/delta-scf/compare.py` with shell pipefail.
The client checks reuse, failed promotion and both Frame energy fields
in electronic and real units. Require convergence, finite values, exact
spin masks and counts, absolute errors ≤ 1e-8 Ha per total, ≤ 1e-4 eV
for the gap, and ≤ 1e-6 for ⟨S²⟩. For each spin require
‖P − P_ref‖F / ‖P_ref‖F ≤ 1e-6 in the common AO order. For N₂ the
degenerate transverse π pair admits a common change of axes around z.
Align the first nitrogen's α px/py density eigenvectors and apply that
same transformation to both atoms and both spins.

For the paired check compile the same client as CUDA C++20 with HF enabled.
It times alternating public CPU and CUDA calls on the same geometry, requires
relative agreement within 1e-9 on both totals and the gap, and emits CUDA
results for the same PySCF comparison above. Both calls include setup and
retrieval. The first device call can include JIT compilation.

The device calculation shares one integral workspace between two bounded
UHF schedules. For equal spin counts the identical MINAO spin seeds and
identical Fock updates preserve the closed-shell ground state. Each
schedule records the first accepted iteration followed by an accepted
unshifted physical Fock iteration. Subsequent iterations cannot overwrite
the saved coefficients, orbital energies, occupations or total. The
promoted ground-state columns seed both the excited density and B = S R.
A reduction per orbital scores Bᵀ C, then stable descending radix sorting
keeps lower MO indices first on ties. Gathering both AO and orthonormal
columns gives the density and the next level-shift projector without
permuting the published spectrum. MOM updates B from the gathered columns
and IMOM keeps the original B. Per spin the projections and density cost
O(n²k), with O(nk) reduction and gather work and O(n) fixed-width sorting.

As in PySCF `scf/diis.py:CDIIS.update`, one coefficient vector extrapolates
both spin Focks. Two Gram contractions give
Gᵢⱼ = ⟨eαᵢ,eαⱼ⟩ + ⟨eβᵢ,eβⱼ⟩ in O(n²m²) for m history slots.
For positive d = max diag(G), the bordered LU minimizes
cᵀ(G/d + 10⁻¹² I)c subject to Σcᵢ = 1. Scaling avoids rejection of
small commutators by an absolute LU pivot test. The relative diagonal
penalty limits amplification of nearly dependent histories. This changes
only the trial Focks. Acceptance still checks the physical commutators,
energy change and density change and requires an unshifted canonical step.

### Normalized Löwdin charges and spin after ΔSCF

`delta-scf/lowdin.jsonl` contains six PySCF 2.15.1 records. From the
repository root, generate the pins in the PySCF environment, then run the
comparison in the Atomiverse Python environment.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for spec in 'n2 6 7' 'water 4 5' 'water 3 5'; do
  read -r geom from to <<< "$spec"
  for style in imom mom; do
    python -B -m tools.pyscf_oracle.pin_scf delta-scf --geom "$geom" \
      --basis sto-3g --conv-tol 1e-12 --from-mo "$from" --to-mo "$to" \
      --mom-style "$style" --lowdin | jq -ce .
  done
done > regressions/scf/uhf/delta-scf/lowdin.jsonl
python regressions/scf/uhf/delta-scf/compare_lowdin.py
```

PySCF `scf/addons.py:mom_occ_` selects the occupied columns. For the
final spin densities from `scf/uhf.py:make_rdm1`, set Dᵢᵢ = Sᵢᵢ⁻¹ᐟ².
`lo/orth.py:orth_ao` gives X = D (D S D)⁻¹ᐟ². Check Xᵀ S X = I to
10⁻¹² and use T = Xᵀ S = (D S D)¹ᐟ² D⁻¹. In the identity metric,
`scf/uhf.py:mulliken_pop` and `mulliken_spin_pop` sum diagonal entries of
T Pσ Tᵀ by atom. Subtract the combined population from Z for charge
and subtract beta from alpha for spin. These atomic traces need no
alignment of the N₂ transverse axes. Both dense transformations and
symmetric diagonalization cost O(n³) for n AOs.

Keep the original six energy, occupation and density checks above.
For populations use the same energy threshold and set the UHF orbital
threshold to 10⁻⁹. Require each atomic value within 10⁻⁷ of PySCF and
each sum within 10⁻¹⁰ of both the pinned sum and the molecular charge
or spin count, in elementary charges or electrons respectively.
The water 3→5 negative control must reject both ground-state arrays.

## Unrestricted determinant spin squared

PySCF 2.15.1, Cartesian STO-3G, distances in Å along z from the origin.
The first atom of OH is oxygen. These commands use MINAO except for the
stretched H₂ core guess. UKS uses Slater exchange and VWN5 correlation on
the default PySCF level-3 grid. Set `grid = "MatchPySCF"` with `xc="LSDA"`
for the corresponding Atomiverse calculation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pin_spin_square() {
  python -B tools/pyscf_oracle/pin_scf.py "$1" --basis sto-3g --cart --conv-tol 1e-12 --conv-tol-grad 1e-10 --max-cycle 200 "${@:2}"
}
pin_spin_square uhf --geom h2 --spin 0
pin_spin_square uhf --geom oh --spin 1
pin_spin_square uhf --geom o2 --spin 2
pin_spin_square uhf --geom h2-1p5A --spin 0 --breaksym-mix
pin_spin_square uhf --geom h2 --charge 1 --spin 1
pin_spin_square uhf --geom h2-0p9A --charge 1 --spin 1
pin_spin_square uks --geom h2 --spin 0 --xc LDA,VWN
pin_spin_square uks --geom o2 --spin 2 --xc LDA,VWN
```

PySCF 2.15.1 printed `converged: true` for every row. The one-electron
solver diagonalizes directly.

| Method | Molecule | Å | (α, β) | iterations | e_tot_ha | s2 | multiplicity |
|---|---|---:|---|---:|---:|---:|---:|
| UHF | H₂ | 0.74 | (1,1) | 2 | -1.1167593073964253 | 0.0 | 1.0 |
| UHF | OH | 0.96966 | (5,4) | 11 | -74.3626332768421 | 0.7532550319517499 | 2.0032523874457255 |
| UHF | O₂ | 1.2075 | (9,7) | 7 | -147.6339467854502 | 2.003410857662126 | 3.0022730439865897 |
| UHF | H₂ | 1.5 | (1,1) | 19 | -0.9577067934055414 | 0.6948935607828768 | 1.9441127135872311 |
| UHF | H₂⁺ | 0.74 | (1,0) | 0 | -0.5382054475648963 | 0.75 | 2.0 |
| UHF | H₂⁺ | 0.90 | (1,0) | 0 | -0.5742460086733259 | 0.75 | 2.0 |
| UKS | H₂ | 0.74 | (1,1) | 2 | -1.1212061157024127 | 0.0 | 1.0 |
| UKS | O₂ | 1.2075 | (9,7) | 11 | -147.19380592228293 | 2.0002018418085816 | 3.00013455818807 |

Compare `spin_square()` to `s2` with absolute tolerance 1e-9 and energy
to `e_tot_ha` with absolute tolerance 1e-8 Ha, both with zero relative
tolerance. Use `tol=1e-12`, `conv_tol_grad=1e-10`, `max_iter=200`, zero
damping and eight DIIS vectors starting at cycle 1. The live UHF rows
`uhf.sto3g.minao.spin_square` and `uhf.sto3g.broken.spin_square` also
check the O₂ MINAO and dissociating H₂ energies against these pins.
For stretched H₂, Atomiverse mixes the alpha frontier orbitals from
`init_guess="hcore"`. PySCF uses opposite 45° rotations via
`_break_dm_spin_symm`. Reject collapse to the symmetric solution with
zero spin squared even if both programs collapse.

In PySCF `pyscf/scf/uhf.py`, `UHF.spin_square` selects occupied columns
and calls `spin_square` with the AO overlap S. Write
O = Cαᵀ S Cβ and m = (Nα − Nβ)/2. Its first return value is
m² + (Nα + Nβ)/2 − ‖O‖². The determinant already stores Nβ − ‖O‖²
from `compute_spin_contamination`, so adding signed m(m + 1) gives
the same result in constant time and space. With either channel empty,
the cache stores zero by convention and the answer is |m|(|m| + 1).
