# Scalar NC nonlinear core correction: displaced Si₂

Nonlinear core correction (NLCC) with PBE on CPU and CUDA PW against QE 7.6
`pw.x`: total energy, −TS, every force component and all six stress
components, for the core and its core-free control.

Files: `qe/<case>.in` + `qe/<case>.out` (four decks and QE outputs),
`Si.upf`, `pins.jsonl` (four pins), `case.h` + `cpu.cpp` / `cuda.cu` (the
Atomiverse case, public API only: `forces()` then `stress()` on one method).

`Si.upf` is the unmodified Si member of PseudoDojo scalar-relativistic PBE
standard 0.4 (<https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz>;
ONCVPSP 3.3.0, GNU GPL, D. R. Hamann, Phys. Rev. B 88, 085117 (2013)). The
decks read it as `Si-on.upf`; `Si-off.upf` is the same file with the
`PP_NLCC` block removed and `core_correction` changed from T to F (the case
writes it to the temporary directory; for QE place both next to the deck).

## Cases

Two Si in a skew 5.7/5.5/5.3 Å cell with displaced sites, `ecutwfc/ecutrho
= 12/48` Ry, a 48³ FFT, Γ, `nosym`, PBE, eight valence electrons,
`mixing_beta = 0.25`, `conv_thr = 1e-12` (native `tol = 1e-9`). `rks-*`:
seven bands, Fermi–Dirac `degauss = 0.02` Ry. `uks-*`: fixed occupations,
five bands, `tot_magnetization = 2` (multiplicity 3).

| Deck | `!` total energy (Ry) | −TS (Ry) |
| --- | ---: | ---: |
| `rks-on` | −16.43914525 | −0.06676918 |
| `rks-off` | −15.08775647 | −0.06660109 |
| `uks-on` | −16.43325133 | 0 |
| `uks-off` | −15.08225930 | 0 |

## Oracle

Quantum ESPRESSO 7.6 `pw.x` (`/usr/local/bin/pw.x` in the autodev image), one
MPI rank, one thread (QE `PW/src/set_rhoc.f90`, `upflib/rhoc_mod.f90`,
`force_cc.f90`, `stres_cc.f90`).

| File | SHA-256 |
| --- | --- |
| `Si.upf` | `39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282` |
| `qe/rks-on.in` | `865cd7e06e8e70cb1841a2fc2d8f22c69261315f468cb0e59fb29d83c9617b45` |
| `qe/rks-on.out` | `fe82d92ba3038053744ff406bd9133bc2d96f98fef89c31d716b03325084aac2` |
| `qe/rks-off.in` | `53efe8540a5821d858096b53649ed03403d841f8074c3a73ff3ec5ae6ddac7f2` |
| `qe/rks-off.out` | `c1c953419e39af0b8597298dcfdcfb6b4580903c19567adb66b2c7ddfbb72618` |
| `qe/uks-on.in` | `cb0f5bc3df8b29a144bf88fc500189c5d4678d2af869f9ec4bde35f72df8b3eb` |
| `qe/uks-on.out` | `8d515174acc09088f56fb51d986dce3f3221cf4bb85808c1ef36254d0165a0b5` |
| `qe/uks-off.in` | `7bd7351dfe6907833d9770ab4bbd34a6cb5ecd33916d03b02abe19051b2746b8` |
| `qe/uks-off.out` | `67b5c98b3e6bdf2b01529fbf187db8fc3238a3aa880bea22552c4f668b16e9fa` |

`pins.jsonl` is, from the source root,

```sh
python3 -m tools.qe_oracle.pin_nlcc capture --decks regressions/pw/nlcc/qe \
  --command "OMP_NUM_THREADS=1 pw.x -in <case>.in (one MPI rank; Si-on.upf = Si.upf and Si-off.upf next to the deck)" \
  --output regressions/pw/nlcc/pins.jsonl
```

on the archived outputs: final `!` energy / 2 (Ha), `smearing contrib.
(-TS)` / 2 (Ha, 0 for fixed occupations), the total-force block / 2
(Ha/Bohr) and the total stress × 13.605693122994 / 0.529177210903³ (eV/Å³,
compression positive, xx yy zz xy xz yz). Capture also checks that QE
printed `+ core correction` exactly for the `-on` decks.

## Check

```sh
build/nlcc_cpu regressions/pw/nlcc/qe/*.in | grep "^{" > cpu.jsonl
python3 -m tools.qe_oracle.pin_nlcc check regressions/pw/nlcc/pins.jsonl cpu.jsonl
```

Limits: 1e-5 Ha (energy and −TS), 1e-4 Ha/Bohr per force component,
2e-3 eV/Å³ per stress component; the on − off core effect must match QE's
within twice those limits and QE's must exceed them.

## Public Python replay

From the repository root with PW enabled, use a writable temporary directory
for the native records. The archived pins and decks stay unchanged.

```sh
work=$(mktemp -d)
python3 -m regressions.pw.nlcc.replay "$work/native.jsonl"
python3 -m tools.qe_oracle.pin_nlcc check regressions/pw/nlcc/pins.jsonl "$work/native.jsonl"
```

The replay verifies the UPF, deck and output hashes. It transposes QE's
lattice rows into molpy lattice columns and keeps Cartesian positions in Å.
Each fresh method calls `forces(frame)` then `stress(frame)` at unchanged
geometry. The replay checks convergence and Frame publication after both
calls. Frame energy uses PW's 13.605693 eV/Ry conversion. The energy
comparison uses `last_result.energy_ha` directly.

The replay requires four distinct converged records, two core effects and
finite values of the expected shape. Fixed UKS has zero −TS. The restricted
QE −TS change must exceed 1e-5 Ha and its residual must be at most 2e-5 Ha.
The standalone pin checker also accepts subsets, so use the replay for the
complete check.

For a negative control, run the following command. It must exit with status
1 and print a failed core effect for each spin treatment. It substitutes
the stripped provider in both on cases while keeping the same QE pins.

```sh
python3 -m regressions.pw.nlcc.replay --strip-all "$work/stripped.jsonl"
```

## Algorithm

`CoreCorrection` (`cpu/planewave/internal/core_correction.h`): with ρ_c(r)
on the UPF mesh truncated as QE `msh` (first point beyond 10 Bohr, made
odd), the form factor f_s(q) = 4π/Ω ∫ r² ρ_c(r) j₀(qr) dr (Simpson) is
tabulated on the shared `RadialTable` and interpolated with its derivative
f′_s. With P_a = e^{−iG·R_a}, ρ_c(G) = Σ_a P_a f_s(|G|):

```
E_xc  = E_xc[ρ + ρ_c]            (spin: ρ_σ + ρ_c/2 per channel)
E_dc  = Ω Σ_G Re[V_xc*(G) ρ(G)]  (valence only)
F_a   = Ω Σ_G G Re[i V*(G) P_a f_s(|G|)]
W_ab += Ω Σ_G Re[V*(G) Σ_a P_a f′_s(|G|)/|G|] G_a G_b
```

with V the final V_xc (spin: ½(V↑ + V↓)). The augmented XC point virial
already holds the core volume term. CUDA evaluates the same contractions on
the device in the closed-form frozen-functional slice; elsewhere it rejects
NLCC forces and takes stress by strain finite differences.

### Orbital and density grids

The restricted smeared solve reuses the orbital FFT grid for the valence
density. A product of orbitals at one k-point has frequencies G − G′.
The existing `compact_band_grid` requires both those differences and the
density sphere to fit below Nyquist, so sampling the product there recovers
the same Fourier coefficients. This reduces the per-band transform cost
from O(N log N) on the padded grid to O(M log M) on the orbital grid,
M ≤ N. The core and final nonlinear XC quadrature retain the full grid.

During trial SCF sweeps a complete warm Davidson basis may return after
two corrections if the largest band residual has decreased. These orbitals
only predict a density for the next Hamiltonian. Before accepting a density
the solver restores independent seeds and applies the final residual target.
The frozen-band calculation uses the same compact grid criterion and
reapplies H to each final band with an independent, unpruned FFT. The
local matrix element is V_eff(G − G′), so the same bound prevents aliases
in this check and reduces its FFT cost to O(M log M) per band. The check
still includes the kinetic and nonlocal terms and uses the original
residual threshold.

For each Davidson expansion the CPU solver projects the normalized
preconditioned residuals as a block D. With V the fixed orthonormal basis,
it applies D ← D − V(V†D) twice, then removes the preceding accepted
corrections from each column in band order, also twice. The two subspaces
are orthogonal, so their projectors commute in exact arithmetic. The
fallback for a null direction projects the original residual against the
entire current basis. For G plane waves, m old vectors and b corrections,
the cost remains O(Gmb + Gb²), but matrix multiplication reuses V across
columns at the cost of O(Gb + mb) scratch space. The Ritz problem and
residual thresholds are unchanged.
