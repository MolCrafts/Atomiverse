# Scalar NC f projectors: displaced skew Si₂

Restricted PBE with fixed occupations (four doubly occupied bands) on CPU
and CUDA PW against QE 7.6 `pw.x`: total energy, every force component and
all six stress components, for a norm-conserving potential with two l = 3
projectors and for its f-free control, at Γ and on the full unshifted 2³
mesh (eight k points, no symmetry reduction).

Files: `qe/<case>.in` + `qe/<case>.out` (four decks and QE outputs),
`pins.jsonl` (four pins), `Si-f.upf`, `Si-no-f.upf`, `Si.dat` (generator
input), `case.h` + `cpu.cpp` / `cuda.cu` (the Atomiverse case, public API
only: `forces()` then `stress()` on one method).

## Fixture

`Si-f.upf` is ONCVPSP 4.0.1 (commit `5c11bbe06d2c843bbdfaf223df5669a317c79c6e`,
D. R. Hamann, Phys. Rev. B 88, 085117 (2013)) run on `Si.dat`: scalar
relativistic PBE Si, valence 4, no core correction, eight β records
(s, s, p, p, d, d, f, f) on the first 364 points of a uniform 0.01 Bohr
mesh of 1,524 points (to 15.23 Bohr). It is a regression input, not a
production Si model (ONCVPSP reports an s ghost at 6.2 Ha). `Si-no-f.upf`
is the same file with β 7–8 and their D rows/columns removed
(`tools/qe_oracle/inputs/pw-nc-f-projectors/control.py Si-f.upf Si-no-f.upf`).

```sh
"$ONCV/src/oncvpsp.x" < Si.dat > generator.out
sed -n '/^ *<UPF version=/,/<\/UPF>/p' generator.out > Si-f.upf
```

## Cases

Cell rows (Bohr) (0.12, 5.02, 5.18), (5.19, −0.09, 5.07), (5.04, 5.13, 0.16);
Si at (0, 0, 0) and (2.84, 2.39, 2.65) Bohr; `ecutwfc/ecutrho = 26/104` Ry,
explicit 24³ grid, `nosym`, `noinv`, `mixing_beta = 0.5`,
`conv_thr = 1e-12` Ry.

| Deck | `!` total energy (Ry) | iterations |
| --- | ---: | ---: |
| `gamma-f` | −14.45323754 | 41 |
| `gamma-no-f` | −14.45292585 | 41 |
| `full222-f` | −15.54316108 | 13 |
| `full222-no-f` | −15.54266258 | 13 |

QE f minus control: ΔE = −1.558e−4 Ha (Γ), −2.493e−4 Ha (2³); the largest
force change is 1.17e−4 Ha/Bohr (2³ F_x) and the largest stress change
5.5e−4 eV/Å³. Only the energy effect exceeds its absolute limit, so the
force and strain derivatives of the f channel are also checked by the
unit tests (Cartesian jets, solid-harmonic gradients, strain FD).

## Oracle

Quantum ESPRESSO 7.6 `pw.x` (`/usr/local/bin/pw.x` in the autodev image),
one MPI rank, one thread, run in `qe/` with the UPFs one folder up.

| File | SHA-256 |
| --- | --- |
| `qe/gamma-f.in` | `495d74200b862a4bebbdddd83caaf135e46b6e46c23a1302bba8a9c352412130` |
| `qe/gamma-f.out` | `26483a0bfb0c995f9e3385dfc39093edab9c4c8a9e08b101a438574b252f1862` |
| `qe/gamma-no-f.in` | `2f930f702db0c2fcab27319cb243b4fdb391282b84ac7822fc785a6465d4a797` |
| `qe/gamma-no-f.out` | `51b46c6e331af2104b3634aafe7da1288faaf0f57fb0704a862c88ff84a673f5` |
| `qe/full222-f.in` | `c5b9cbb2e331e3a63622002f592ee3fb87b3032262d6508f16d97f6a5e83d1f4` |
| `qe/full222-f.out` | `a4bb4d2afee73ec0b13da7b45cc90486846e0a7680fcf9ee431460e4decb3819` |
| `qe/full222-no-f.in` | `91e52496cc8d26357bd6f81d30f4e618cbf1e05000a888d32c98e233d8a118c7` |
| `qe/full222-no-f.out` | `a0762f1092a9a60fee174924600cbc76423f7a56f58543fe2e6360333ac42a95` |
| `Si-f.upf` | `04eafec5e62ef98ce571548e3f420e1582ca1e0e40cbe7a1c694feacdc98a7b6` |
| `Si-no-f.upf` | `a735b59d28272ccab8a842c724f1762246dffa2e0747cc0484ed0ec9f1d5a78a` |
| `Si.dat` | `eb573e77f788a0b54feaad0055f98f9b5361ba334023f9da3cf35e6947eacd8b` |

```text
full222-f.out
   2:      Program PWSCF v.7.6 starts on 16Dec2026 at  8:56:15
 442: !    total energy              =     -15.54316108 Ry
 455:      atom    1 type  1   force =     0.10043701   -0.03926928    0.02622689
 456:      atom    2 type  1   force =    -0.10043701    0.03926928   -0.02622689
 482:    0.00098203  -0.00009517  -0.00003669          144.46      -14.00       -5.40
 483:   -0.00009517   0.00096742  -0.00052973          -14.00      142.31      -77.93
 484:   -0.00003669  -0.00052973   0.00106998           -5.40      -77.93      157.40
```

`pins.jsonl` is, from the source root, after running each deck,

```sh
python3 -m tools.qe_oracle.pin_nc_f_projectors capture \
  --decks regressions/pw/nc-f-projectors/qe \
  --command "OMP_NUM_THREADS=1 pw.x -in <case>.in (one MPI rank, run in qe/; Si-f.upf and Si-no-f.upf in ../)" \
  --output regressions/pw/nc-f-projectors/pins.jsonl
```

final `!` energy / 2 (Ha), the ordered total-force block / 2 (Ha/Bohr) and
the total stress × 13.605693122994 / 0.529177210903³ (eV/Å³, compression
positive, xx yy zz xy xz yz); each row keeps the quoted QE lines. Two fresh
QE captures gave identical pins.

## Check

```sh
build/nf_cpu regressions/pw/nc-f-projectors/qe/*.in | grep "^{" > cpu.jsonl
python3 -m tools.qe_oracle.pin_nc_f_projectors check \
  regressions/pw/nc-f-projectors/pins.jsonl cpu.jsonl
```

Limits: 1e-5 Ha, 1e-4 Ha/Bohr per force component, 2e-3 eV/Å³ per stress
component, on the totals and on each f − control difference.

## Method

QE: `upflib/beta_mod.f90` `init_tab_beta`/`interp_beta`, `init_us_2`
(`(−i)^l`, `ylmr2`), `force_us.f90`, `stres_us.f90`. Atomiverse uses its one
KB path for every l ≤ 3: for q = G + k and atom a,

    β_apm(G) = (4π/√Ω) (−i)^l e^{−i q·R_a} h_lm(q) R_p(|q|),
    h_lm = |q|^l Y_lm(q̂),   R_p(q) = ∫ r^{l+1} β_p(r) b_l(qr) dr,
    b_l(x) = j_l(x)/x^l,    b'_l(x)/x = −b_{l+1}(x),

with R_p and its slope on the shared `RadialTable` (QE dq = 0.01 Bohr⁻¹,
four-point Lagrange), b_3 from its even series (b_3(0) = 1/105) below
x = 1 and upward recurrence above, and h_lm, ∇h_lm and (−i)^l (= +i for f)
from `cpu/planewave/internal/projector_harmonics.h` on the host and the
device. The seven f harmonics are the L²-normalized real set of QE `ylmr2`
up to a signed permutation within the shell, which Σ_m |β_lm⟩⟨β_lm| does
not see. The local potential and its G = 0 term integrate QE's `msh`
prefix (first point beyond 10 Bohr, odd; `read_pseudo.f90` `readpp`):
over the full 15.23 Bohr mesh this fixture's energy would be off by
≈1.6e−5 Ha.
