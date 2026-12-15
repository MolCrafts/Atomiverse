# Periodic PBE-D3: fixed occupations, Γ

PBE-D3 on CPU and CUDA PW against QE 7.6 `pw.x`: total energy, every force
component and all six stress components, plus the D3-only differences
(D3 minus the uncorrected run, ATM minus the two-body run).

Files: `qe/<case>.in` + `qe/<case>.out` (18 decks and QE outputs),
`derivatives/*.in` + `*.out` (8 QE finite-difference decks), `pins.jsonl`
(all 26 pins), `case.h` + `cpu.cpp` / `cuda.cu` (the Atomiverse case, public
API only).

## Cases

All decks: `ecutwfc/ecutrho = 12/48` Ry, explicit 72³ grid, `mixing_beta =
0.3`, `conv_thr = 1e-12`, fixed occupations, Γ, `input_dft = 'pbe'`.
Pseudopotentials: `tests/data/pw/O_ONCV_PBE-1.2.upf` and
`regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth`
(Atomiverse uses the same analytic GTH-PBE-q1 H).

| Geometry | Content | Variants |
| --- | --- | --- |
| `water` | skew-cell H₂O, one H outside the cell | off, zero, zero-atm, bj, bj-atm |
| `dense` | shorter cell, one stretched OH (QE H CN 0.591) | off, zero, zero-atm, bj, bj-atm |
| `hydrogen` | two H; every ATM triangle repeats a basis index | off, zero, zero-atm, bj, bj-atm |
| `skew` | strongly skewed cell | off, bj, bj-atm |

`zero` is `dftd3_version = 3`, `bj` is `dftd3_version = 4`, `-atm` sets
`dftd3_threebody = .true.`. 14 of the 18 decks have D3 on.

## Oracle

Quantum ESPRESSO 7.6 `pw.x` (`/usr/local/bin/pw.x` in the autodev image), one
MPI rank, `OMP_NUM_THREADS=4`, each deck run as `input.in` next to its
pseudopotentials. Every pin row records the SHA-256 of its deck, its QE output
and the pseudopotentials it read:

| File | SHA-256 |
| --- | --- |
| `O_ONCV_PBE-1.2.upf` | `212d0bcacf75a66f5e086100069a3ddf5d754afd335f054ddfb4ca4b9e730400` |
| `H_GTH_PBE_q1.gth` | `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916` |

`pins.jsonl` is

```sh
python3 tools/qe_oracle/pin_periodic_dispersion.py capture \
  --decks regressions/pw/periodic-dispersion/qe regressions/pw/periodic-dispersion/derivatives \
  --command "<pw.x invocation>" --output regressions/pw/periodic-dispersion/pins.jsonl
```

on the archived outputs: final `!` energy / 2 (Ha), the ordered total-force
block / 2 (Ha/Bohr), the total stress × 13.605693122994 / 0.529177210903³
(eV/Å³, compression positive, xx yy zz xy xz yz). Each row keeps the quoted
QE lines.

## Check

Run `cpu` / `cuda` on the decks from the source root and compare:

```sh
build/pd_cpu regressions/pw/periodic-dispersion/qe/*.in > cpu.jsonl
python3 tools/qe_oracle/pin_periodic_dispersion.py check \
  regressions/pw/periodic-dispersion/pins.jsonl cpu.jsonl
```

Totals: 1e-5 Ha, 1e-4 Ha/Bohr per component, 2e-3 eV/Å³ per component.
D3-only differences: nonzero energy change, and 1e-7 Ha, 1e-6 Ha/Bohr,
2e-5 eV/Å³. The difference checks are what certify the D3 term: the totals
alone are dominated by the electronic part.

## QE derivative cross-check

`derivatives/` repeats `dense` off and bj-atm with the first H moved ±0.001 Å
in x (`xp`/`xm`) and with the shear x → x ± 0.001 y applied to positions and
cell (`sp`/`sm`). `pin_periodic_dispersion.py derivatives pins.jsonl`
differences the D3 correction (bj-atm minus off) and compares it with QE's
analytic D3 force and stress:

| Quantity | QE central difference | QE analytic |
| --- | ---: | ---: |
| first H Fx (Ha/Bohr) | 0.0029872054 | 0.0029884750 |
| σxy (eV/Å³) | 0.0016055105 | 0.0016031033 |

## Algorithm

QE tag `qe-7.6`: `PW/src/electrons.f90` (`dftd3_pbc_dispersion`),
`PW/src/forces.f90`, `PW/src/stress.f90` (`dftd3_pbc_gdisp`) and
`dft-d3/core.f90` `pbcncoord`, `getc6`, `get_dC6_dCNij`, `pbcedisp`,
`pbcthreebody`, `pbcgdisp`. Reference data: Grimme et al., JCP 132, 154104
(2010), shared with GPW in `core/dispersion/dftd3_tables.h` (QE
`dft-d3/pars.f90` carries the same records). Only elements with recorded
evidence (H, O) are accepted; other species and non-PBE functionals throw.

Cutoffs: 9000 Bohr² for pairs, 1600 Bohr² for coordination and every ATM
edge. CN uses `h = 1/(1+exp(-16(Rcov/r-1)))`; C6 is interpolated per basis
pair with `exp(-4|CN-CNref|²)` weights (nearest reference when they
underflow) and `C8/C6 = 3 q_i q_j`. PBE zero damping: s6 = 1, s8 = 0.722,
sr6 = 1.217, sr8 = 1, exponents 14/16. BJ: s6 = 1, s8 = 0.7875,
`a1 = 0.4289`, `a2 = 4.4407` Bohr. ATM: `s_r,3 = 4/3`, exponent 16, C9 the
negative geometric mean of the three C6.

Sites are wrapped and translations bounded by the ceiling of each cutoff
over the face heights. Each pair and each unordered pair of forward
neighbours represents one translation orbit, self images included, so no
symmetry weight is needed. With squared edges x, y, z, `P = xyz`,
`B = (y+z−x)(x+z−y)(x+y−z)`, `U = 1 + 3B/(8P)` and `A = U/P^{3/2}` (the
cosine law without inverse angles), E = C9 f A and

```
A_x = P^(-3/2) [3 (B_x − B/x)/(8P) − 3U/(2x)]
E_x = C9 f [A_x + (8/3) A (1−f)/x],    E_C6 = E/(2 C6).
```

The C6 chain is accumulated into λ = ∂E/∂CN; each coordination edge then
adds `−16 (λ_i+λ_j) Rcov h(1−h)/r³` to `p = 2 E_x`. A displacement d from
i to j adds +p d and −p d to the forces and −p d⊗d to the virial; the stress
is W/Ω. D3 does not enter the Kohn–Sham potential: the SCF is unchanged and
the term is added once to energy, forces and stress.

Host: OpenMP over the left site, per-thread sums merged in thread order.
CUDA: the same traversal in kernels on the solver stream, enqueued before the
SCF so its single copy back completes during the SCF.
