# Signed LSDA density under Methfessel–Paxton smearing: Γ H₃

Collinear LSDA (Slater + VWN5) with first-order Methfessel–Paxton smearing
on CPU and CUDA PW against QE 7.6 `pw.x`: total energy, the smearing term
−TS, every force component and all six stress components.

Files: `qe/<case>.in` + `qe/<case>.out` (three decks and QE outputs),
`pins.jsonl` (three pins), `case.h` + `cpu.cpp` / `cuda.cu` (the Atomiverse
case, public API only: `forces()` then `stress()` on one method). The H
pseudopotential is `regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth`
(CP2K `GTH_POTENTIALS` H GTH-PBE-q1, no projectors); Atomiverse uses the same
analytic row.

## Cases

Three H in a skew 4.2/4.0/3.8 Å cell, `ecutwfc/ecutrho = 6/24` Ry, Γ,
`nosym`, five bands per spin, three electrons, `starting_magnetization`
1/3 (moment 1, then free: one Fermi level for both spins),
`degauss = 0.04` Ry, `mixing_beta = 0.35`, `conv_thr = 1e-12`. MP
quasi-occupations are signed, so the minority spin density of this cell is
negative at grid points: the case exercises the empty-channel LSDA law.
`plus-xx` / `minus-xx` apply diag(1 ± 0.002, 1, 1) to every lattice vector
and site (Cartesian Å).

| Deck | `!` total energy (Ry) | −TS (Ry) | Fermi energy (eV) |
| --- | ---: | ---: | ---: |
| `reference` | −2.85589692 | 0.00366967 | −0.7666 |
| `plus-xx` | −2.85547363 | 0.00367993 | −0.7695 |
| `minus-xx` | −2.85632352 | 0.00365919 | −0.7637 |

## Oracle

Quantum ESPRESSO 7.6 `pw.x` (`/usr/local/bin/pw.x` in the autodev image),
one MPI rank, one thread, each deck run next to `H_GTH_PBE_q1.gth`. QE fills
both spectra with one chemical potential and signed MP weights
(`PW/src/weights.f90`, `efermig.f90`, `Modules/wgauss.f90`,
`Modules/w1gauss.f90`) and adds −TS to the energy.

| File | SHA-256 |
| --- | --- |
| `qe/reference.in` | `11b11418c1215e880f783a536d723e82c77497831c1142f8115be8d401cea81c` |
| `qe/reference.out` | `1a94bf96dd41263f39764a85ec03891eef1280e1665c5cf6d1d27dd01d025959` |
| `qe/plus-xx.in` | `37b1f86eed8660d0192577a9e665b58786504048ccfecd1c25291a97fadda6b3` |
| `qe/plus-xx.out` | `244947576e17540566647765a4ef4a08fe94de2c418791b34a65ea996d645f57` |
| `qe/minus-xx.in` | `e7448603168f749c0bd34552d89ae83f773cef40b1e6b7abd66e6b9d87d1d0c4` |
| `qe/minus-xx.out` | `d3373fd9d7eb315e3dc2a8333244a5bbf2caab26c8c525b6f44af64f93b8fb25` |
| `H_GTH_PBE_q1.gth` | `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916` |

`pins.jsonl` is, from the source root,

```sh
python3 -m tools.qe_oracle.pin_mp_density_boundary capture \
  --decks regressions/pw/mp-density-boundary/qe \
  --command "OMP_NUM_THREADS=1 pw.x -in <case>.in (one MPI rank; H_GTH_PBE_q1.gth next to the deck)" \
  --output regressions/pw/mp-density-boundary/pins.jsonl
```

on the archived outputs: final `!` energy / 2 (Ha), `smearing contrib.
(-TS)` / 2 (Ha), the ordered total-force block / 2 (Ha/Bohr) and the total
stress × 13.605693122994 / 0.529177210903³ (eV/Å³, compression positive, xx
yy zz xy xz yz). Each row keeps the quoted QE lines.

## Check

```sh
build/mp_cpu regressions/pw/mp-density-boundary/qe/*.in | grep "^{" > cpu.jsonl
python3 -m tools.qe_oracle.pin_mp_density_boundary check \
  regressions/pw/mp-density-boundary/pins.jsonl cpu.jsonl
```

Limits: 1e-5 Ha (energy and −TS), 1e-4 Ha/Bohr per force component,
2e-3 eV/Å³ per stress component.

## Algorithm

`electronic/vwn5_endpoint.h` (shared by `XCBuilder` on CPU and
`xc_lsda_spin_grid` on CUDA). With a ≥ 0 the majority and b ≤ 0 the
minority sample at a grid point, e = e_LSDA the Slater + VWN5 energy per
volume:

```
E  = e(a, 0) + b ∂_b e(a, 0)
v_b = ∂_b e(a, 0)
v_a = ∂_a e(a, 0) + b ∂_a ∂_b e(a, 0)
```

the linear continuation of one energy through the empty channel, with both
potentials its exact partials (at b = 0 the minority potential is the
one-sided limit, not zero). With u = √r_s, c(u, ζ) the VWN5 correlation per
electron, n = a + 10⁻¹⁵ (the VWN5 spin floor) and g = c − u c_u/6 − (1+ζ) c_ζ
the minority correlation potential, ∂_a ∂_b e = ∂g/∂a:

```
n ∂g/∂a = −u/6 [5 c_u/6 − u c_uu/6 − (1+ζ) c_uζ] − (1−ζ) [u c_uζ/6 + (1+ζ) c_ζζ]
```

(`VwnSpin::minority_slope`, with (1−ζ) f″(ζ) evaluated from cube roots so the
ζ → 1 limit stays finite). The vacuum test and the energy per particle use
max(ρ_σ, 0). The XC stress follows from the same point partials:
σ_xc = δ_ij Σ dV (a v_a + b v_b − E) / Ω. At Γ the closed-form stress tensor
admits MP1 for collinear LSDA (`qualifies_mp_tensor`): MP occupations are
stationary at fixed width, so no entropy virial enters.
On CUDA the frozen-functional tensor does not admit MP, so `stress()` uses
the device one-SCF strain-FD path (step 2e-3, signed spin densities through
the same point law); it meets the same limits.
