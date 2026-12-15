# H₃ LSDA × MP1 signed-density boundary

The historical failure is the **compressed** state of the `79f285c1e`
`tools/diagnostics/pw-spin-smear-stress` experiment, not its shell-control
probe. `main.cpp` there used `h = 0.002`; its archived `convergence/analysis.json`
records 29 sign changes at alpha point 7844 in the last 100 iterations and a
joint residual of 1.426e-8 to 7.992e-8. Neither changing mixing nor spending
1000 iterations cured the discontinuity.

## Independent oracle

The inputs apply `diag(1 ± 0.002,1,1)` to **every** lattice vector and atom in
Cartesian Å, preserving fractional coordinates. Each starts independently:
Γ, 6/24 Ry, five bands per spin, MP1 width 0.04 Ry, three electrons, initial
moment one, free magnetization, mixing 0.35, 250 iterations. The H GTH-PBE-q1
file is from `tools/qe_oracle/inputs/pw-spin-smear-stress`. Run in the specified
Tack image with one rank and one OMP/OpenBLAS thread, from `/src-copy`:

```sh
case_dir=$PWD/regressions/pw/mp-density-boundary
for state in reference plus-xx minus-xx; do
    work="$JOB/qe-$state"
    mkdir -p "$work"
    cp "$case_dir/$state/h3.in" "$case_dir/H_GTH_PBE_q1.gth" "$work/"
    (cd "$work" && /usr/local/bin/pw.x -in h3.in > qe.out) || exit 1
done
python3 "$case_dir/pin.py" --root "$JOB" --out "$JOB/qe-pins.json"
```

`qe-pins.json` contains hashes of the inputs and raw `qe.out` files. QE 7.6
(`9f93ddec427d2b9a45bb72d828c6d324f62fcabd`) uses `PW/src/weights.f90:weights`,
`efermig.f90:efermig` and `gweights.f90:gweights_only` for one chemical
potential across both spectra, with signed weights and the MP entropy term.
`sum_band.f90:sum_band_gamma` accumulates signed squared amplitudes.
`v_of_rho.f90:v_xc` uses `XClib/xc_wrapper_lda_lsda.f90:xc` and
`XClib/qe_drivers_lda_lsda.f90:xc_lsda` with bounded polarization, **not**
the continuation below. `PW/src/stress.f90:stress` includes the isotropic
LSDA contribution. Divide the final energy (already including −TS) and
forces by two; multiply stress by 13.605693122994 × 1.8897261245650618³,
in xx, yy, zz, xy, xz, yz order with no shear factor. Acceptance: 1e-5 Ha,
1e-4 Ha/Bohr on all nine components and 2e-3 eV/Å³ on all six components.

## Native point law

For majority `x > 0` and minority `y ≤ 0`, take `g(x)` to be the physical
Slater/VWN5 minority potential at `(x,0)`. Use

```text
E = f(x,0) + y g(x)       vx = fx(x,0) + y g′(x)       vy = g(x)
σxc = I Σ dV (x vx + y vy − E) / Ω
```

Spin exchange swaps the partials. Vacuum (positive-part sum below 1e-12)
returns zero. The interior and GGA are unchanged. The stress follows from
δρ = −ρ tr(δε) for both signed channels. The same point partials enter
the adjoint FFT and the signed band double counting.

For correlation per electron `c(u,z)`, `u = √rs`, minority exchange vanishes.
Retain the native VWN spin floor `b = 1e-15`, `n = x + b`, `z = (x−b)/n`.
Differentiate `g = c − u c_u/6 − (1+z)c_z` with `u′ = −u/(6n)` and
`z′ = (1−z)/n`. Thus

```text
n g′ = −u/6 [5 c_u/6 − u c_uu/6 − (1+z)c_uz]
       − (1−z) [u c_uz/6 + (1+z)c_zz].
```

Evaluate `(1−z)f″(z)` directly with cube roots so the `z=1` limit is finite.
Each VWN radial curvature differentiates terms `2/(u−a) − 2(u+B+a)/X`,
`X=u²+Bu+C`, for `a=0` and `a=x₀`. This costs constant extra arithmetic
only on endpoint lanes; no new grid, FFT, radial stencil or occupation solve.
The floor regularizes correlation potentials, not exchange or the physical
density multiplying the per-electron energy.

## Basis and controls

`main.cpp` reads each deck's Cartesian geometry. `basis` builds the reference
once, applies `setup_pw_problem_fixed_basis` to its `strain_reference()`, then
compares sorted integer triples, FFT dimensions and k weights with a separate
cutoff enumeration. The `.modes` files list the native density sphere then the
wave sphere; each block starts with count and three FFT dimensions, followed by
that many `(h,k,l)` rows in native order. The reference list defines the fixed
basis for both strains. The wave sets all match (103 modes), **not** the
density sets: 851 / 861 / 847 for reference / plus / minus. The native density
FFT is 16×14×14 and its LSDA quadrature 24×22×22. QE's Γ half-sphere reports
426 / 431 / 424 dense G-vectors on the separately prescribed 72³ grid.

For the independent full-SCF derivative use the same iteration loop, replacing
only the pre-loop setup call in the diagnostic build of `pw_solver.cpp`
(`-Dsetup_pw_problem=diagnostic_setup` on that translation unit only).
`MP_FIXED_REFERENCE` names the reference deck for those two extra SCFs.
Without it the shim delegates to normal setup. This control is distinct from
the native, independently enumerated E/F/σ comparisons and the production
stress epilogue. The numerical fallback must load the two spin
channels **before** XC prepares its channel-dependent FFT buffers.

The diagnostic executable links `atomiverse`, C++20, with GCC
`-fno-access-control` on `main.cpp` alone to call the same combined
`PW::evaluate_` used by the nested evaluator and read the actual loop residual.
No driver or solver options change for timing. The `scf` invocation records
only iteration statistics; `all` requests the complete E/F/σ calculation.
`diagnostics.py` summarizes the separate trace pass. `measure.py CASE_DIR BIN`
runs from the staged directory containing `diagnostics.json`; the timed build
has neither the setup redirection nor instrumentation. Every repetition uses
a new process and fresh QE scratch. No CTest entry runs this experiment.

## Stationary MP1 derivative

For actual Γ with initially populated UKS channels, use the converged LSDA
spin densities and a single `extract_final_bands` for both derivatives.
With `x = (μ − ε)/σ`, QE 7.6 `Modules/wgauss.f90:wgauss` and
`Modules/w1gauss.f90:w1gauss` give `f = erfc(−x)/2 + x exp(−x²)/(2√π)`
and `C = σ exp(−x²)(2x²−1)/(4√π)`. At fixed width, `dC = σ x df`, so
`Σ wk (ε df + dC) = μ dN = 0` across **both** spins. No extra entropy
virial enters `assemble_frozen_functional_virial`. Kinetic and projector
terms use signed `wk f`; the LSDA pressure uses the signed contraction
above. The remaining terms are local ionic, Hartree and ion-ion derivatives.
The H deck has no nonlocal projectors. Reuse the ion sum for forces.
For B spin orbitals, G wave modes and R quadrature points the kinetic
contraction costs O(BG) and the LSDA point sum O(R) after FFTs. All six
components share these passes instead of twelve strained NSCF evaluations.
This does not extend the MP1 admission to restricted LSDA, shifted points,
multi-k meshes or higher orders.

## 2026-12-13 CPU evidence

Tack/Lavas, image `molq-atomiverse-autodev` digest
`sha256:b8608178b8f0332f7e8284db0bc499031d0c14758fceeedce18873dbb1eeb020`,
one process (one rank), `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`
for both participants. The timings are medians of three independent paired
starts on the same allocation, including setup, SCF, forces and stress.
`measurements.jsonl` includes the individual wall times, native vectors and
maximum absolute component errors against fresh QE 7.6 runs.

| State | Iterations | Joint residual | ΔF (Ha) | max force error (Ha/Bohr) | max stress error (eV/Å³) | CPU / QE (s) | Comparison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| reference | 18 | 9.7833e-10 | 1.6925e-7 | 2.3090e-6 | 1.5582e-6 | 1.1314 / 5.3724 | 4.75x faster than QE |
| plus-xx | 18 | 9.4448e-10 | 1.8272e-7 | 2.3917e-6 | 1.5067e-6 | 1.1420 / 5.3206 | 4.66x faster than QE |
| minus-xx | 19 | 5.8071e-10 | 1.5553e-7 | 2.1834e-6 | 1.4495e-6 | 1.1425 / 5.4890 | 4.80x faster than QE |

`diagnostics.json` retains extrema (alpha min/max then beta min/max),
occupations per spin, chemical potential, −TS, electron and spin counts,
Ritz maxima, and sign changes over the last min(100, iterations) samples.
All corrected solves have maximum Ritz residual below 8.90e-11. At fixed
reference labels the two strained SCFs took 18 and 19 iterations. Their
`−[F(+)−F(−)]/(0.004 Ω₀)` is −0.0452796160 eV/Å³, versus reference σxx
−0.0452796988 eV/Å³. The independently enumerated derivative agrees here
despite unequal density lists; this is not a general cutoff-invariance claim.
This qualifies neither closed-form MP stress nor a device implementation.

The reference profile, separate from the timings, recorded 0.0556 s in SCF
XC, 0.0407 s in Hamiltonian FFTs, 1.495 s in Davidson and 1.320 s in the
derivative epilogue. These are overlapping instrumented intervals (including
per-FFT trace overhead in Davidson), not an additive wall-time breakdown.
The matched speed comparison is not a speedup attributed to XC alone.

Run directories under `/mdata/lijichen/molcrafts/.tack-autodev-runs/`:

- `mp-boundary-cpu-pins`, `c-232530ba-fc0`: succeeded, including `--mp-probe`.
- `mp-boundary-cpu-check`, `c-da1ff180-1ec`: failed the initial identical-shell
  assumption. The original clipped solve exhausted 250 steps at 1.485e-8.
- `mp-boundary-cpu-validate`, `c-714aa8cf-459`: failed after the converged
  SCFs exposed the numerical stress spin-buffer preparation error.
- `mp-boundary-cpu-gate`, `c-ebe42acd-8cd`: succeeded. The negative control
  disabled the tangent, failed the new endpoint unit, and exhausted 250 steps
  with 36 point-7844 sign changes in the final 100. After restoring production
  sources, the scoped Release rebuild and all 25 selected tests passed. Each
  run directory retains its `run.sh`, `job.json` and staged job logs.

## 2026-12-13 CUDA A100 comparison — speed gate failed

The CUDA point kernel uses the same `g′` above, swapping the endpoint into
the second channel. It stores `E / D` for `D = max(a,0) + max(b,0)` above
the vacuum cutoff. Only the energy reduction multiplies by `D`; the CUB
contraction uses the original `a va + b vb`. The LSDA frozen operator
subtracts the energy from that integral once per diagonal and sets shear
to zero. This does not change the full MP stress algorithm: it still uses
frozen-density strain differences, not a closed-form MP tensor.

The SCF quadrature uses two contiguous spin planes and setup-time batch-two
Z2D and D2Z plans. The inverse consumes disposable scatter storage; the
forward projection gathers with `1/nr`, the adjoint normalization. This
costs O(nr log nr) for the transforms and O(nr) for points and reductions,
with no new iteration allocations, host reads or waits in this stage.

Same image and fresh-process protocol as the CPU evidence, one rank and
one OMP/OpenBLAS/MKL thread for each participant. The job builds a copy of
`main.cpp` using CUDA `PW::standalone_` for combined E/F/σ. Each row gives
medians of three runs and CUDA absolute errors versus live QE 7.6, taking
the maximum over nine force and six stress components respectively.

| State | ΔF (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) | QE / CPU / CUDA (s) | CPU comparison | CUDA comparison |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| reference | 1.6614e-7 | 2.2982e-6 | 1.5586e-6 | 5.4926 / 1.2251 / 2.4781 | 4.48x faster than QE | 2.02x slower than CPU |
| plus-xx | 1.8019e-7 | 2.3803e-6 | 1.5072e-6 | 5.5162 / 1.2335 / 2.5445 | 4.47x faster than QE | 2.06x slower than CPU |
| minus-xx | 1.4662e-7 | 2.1655e-6 | 1.4495e-6 | 5.5916 / 1.2374 / 2.5105 | 4.52x faster than QE | 2.03x slower than CPU |

CUDA versus same-job CPU differences stayed below 9e-9 Ha, 1.84e-8 Ha/Bohr
and 1.39e-9 eV/Å³. The speed requirement remains open. The spin-smearing
loop in `src/cuda/planewave/pw_solver.cu` still solves each spectrum twice
and computes the shared chemical potential on the host. This point-law
change does not qualify device-only solver execution.

Under `/mdata/lijichen/molcrafts/.tack-autodev-runs/` both jobs ended in
`failed` on the CUDA speed check:

- `mp-boundary-cuda-gate`, `c-81e95b79-dce`: seven tests passed before batching.
- `mp-boundary-cuda-batch`, `c-3210dd2d-a38`: removing the majority correction
  failed point parity; the restored build passed all nine scoped tests.
  `run.sh` reproduces the comparison. The staged `negative.log` and
  `results.json` under `.molq/jobs/9dd9de207f6f4a03a99bb736a734653f/`
  retain the control, per-run times, native vectors and component errors.

## 2026-12-13 CPU analytic tensor rerun

Tack `c-93846cad-0e9` succeeded in
`/mdata/lijichen/molcrafts/.tack-autodev-runs/mp-boundary-cpu-r12`, run
`20d59c7785084eabbf95c9d78971ac89`. Same image, one rank and one thread
per library as above. `run.sh` and `probe.cmake` link the setup shim and
instrumented solver, Davidson and XC objects into `mp_trace` separately;
neither `atv_tests` nor timed `mp_boundary` links those objects. Disabling
LSDA admission failed the new positive unit and reproduced numerical σxx
−0.0452796988. Clipping the diagnostic XC exhausted 250 steps at 2.4811e-8
with 40 crossings at alpha 7844 in the last 100 steps. Restoring the tensor
and tangent passed 30 scoped tests and all five SCFs (18/18/19 native,
18/19 fixed, maximum Ritz residual 8.898e-11).

| State | Energy error (Ha) | Max force error (Ha/Bohr) | Max stress error (eV/Å³) | Median CPU / QE (s) | Comparison |
| --- | ---: | ---: | ---: | ---: | --- |
| reference | 1.6925e-7 | 2.3090e-6 | 1.4731e-6 | 0.4740 / 5.5937 | 11.80x faster than QE |
| plus-xx | 1.8272e-7 | 2.3917e-6 | 1.4749e-6 | 0.4753 / 5.5416 | 11.66x faster than QE |
| minus-xx | 1.5553e-7 | 2.1834e-6 | 1.2201e-6 | 0.4869 / 5.7729 | 11.86x faster than QE |

Analytic σxx −0.04527921054 versus fixed-basis −0.04527961601 eV/Å³.
`tensor/` holds fresh QE pins and hashes, diagnostic traces summarized by
state, and JSON lines with all native vectors, three paired fresh-process
times and both strain checks. No profiling was enabled (zero profile fields
are placeholders). No CUDA measurement in this rerun.

## A100 projected Γ matrix and signed final tensor

This qualification uses the default four PW stages and criterion, two
initially populated channels, Γ only, LSDA, MP order one, a local potential
without KB projectors, at most 128 wave modes, 16 bands per spin and eight
Pulay history entries. H₃ has 103 modes and five bands per spin. This is
not a change to the general Davidson path or a qualification of nonlocal,
multi-k, higher-order MP or response calculations.

For this small basis, replace the iterative `Hψ` applications in QE 7.6
`PW/src/h_psi.f90:h_psi` and `PW/src/c_bands.f90:c_bands` by a direct
diagonalization of the same discrete local operator. Let `b` fold a Miller
triple into the periodic FFT grid, x fastest. Precompute two indices per
pair of representative modes, looking up `b(G−G′)` and `b(G+G′)` in the
density-sphere scatter map; an absent bin contributes zero. `V` already
includes the forward `1/Q` projection from the XC grid. The orbital inverse
FFT is unnormalized, so the product followed by normalized forward FFT
has matrix `H(G,G′) = δ(G,G′) T(G) + V[b(G−G′)]`. This is a circular
convolution, not a continuum Fourier transform.

Choose the earlier of each ±G pair as representative. In columns
`(|G⟩+|−G⟩)/√2`, `−i(|G⟩−|−G⟩)/√2`, put `A = V[b(G−G′)]` and
`B = V[b(G+G′)]`. The real potential block is

```text
  Re(A+B)     Im(A−B)
 −Im(A+B)     Re(A−B)
```

Zero has just a cosine column, with an additional `1/√2` for each zero
index in this formula. Add the kinetic diagonal. Solve both FP64 symmetric
matrices with `cusolverDnXsyevBatched`, check each retained eigenvector's
physical residual against `1e−10 Ha`, rotate back to complex coefficients,
and retain both spin blocks for the final tensor. The one-step `GammaMp` unit applies
the production CPU FFT Hamiltonian to each returned column using independent
CPU Davidson eigenvalues; it also compares μ, signed occupations and −TS.

At Γ each reconstructed column obeys `Cσ(−G) = conj(Cσ(G))`, so its
unnormalized inverse transform is real. Scatter `Cα + i Cβ` per band:
linearity gives `z = ψα + i ψβ` after one complex inverse FFT. Accumulate
`Σ fα (Re z)² / Ω` and `Σ fβ (Im z)² / Ω` separately, not `|z|²`.
This halves the orbital grid from `2BR` to `BR` complex values and the
inverse batch from ten to five transforms on H₃, with `O(BG)` packing
work. The unit checks every projected mode of each spin against the direct
sum `Σₙ fσₙ Σ_{G−G′=K} Cσₙ(G) conj(Cσₙ(G′)) / Ω` on the skew −xx cell.

The forward projection also pairs the spins. Each thread reads all bands at
one point before overwriting that point in the first orbital grid with
`ρα + i ρβ`. These are the two real signed sums of QE 7.6
`PW/src/sum_band.f90:sum_band_gamma`. For the unnormalized forward FFT `Z`
on `R` points, Hermitian symmetry of each density gives
`ρα(K) = [Z(K) + conj(Z(−K))] / (2R)` and
`ρβ(K) = [Z(K) − conj(Z(−K))] / (2iR)`, including self-inverse bins.
One complex transform and one gather replace two real transforms and two
gathers. This costs `O(BR + R log R + Gρ)` work and two precomputed bin
indices per density mode, with no extra grid or plan. The unit checks the
convolution independently with CPU Davidson orbitals and CPU MP1 weights
as well as with the retained device columns and weights.

The Gaussian seed, safeguarded squared-count refinement and sign-bracket
fallback follow the CPU `find_fermi_level` convention corresponding to QE
`efermig` above. The orbital density is `Σ f |FFT⁻¹ C|² / Ω` per spin,
including negative tails. Convergence uses the undamped joint spin norm,
two warmup steps and the original tolerance. The device WHILE graph exits
after committing the accepted density or reaching the iteration limit. One unconditional graph
refresh at this density supplies the energy, both spin counts, signed
kinetic weights, orbital densities, forces and all six virial components.
No host eigenvalue, Gram matrix or residual is read during iteration.

For G modes, B bands per spin, R orbital points, Q XC points, D density
modes and history depth m, each active step costs
`O(G³ + BG² + BR log R + Q log Q + Dm + m³)`. Setup storage is
`O(G² + BG + BR + Q + Dm + m²)` plus vendor workspaces. The small-G
limit bounds the cubic cost. A100 graph capture rejected `DsyevjBatched`
even after warmup; `XsyevBatched` captured with zero host workspace.

Build `main.cpp` as in the CPU procedure, additionally defining `MP_CUDA`
for `mp_cuda` and `mp_fixed`. Only for `mp_fixed`, compile the CUDA PW
solver translation unit with `setup_pw_problem=diagnostic_setup`, then
restore production sources and relink `mp_cuda` and `mp_cpu`. Run
`python3 compare_cuda.py BUILD_DIR` from a fresh working directory (use
the absolute script path). The fixed-Miller ±xx energies use the reference
labels through `MP_FIXED_REFERENCE`, independently of the timed native
enumerations. Each of three fresh-process repetitions checks all components
against both live QE and the same-job CPU path. The timing includes process
startup, setup, SCF and the combined force/stress request.

Tack `c-9ee8529a-445` succeeded on 2026-12-13, directory
`/mdata/lijichen/molcrafts/.tack-autodev-runs/mp-boundary-cuda-port-r12`,
run `ac0104ae33d14458b3ff518bacdd4c11`. Same image as above, A100 sm_80,
one rank and one OMP/OpenBLAS/MKL thread. Clipping negative occupations
failed the parity unit. After restoration all 25 selected tests passed.
The reference maximum Ritz residual was 3.10e-15 Ha. The fixed-basis
derivative was −0.04527961601 versus analytic −0.04527921054 eV/Å³.
`tensor/cuda-measurements.jsonl` contains the paired vectors, QE hashes,
absolute errors and individual wall times, including the slowest sample.

| State | Iterations | CUDA error vs QE: Ha / Ha Bohr⁻¹ / eV Å⁻³ | Median QE / CPU / CUDA (s) | CPU | CUDA |
| --- | ---: | --- | --- | --- | --- |
| reference | 18 | 1.6925e-7 / 2.3090e-6 / 1.4731e-6 | 5.4516 / 0.5575 / 0.7849 | 9.78x faster than QE | 1.41x slower than CPU |
| plus-xx | 18 | 1.8272e-7 / 2.3917e-6 / 1.4749e-6 | 5.6399 / 0.5591 / 0.7826 | 10.09x faster than QE | 1.40x slower than CPU |
| minus-xx | 19 | 1.5553e-7 / 2.1834e-6 / 1.2201e-6 | 5.7728 / 0.5731 / 0.8227 | 10.07x faster than QE | 1.44x slower than CPU |

The energy, force and stress checks pass; the CUDA speed gate remains open.

## 2026-12-13 signed endpoint recheck

The shared XC source and its point tests now use the same HF-or-PW build
condition. The endpoint unit checks the linear energy and minority potential
against ordinary LSDA at zero minority density, then differentiates the
continued energy in the majority direction. This isolates the `y g′(x)` term
without changing the Hamiltonian, mixing or timing path. `measure.py` now
requires negative occupation tails in both channels and an occupation above
one in each corrected solve. It checks the fixed-basis derivative on every
reference repetition. Speed is reported separately from numerical acceptance.

Under `/mdata/lijichen/molcrafts/.tack-autodev-runs/`, `mp-boundary-cpu-impl-r13`
(`c-d3f4685d-180`, succeeded) passed 68 scoped units. One rank, one thread
each for OMP, OpenBLAS and MKL, same image and decks as above. `endpoint/`
contains fresh `qe-pins.json`, `diagnostics.json` and `measurements.jsonl`;
each timed sample retains both vectors, input and output hashes from QE,
and the maximum absolute error for each observable. Medians in seconds:

| State | CPU | QE 7.6 | Comparison |
| --- | ---: | ---: | --- |
| reference | 0.4702 | 5.5406 | 11.78x faster than QE |
| plus-xx | 0.4738 | 5.5069 | 11.62x faster than QE |
| minus-xx | 0.4937 | 5.7505 | 11.65x faster than QE |

The clipped compressed control exhausted 250 steps at 2.7222e-8 with 36
crossings at alpha point 7844 in the last 100 steps. Native and fixed solves
took 18/18/19 and 18/19 steps. Maximum Ritz residual 8.898e-11 Ha, joint
residual 9.784e-10. Fixed-basis σxx was −0.04527961601 versus analytic
−0.04527921054 eV/Å³. Across the nine paired starts the largest errors were
1.828e-7 Ha, 2.392e-6 Ha/Bohr and 1.475e-6 eV/Å³.

The paired A100 job `mp-boundary-paired-gate-r13` (`c-a9140d67-f4c`,
succeeded) built only `mp_cuda` with the setup redirection, saved it as
`mp_fixed`, then restored the solver before linking tests. Removing `y g′`
in the job copy failed the new unit by 0.0024634 Ha; after restoration all
72 scoped units passed. The same thread settings and three fresh starts per
deck gave the following medians. `endpoint/cuda-measurements.jsonl` records
each QE, CPU and CUDA vector and all three pairwise error summaries. Both
backends passed all component limits. CUDA still trails the same-job CPU.

| State | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.3670 / 0.5987 / 0.8382 | 8.96x faster than QE | 6.40x faster than QE | 1.40x slower than CPU |
| plus-xx | 5.5129 / 0.5841 / 0.7861 | 9.44x faster than QE | 7.01x faster than QE | 1.35x slower than CPU |
| minus-xx | 5.4797 / 0.5818 / 0.8404 | 9.42x faster than QE | 6.52x faster than QE | 1.44x slower than CPU |

Two earlier paired jobs failed in the harness: `mp-boundary-paired-impl-r13`
(`c-de2d8084-d8d`) linked tests with the diagnostic-only setup symbol;
`mp-boundary-paired-retry-r13` (`c-771bd9d4-f76`) omitted the standalone
GammaMp and DeviceDensity test targets. The successful job corrected both.

### Packed Γ spin orbitals (A100)

Tack `mp-boundary-cuda-port-r13` (`c-7fbe2182-30b`, succeeded) passed
`GammaMp.RetrieveMatchesCpuHamiltonianAndSharedSignedFilling` and all nine
paired starts in `compare_cuda.py`. Maximum CUDA errors against live QE 7.6
were 1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr across nine force components
and 1.475e−6 eV/Å³ across six stresses. Against CPU the respective maxima
were below 4.22e−15, 1.41e−13 and 1.18e−13 in the same units. Medians of
three fresh starts per deck, one rank and one OpenMP/BLAS thread:

| State | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.6881 / 0.5665 / 0.7375 | 10.04x faster than QE | 7.71x faster than QE | 1.30x slower than CPU |
| plus-xx | 5.4567 / 0.5670 / 0.7492 | 9.62x faster than QE | 7.28x faster than QE | 1.32x slower than CPU |
| minus-xx | 5.6447 / 0.5800 / 0.7308 | 9.73x faster than QE | 7.72x faster than QE | 1.26x slower than CPU |

### MP1 local-potential quadrature (A100, optimization round 1)

On the warm reference deck, host stage timers measured 82–83 ms for frozen
derivative setup, 104–105 ms for SCF including retrieval, and only 1.6–1.8 ms
for the unused Davidson solver constructor. The change targets setup, not SCF.
For the local contribution to QE `PW/src/stress.f90:stress`, retain the
`upflib/simpsn.f90:simpson` weights (including even-mesh corrections) used by
`NcPotentialData::integrate_radial`. Factor the CPU `nc_vloc_fourier_jet`
integrand once per species into samples
`Aᵢ = wᵢ rᵢ [rᵢ Vᵢ + Z erf(rᵢ)]`, where `wᵢ` includes the radial Jacobian.
For `g = |G|`, `xᵢ = g rᵢ`, `S = Z exp(−g²/4)` and `P = 4π/Ω`, reduce
both sums in one CUDA block per mode:

- `V(g) = P [Σ Aᵢ sinc(xᵢ) − S/g²]`.
- `V′(g) = P [Σ Aᵢ (cos(xᵢ) − sinc(xᵢ)) + S (1/2 + 2/g²)] / g`.

The second expression follows by differentiating the first at fixed volume.
Use the CPU zero-mode convention and Taylor series below `x = 0.01` to
avoid cancellation. For M radial points and N modes per species this moves
O(MN) integration work to the device with O(M) host preparation and upload.
The same value and slope arrays feed the force and stress contractions.

Tack `pw-mp-density-boundary-cpu-cuda-opt1-r13` (`c-941a862a-7a6`, succeeded)
passed eight scoped units and both `compare_cuda.py` runs, one rank and one
OpenMP/OpenBLAS/MKL thread. Maximum candidate errors against live QE 7.6:
1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr over nine force components and
1.475e−6 eV/Å³ over six stresses. The fixed-basis xx discrepancy was below
4.055e−7 eV/Å³. Whole-process medians of three starts, in seconds:

| State | CUDA before → after | CPU | QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- | --- |
| reference | 0.7921 → 0.7047 | 0.5844 | 5.5687 | 7.90x faster than QE | 1.21x slower than CPU |
| plus-xx | 0.7852 → 0.6791 | 0.5631 | 5.5586 | 8.18x faster than QE | 1.21x slower than CPU |
| minus-xx | 0.7619 → 0.7145 | 0.5820 | 5.6561 | 7.92x faster than QE | 1.23x slower than CPU |

### Standalone MP startup (A100, optimization round 2)

Warm reference starts spent 195–196 ms in CUDA backend setup, 49 ms in
`prepare_`, 104 ms in SCF and under 2 ms constructing `DeviceBandSolver`.
Start the unchanged host problem assembly on one worker while `cudaFree(nullptr)`
initializes the caller's current CUDA context. Join before component setup so
the critical path for these independent tasks is approximately `max(T_host,
T_context)` rather than their sum. This changes scheduling only: no SCF,
occupation, force or stress arithmetic changes.

Tack `pw-mp-density-boundary-cpu-cuda-opt2-r13` (`c-fe6003d8-666`, succeeded)
passed eight units and both `compare_cuda.py` runs with one MPI rank and one
OpenMP/OpenBLAS/MKL thread. Maximum CUDA errors against live QE 7.6 were
1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr across nine force components and
1.475e−6 eV/Å³ across six stresses. Fixed-basis xx differed by less than
4.055e−7 eV/Å³. Whole-process medians of three warm starts in seconds:

| State | CUDA before → after | CPU | QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- | --- |
| reference | 0.6768 → 0.6177 | 0.5695 | 5.4707 | 8.86x faster than QE | 1.08x slower than CPU |
| plus-xx | 0.6745 → 0.6211 | 0.5673 | 5.4685 | 8.80x faster than QE | 1.09x slower than CPU |
| minus-xx | 0.6859 → 0.6397 | 0.5802 | 5.6254 | 8.79x faster than QE | 1.10x slower than CPU |

### Incremental spin Pulay matrix (A100, optimization round 3)

The warm reference profile measured 105 ms in SCF including retrieval.
Only 18 of 250 scheduled steps needed a density update, but the mixer
still formed the full complex Gram matrix and solved for weights on each
remaining step. The CUDA MP path now checks the device stop flag before
the Gram update, coefficient solve and combination.

For the concatenated unmixed spin residual `F = ρout − ρin`, only the
newest history slot `s` changes. One CUB block per live slot `j` computes
`Bⱼₛ = Bₛⱼ = Σᵢ (Re Fⱼᵢ Re Fₛᵢ + Im Fⱼᵢ Im Fₛᵢ)` in FP64. Other entries
remain valid across ring wrap. This is exactly the real part of `FᴴF`
used by the CPU Pulay solve; `√Bₛₛ` gives the undamped joint norm without
another reduction. Work falls from `O(Dm²)` to `O(Dm)` with the same
storage. This changes the summation tree, not the stopping tolerance,
signed filling, or final energy, force and stress formulas.

Tack `pw-mp-density-boundary-cpu-cuda-opt3-r13` (`c-620d0170-e41`, succeeded)
passed eight units and all three live QE comparisons. CUDA best times
improved on every deck (reference 0.6340 → 0.5648 s, plus-xx 0.6937 →
0.5344 s, minus-xx 0.6319 → 0.5687 s), but medians were noisy: 0.6662 →
0.6798 s, 1.1753 → 0.5843 s and 0.6588 → 0.5777 s respectively.

The unchanged repeat `pw-mp-density-boundary-cpu-cuda-opt3-repeat-r13`
(`c-1a239089-259`, succeeded) passed the same eight tests, pin, live QE 7.6,
CPU parity and fixed-basis checks. Both jobs used one rank and one thread
each for OpenMP, OpenBLAS and MKL. Maximum CUDA errors were below 1.828e−7 Ha
including −TS, 2.392e−6 Ha/Bohr across nine forces and 1.475e−6 eV/Å³
across six stresses. Whole-observable medians of three warm starts in seconds:

| State | CUDA before → after | CPU | QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- | --- |
| reference | 0.7059 → 0.5867 | 0.5690 | 5.4323 | 9.26x faster than QE | 1.03x slower than CPU |
| plus-xx | 0.6654 → 0.6208 | 0.5749 | 5.3553 | 8.63x faster than QE | 1.08x slower than CPU |
| minus-xx | 0.7628 → 0.6199 | 0.5822 | 5.4721 | 8.83x faster than QE | 1.06x slower than CPU |

Reference best of three was 0.6997 → 0.5548 s. The CUDA median target
against CPU remains open.

### Direct Γ resource reuse and spin history (A100, continuation)

QE 7.6 `PW/src/c_bands.f90:c_bands` dispatches the iterative Γ solve to
`KS_Solvers/Davidson/regterg.f90:regterg`. The bounded local MP1 path here
already diagonalizes both real Hamiltonians and refreshes the accepted
orbitals once. It now selects that path before allocating Davidson scratch.
The derivative workspace consumes the resulting coefficients, signed weights
and two orbital densities on their producer stream. Other paths still prepare
Davidson, including a force fallback if needed. The workspace borrows the
density object's base and padded XC FFT plans: the same geometry and stream
are used sequentially, and density outlives the derivative workspace. No
projector columns means no derivative BLAS handle. The direct path also
omits the real and half-complex grids used to reconstruct Davidson density.

For each reciprocal mode, append both `ρᵢσ` and `Fᵢσ = ρoutᵢσ − ρᵢσ`
directly to the joint history ring. After the unchanged Gram reduction and
Pulay solve, one thread per mode snapshots the old densities and publishes
`ρ′σ = Σⱼ cⱼ (ρⱼσ + β Fⱼσ)` and `ρ′ = ρ′↑ + ρ′↓`. For a single history
entry `c₀ = 1`. This removes seven device copies per scheduled step and
combines two channel commits and the charge sum into one launch. Both
history insertion and publication read the device stop flag. Work remains
linear in the number of modes for fixed depth. The test compares both spin
channels and the sum to a damped zero-output update followed by a stopped
step. The independent orbital convolution uses Miller differences modulo
each FFT dimension, including the zero mode, as required for a sampled grid.

The resource-only intermediate job `mp-boundary-cuda-impl-a2`
(`c-5e107366-af1`, succeeded) passed 47 units, the clipped negative control,
fixed-basis checks and all three live QE comparisons. CUDA was 1.02x slower
than CPU on reference, 1.05x faster than CPU on plus-xx and 1.02x faster
than CPU on minus-xx. The CPU solver and all three QE decks are unchanged.

Tack `mp-boundary-cuda-fused-a2` (`c-11deb2cc-8aa`, succeeded) passed 53
scoped tests. Replacing the charge sum with a difference in a separate
negative-control build failed the new stop test. The clipped CPU control
failed to converge at 250 iterations with 36 late crossings at point 7844.
All five signed CPU solves had maximum Ritz residual below 8.90e−11 Ha.
Fixed-reference xx was −0.0452796160073 on CPU and −0.0452796160067 on
CUDA, versus analytic CPU −0.0452792105381 eV/Å³. Across both backends and
all repetitions the largest differences from live QE 7.6 were below
1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr across nine force components
and 1.475e−6 eV/Å³ across six stress components. See `tensor/fused-qe-pins.json`,
`tensor/fused-diagnostics.json` and `tensor/fused-measurements.jsonl` for
the hashes, diagnostics, full vectors, errors and individual times.

Whole-process medians in seconds, three fresh processes per deck, one MPI
rank and one thread each for OpenMP, OpenBLAS and MKL:

| State | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.5124 / 0.5593 / 0.5891 | 9.86x faster than QE | 9.36x faster than QE | 1.05x slower than CPU |
| plus-xx | 5.4604 / 0.5554 / 0.6369 | 9.83x faster than QE | 8.57x faster than QE | 1.15x slower than CPU |
| minus-xx | 5.6220 / 0.5705 / 0.5498 | 9.85x faster than QE | 10.23x faster than QE | 1.04x faster than CPU |

The CUDA speed gate remains open on reference and plus-xx. In a separate
instrumented reference process (second sample), host intervals were 187 ms
for context and host preparation, 15 ms for density, 63 ms for Γ setup,
3 ms for derivative setup and 34 ms for SCF including retrieval. These
intervals exclude process loading and exit and are not acceptance timings.

### Paired forward projection (A100)

Tack `mp-boundary-cuda-project-retry-a2` (`c-3f3e987f-ba3`, succeeded)
passed five tests and the fixed-basis check. Reversing the imaginary part
of the β projection in a separate build failed the Γ test as intended.
Across all nine samples, maximum CUDA differences from live QE 7.6 were
below 1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr across nine forces and
1.475e−6 eV/Å³ across six stresses. Corresponding CPU–CUDA differences
were below 3.56e−15, 1.42e−13 and 1.18e−13 in the same units.
Whole-process medians of three fresh starts, one MPI rank and one thread
each for OpenMP, OpenBLAS and MKL:

| State | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.4024 / 0.6801 / 0.5813 | 7.94x faster than QE | 9.29x faster than QE | 1.17x faster than CPU |
| plus-xx | 5.3857 / 0.5734 / 0.6032 | 9.39x faster than QE | 8.93x faster than QE | 1.05x slower than CPU |
| minus-xx | 5.4365 / 0.5854 / 0.6138 | 9.29x faster than QE | 8.86x faster than QE | 1.05x slower than CPU |

The first job `mp-boundary-cuda-project-a2` (`c-73d8d41b-1cb`, failed)
passed production tests and comparisons but linked the negative control
against the diagnostic solver. The retry restored the production solver
before that rebuild. In the first job CUDA was 1.14x slower than CPU on
reference, 1.07x slower than CPU on plus-xx and 1.15x slower than CPU on
minus-xx. A consistent CUDA advantage over CPU remains unverified.

### Warp reduction for the common chemical potential (A100)

The second lazy-loading reference process in Tack `c-545c5679-a80`
(`mp-boundary-cuda-profile-a1r`, succeeded) took 545 ms overall. CUDA
context creation took 231 ms and the remaining wait for host preparation
was under 1 ms. Density setup took 7 ms. Of 50 ms for Γ setup, cuSOLVER
creation and workspace sizing took 0.93 ms, orbital FFT planning 0.65 ms,
capture including first library calls 45.73 ms and instantiation of the
unconditional graph 0.74 ms. SCF and retrieval took 32 ms. The eager-loading
process took 1585 ms overall, including 742 ms for density setup. These
instrumented runs include loader diagnostics and are separate from the
acceptance measurements. The production path leaves module loading to CUDA
and retains the density resources used by fallback paths.

QE 7.6 `PW/src/efermig.f90` uses a common root for both spins.
For B retained bands per spin, lane i holds level εᵢ for i < 2B and
contributes zero otherwise. With aᵢ = (εᵢ − μ)/σ and
kᵢ = exp(−aᵢ²)/√π, the warp reduces

```text
r   = Σ [erfc(aᵢ)/2 − aᵢ kᵢ/2] − N
r′  = Σ (3/2 − aᵢ²) kᵢ/σ
r″  = Σ aᵢ (5 − 2 aᵢ²) kᵢ/σ².
```

The Gaussian seed omits the MP term. All lanes receive the same FP64 sums,
so they follow the same safeguarded Newton steps on r² and the same fallback
bisection. This evaluates the signed weights of QE `PW/src/gweights.f90`
and `Modules/wgauss.f90` with O(B) work per trial and a five-stage reduction
for at most 32 levels. The final count, moment, band energy and entropy
retain their serial order and the count check remains 1e−10 electrons.
The unit checks the ten-level deck and a 32-level spectrum at σ = 0.25 Ha
against the CPU Hamiltonian, Davidson eigenvalues and signed filling.

Tack `c-5c2d1615-b9d` (`mp-boundary-cuda-implement-a1r`, succeeded)
passed 59 scoped tests. Excluding lane 31 in a separate build triggered the
electron-count check. The clipped compressed control exhausted 250 steps
with 36 late sign crossings at point 7844. All five signed CPU solves had
maximum Ritz residual below 8.90e−11 Ha. Both strains preserved the wave
sphere and changed the density sphere. The fixed-basis xx derivatives were
−0.0452796160071 on CPU and −0.0452796160065 on CUDA, compared with the
analytic reference −0.0452792105381 eV/Å³.

Across all nine samples, maximum absolute differences from live QE 7.6 for
either backend were below 1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr
over nine forces and 1.475e−6 eV/Å³ over six stresses. CPU–CUDA differences
were below 3.56e−15, 1.43e−13 and 1.18e−13 in the same units.
See `tensor/warp-qe-pins.json`, `tensor/warp-diagnostics.json` and
`tensor/warp-measurements.jsonl` for the hashes, diagnostics, full vectors
and individual samples.

Whole-process medians in seconds for three fresh processes per deck, one MPI
rank and one thread each for OpenMP, OpenBLAS and MKL follow.

| State | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.5547 / 0.5608 / 0.5190 | 9.91x faster than QE | 10.70x faster than QE | 1.08x faster than CPU |
| plus-xx | 5.5794 / 0.5601 / 0.5335 | 9.96x faster than QE | 10.46x faster than QE | 1.05x faster than CPU |
| minus-xx | 5.5951 / 0.5755 / 0.5371 | 9.72x faster than QE | 10.42x faster than QE | 1.07x faster than CPU |

CUDA remains below the target of 2.00x faster than CPU on every deck.

### Device-controlled Γ MP1 iteration

The default bounded solver launches one CUDA WHILE graph. At zero-based
step t the first child evaluates the two Hamiltonians, shared chemical
potential and signed orbital densities. The mixer writes the concatenated
input and residual to slot `t mod d` for history depth d. The active length
is `m = min(t + 1, d)` and the oldest slot is `(t + 1 − m) mod d`.
Only m blocks contribute to the newest Gram row. For m = 1 the coefficient
is exactly one. Otherwise the same bordered solve and oldest-first sum as
the CPU mixer give the next input. Thus ring wrap does not change the
ordering or the undamped norm used by the CPU convergence check.

After the commit the device increments the completed step count and
continues only while there is no error, the count is below the caller's
limit (250 here), and convergence has not been reached. The first eligible
stop is step three. The unconditional child runs once more outside the loop
to refresh orbitals at the accepted density without advancing the ring.
This keeps the active-step cost above and reduces host iteration launches
from O(limit) to O(1). The one-step unit compares the committed spin modes
with the linear mix of the initial density and the independent CPU Davidson
convolution, including after the refresh.

Tack A100 job `c-16bdbfcb-263` (`pw-mp-density-boundary-cuda-port-a16`,
succeeded) passed eight scoped units. Changing the loop bound from `<` to
`<=` in a separate build made the one-step unit report two iterations and
a wrong mixed density. In five instrumented reference processes per graph,
median Γ setup took 48.65 ms for WHILE and 49.45 ms for the IF graph at
`d37d3b1ff`. SCF through retrieval took 20.45 ms and 28.59 ms respectively.
WHILE was 1.40x faster than IF for that interval.

Both backends converged in 18, 18 and 19 steps respectively. Across nine
fresh-process comparisons, maximum absolute CUDA errors against live QE 7.6
were below 1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr over nine force
components and 1.475e−6 eV/Å³ over six stresses. Against CPU the respective
bounds were 3.56e−15, 1.43e−13 and 1.18e−13. The fixed-basis CUDA xx
derivative was −0.0452796160065 eV/Å³.

Whole-process medians in seconds for three production runs per cell used
one MPI rank and one thread each for OpenMP, OpenBLAS and MKL.

| Cell | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.3746 / 0.5652 / 0.5691 | 9.51x faster than QE | 9.44x faster than QE | 1.01x slower than CPU |
| plus-xx | 5.3655 / 0.5702 / 0.6332 | 9.41x faster than QE | 8.47x faster than QE | 1.11x slower than CPU |
| minus-xx | 5.4918 / 0.5858 / 0.5479 | 9.37x faster than QE | 10.02x faster than QE | 1.07x faster than CPU |

The whole-process target of 2.00x faster than CPU remains open on all cells.

### CUDA FFT plans and shared Γ workspace

The padded XC grid transforms real spin densities and potentials. Its
Hermitian half spectrum has (⌊Nx/2⌋ + 1) Ny Nz entries. Only D2Z and Z2D
plans are needed there, including for the real gradient and flux fields.
The base grid still has a Z2Z plan for paired spin projection. The separate
batched inverse Z2Z plan transforms the packed orbital pair ψα + iψβ. As
in QE 7.6 `PW/src/sum_band.f90` (`sum_band_gamma`), the two real orbitals
contribute separately weighted squares. Neither the signed weights nor
the O(B N log N) orbital transform work changes for B bands and N points.

Both the WHILE body and the final refresh order the batched real symmetric
solve, Ritz check, orbital packing and inverse FFT on one stream. The
eigenvectors and orbital grid remain separate from scratch. If cuSOLVER
requests S bytes and cuFFT requests F bytes, one device allocation of
max(S, F, 1) bytes suffices because packing consumes the solved vectors
before the FFT begins. Both graph executables and the plan are destroyed
before the allocation is freed. No allocation or host decision enters SCF.

Tack A100 job `c-f0e76092-c74` passed 61 scoped tests. The reference,
expanded and compressed cells converged in 18, 18 and 19 iterations.
Clipping the compressed density exhausted 250 iterations with 35 late
alpha sign crossings at point 7844. The five signed CPU solves had Ritz
residuals below 8.90e−11 Ha. The fixed-basis xx derivatives were
−0.0452796160072 on CPU and −0.0452796160067 eV/Å³ on CUDA.

Across all nine samples, errors against live QE 7.6 on either backend
were below 1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr across nine forces
and 1.475e−6 eV/Å³ across six stresses. CUDA differences from CPU were
below 4.89e−15, 1.42e−13 and 1.18e−13 in the same units. The files
`tensor/workspace-qe-pins.json`, `tensor/workspace-diagnostics.json`
and `tensor/workspace-measurements.jsonl` record the input and output
hashes, controls, component values and individual timings.

Whole-process medians in seconds use three independent launches per cell,
one MPI rank and one thread each for OpenMP, OpenBLAS and MKL.

| Cell | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.6213 / 0.5503 / 0.5096 | 10.22x faster than QE | 11.03x faster than QE | 1.08x faster than CPU |
| plus-xx | 5.5376 / 0.5591 / 0.5222 | 9.90x faster than QE | 10.60x faster than QE | 1.07x faster than CPU |
| minus-xx | 5.6208 / 0.5751 / 0.5368 | 9.77x faster than QE | 10.47x faster than QE | 1.07x faster than CPU |

CUDA remains below the target of 2.00x faster than CPU on all three cells.

In three separate instrumented reference launches with lazy CUDA module
loading, median context initialization took 199.11 ms. Host preparation
overlapped it and the join took 0.34 ms. Density setup took 6.57 ms,
cuSOLVER setup and workspace sizing 0.79 ms, orbital FFT setup including
scratch allocation 0.94 ms, graph capture 42.49 ms and SCF through
retrieval 20.66 ms. The two graph instantiations each took under 0.73 ms.
Wall time was 486 ms at the median. About 200 ms fell outside the measured
stages, including process teardown. The loader reported about 2.76 million
cycles at startup. These intervals include instrumentation and do not
replace the production timings above.

On this grid S was 2,824,096 bytes and F was zero, so workspace sharing
saved no bytes here. Eliminating FFT setup alone cannot close the measured
gap. A separate negative build made both complex calls on a real-only
plan silently return. The FFT round-trip unit caught both missing errors.

### Joint Γ Hamiltonian assembly

For the local action in QE 7.6 `PW/src/h_psi.f90` (`h_psi`), the
bounded Γ solver uses the real block above. Each CUDA thread owns one
(row, column) pair in both column-major matrices. For each of the two
mapped bins q it computes

```text
U(q) = Vloc(q) + VH(q)
Vσ(q) = U(q) + Vxc,σ(q)
```

A missing bin contributes zero to both channels. The real block selects
the same component, sign and zero-mode normalization for each spin.
The kinetic diagonal is shared. Each thread writes both the solver input
and the preserved Ritz matrix before cuSOLVER overwrites the input.
For M orbital modes this takes O(M²) work and one kernel launch per
Hamiltonian pair. It removes two full potential passes, the intermediate
potential reads and a copy of 2M² doubles. Repeated bins now require
repeated additions. The same kernel runs in the WHILE body and refresh.

The one-step CPU comparison uses both (2,1) and (1,2) initial electron
splits on the compressed cell, so either channel can carry the majority.

Tack A100 job `c-1441b1f6-5b5` passed the Γ unit in 0.91 s. Replacing
the beta matrix with the alpha matrix in a separate build made the unit
fail on the chemical potential. Across nine comparisons with live QE 7.6,
maximum CUDA differences were below 1.828e−7 Ha including −TS,
2.392e−6 Ha/Bohr across nine force components and 1.475e−6 eV/Å³
across six stresses. Differences from CPU were below 4.89e−15,
1.43e−13 and 1.18e−13 respectively in the same units.

Whole-process medians in seconds used three launches per cell, one MPI
rank and one thread each for OpenMP, OpenBLAS and MKL. The first reference
CUDA launch took 2.885 s and is included in the three samples.

| Cell | QE / CPU / CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- | --- |
| reference | 5.4672 / 0.5563 / 0.5161 | 9.83x faster than QE | 10.59x faster than QE | 1.08x faster than CPU |
| plus-xx | 5.5083 / 0.5603 / 0.5261 | 9.83x faster than QE | 10.47x faster than QE | 1.06x faster than CPU |
| minus-xx | 5.7221 / 0.5736 / 0.5196 | 9.98x faster than QE | 11.01x faster than QE | 1.10x faster than CPU |

All three cells remain below the target of 2.00x faster than CPU.

### Low-band Γ eigensolve on A100

In Tack job `c-4a5e8bcc-276`, warm reference processes with default or
lazy module loading took 65–67 ms to enter main, 189–199 ms to create the
CUDA context and 137–146 ms to exit. Host preparation overlapped context
creation and the join took under 0.03 ms. Solver setup took under 0.7 ms,
but capturing the first batched eigensolve took 43–45 ms. Both graph
instantiations together took under 0.8 ms. Eager loading raised wall time
to 1.442 s from 0.480–0.489 s. The loader reported about 2.75 million
startup cycles. These instrumented intervals do not measure the production
speedup. In particular, context creation and exit alone exceeded half
the CPU time on this deck.

QE 7.6 dispatches Γ Davidson from `PW/src/c_bands.f90:c_bands` to
`KS_Solvers/Davidson/regterg.f90:regterg`. For the same real Γ Hamiltonian
described above, one CUDA block per spin now solves for the lowest b bands
of the n by n matrix when b ≤ 8, 2b ≤ n and the matrix fits in shared
memory. Other shapes retain batched cuSOLVER. In both cases the original
matrix remains available for the same Ritz and normalization checks.

Each unit Householder vector v gives w = 2(Hv − v(vᵀHv)) and the update
H ← H − vwᵀ − wvᵀ. These orthogonal similarities yield a tridiagonal
matrix T with diagonal d and off-diagonal e. Start with the symmetric
interval bounded by max(1, ‖T‖∞). For each requested eigenvalue a half warp
tests 15 interior shifts s in parallel. The number of negative pivots
p₁ = d₁ − s, pᵢ = dᵢ − s − eᵢ₋₁²/pᵢ₋₁ counts eigenvalues below s by
inertia, with tiny pivots taken negative at a tie. Sixteen subdivisions
by a factor of 16 give 64 bits of interval refinement before rounding.
Two shifted inverse iterations with protected pivots and Gram–Schmidt
orthogonalization recover the retained columns. Applying the saved
reflectors in reverse maps these columns back to H. Work is O(n³) for
reduction, O(bn) for fixed-depth searches, O(b²n) for orthogonalization
and O(bn²) for back-transformation. Storage is O(n²). The SCF loop stays
on device and the signed occupations and derivative formulas are unchanged.

Tack job `c-5415dd2f-47f` passed all 13 scoped units, including five-band
solves with either majority spin and the 16-band cuSOLVER path. Best of
three warm, fresh processes per cell in seconds, including startup and
exit, with one MPI rank and one thread each for OpenMP, OpenBLAS and MKL:

| Cell | CUDA before | CUDA after | CPU | QE 7.6 | CUDA vs CPU | CUDA vs QE |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| reference | 0.500197 | 0.410284 | 0.551799 | 5.326592 | 1.34x faster than CPU | 12.98x faster than QE |
| plus-xx | 0.519172 | 0.402930 | 0.553297 | 5.324809 | 1.37x faster than CPU | 13.22x faster than QE |
| minus-xx | 0.524583 | 0.434814 | 0.566403 | 5.382898 | 1.30x faster than CPU | 12.38x faster than QE |

Both backends converged in 18, 18 and 19 iterations. Across nine comparisons
the maximum CUDA errors against live QE were below 1.828e−7 Ha including
−TS, 2.392e−6 Ha/Bohr over all nine force components and 1.475e−6 eV/Å³
over all six stresses. Against CPU the bounds were 5.78e−15, 1.42e−13 and
1.18e−13 respectively. The fixed-basis CUDA xx derivative was
−0.04527961600664 eV/Å³. The target of 2.00x faster than CPU remains open.

### Loading dense CUDA libraries on demand

On A100, Tack profile `c-9288b292-6c7` measured 72–82 ms before main
in warm fresh processes. A context-only executable took 1–2 ms to reach
main, 57–58 ms with cuBLAS preloaded and 65–66 ms with cuSOLVER and its
dependencies. Context creation and exit dominated even without those
libraries (355–371 ms total for the context-only process). Host preparation
already overlapped initialization, with a join under 0.03 ms. The two graph
instantiations together took under 0.3 ms. Eager loading took 1.356 s,
while default and lazy loading took 0.439–0.526 s after warmup.

The low-band graph calls neither dense library. On Linux, PW resolves
their versioned entry points once at first handle setup. Other band counts,
Davidson, host-driven mixing and nonlocal derivatives retain their vendor
calls. The device mixer retains its spin buffers and rejects host mixing.
The linker still found references from unrelated SCF stages in jobs
`c-f8ff18be-091` and `c-c60d82c6-92c`. Compiling those self-contained
stages without relocatable device code lets the static linker omit their
objects when unused. The final executable had no startup dependency on
cuBLAS, cuBLASLt, cuSOLVER or cuSPARSE. No equations, FFTs, graph nodes
or convergence criteria changed.

Tack job `c-92c83338-e12` passed the 13 selected tests and a second,
overlapping selection of 62 density, solver and virial tests. Best of three
warm fresh processes, including startup and exit, with one MPI rank and one
thread each for OpenMP, OpenBLAS and MKL, in seconds:

| Cell | CUDA before | CUDA after | CPU after | QE 7.6 | CUDA vs CPU | CUDA vs QE |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| reference | 0.490648 | 0.402286 | 0.471146 | 5.360263 | 1.17x faster than CPU | 13.32x faster than QE |
| plus-xx | 0.532796 | 0.397938 | 0.474483 | 5.316828 | 1.19x faster than CPU | 13.36x faster than QE |
| minus-xx | 0.509215 | 0.430212 | 0.484768 | 5.426993 | 1.13x faster than CPU | 12.61x faster than QE |

The CPU executable also benefited from the link change (0.583613 s before
on the reference cell). The target of 2.00x faster than CPU remains open.
Across nine live comparisons, maximum CUDA differences were below
1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr over all nine force components
and 1.475e−6 eV/Å³ over all six stresses. Against CPU the corresponding
bounds were 5.78e−15, 1.42e−13 and 1.18e−13. Both backends converged in
18, 18 and 19 iterations.

### Compact Γ potential lookup on A100

QE 7.6 uses a real Γ basis in
`KS_Solvers/Davidson/regterg.f90:regterg`. In the CUDA direct solver,
let r(i) be the lower of the two column indices for Gᵢ and −Gᵢ. For each
ordered pair of representatives a and b, store the two density indices

    D[a,b] = (bin(Gₐ − Gᵦ), bin(Gₐ + Gᵦ)).

Cosine and sine columns fetch the same D[r(i),r(j)]. Their signs and
real or imaginary parts still follow the original column ordering. The
zero mode maps to itself and keeps its normalization. With n columns and
p distinct representatives, setup takes O(n + p²) work and transfers p²
index pairs instead of n². For a sphere with only zero self-conjugate,
p = (n + 1)/2. Both spin Hamiltonians still have n² entries each.
The partial solver reads the original matrix and writes its own reflectors,
so assembly omits 2n² duplicate double stores per solve. The destructive
cuSOLVER path still gets a full input copy for independent Ritz checks.

The unit permutes only the GPU input into reverse order, then restores
the returned coefficients to CPU order before applying the CPU FFT
Hamiltonian. This exchanges every nonzero representative while preserving
the physical problem and checks both signed density projections.

Tack job `c-28f0763c-a07` passed 47 scoped tests. In control job
`c-a2b981c5-892`, substituting the opposite representative for the left
index only on reversed input failed the Γ unit. Restoring the lookup
passed it. Live QE 7.6 reproduced all three archived pins exactly.
Both backends converged in 18, 18 and 19 iterations. Maximum errors
against QE for either backend were below 1.828e−7 Ha including −TS,
2.392e−6 Ha/Bohr over nine forces and 1.475e−6 eV/Å³ over six stresses.
CUDA differed from CPU by less than 5.56e−15 Ha, 1.43e−13 Ha/Bohr and
1.19e−13 eV/Å³ respectively. The fixed-basis CUDA xx derivative was
−0.04527961600669 eV/Å³.

Fresh-process seconds on A100, one MPI rank and one thread each for
OpenMP, OpenBLAS and MKL. Each row lists three samples in execution order.
Speed comparisons use the medians. The full records are in
`mp-boundary-cuda-pairs-a3/.molq/jobs/2faeb15b080d4ad5b479fa4d9891b049/measurements.jsonl`
under the Tack run root.

| Cell | CPU | CUDA | QE 7.6 |
| --- | --- | --- | --- |
| reference | 0.472674, 0.484886, 0.473681 | 0.339809, 0.365178, 0.358361 | 5.631247, 5.572881, 5.478348 |
| plus-xx | 0.475722, 0.474815, 0.474798 | 0.359297, 0.338229, 0.365944 | 5.440859, 5.620680, 5.457086 |
| minus-xx | 0.491038, 0.488275, 0.524472 | 0.351325, 0.364608, 0.350897 | 5.594695, 5.544920, 5.571048 |

| Cell | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | --- | --- | --- |
| reference | 11.77x faster than QE | 15.55x faster than QE | 1.32x faster than CPU |
| plus-xx | 11.49x faster than QE | 15.19x faster than QE | 1.32x faster than CPU |
| minus-xx | 11.35x faster than QE | 15.86x faster than QE | 1.40x faster than CPU |

The target of 2.00x faster than CPU remains open. In separate instrumented
job `c-36e16b69-91a`, two warm fresh reference processes with lazy loading
spent 9.7–10.3 ms entering main, 183–189 ms creating the context, 0.022 ms
joining host preparation, 4.5 ms preparing density, 0.083 ms preparing mode
tables, 0.40 ms planning the orbital FFT and less than 1 ms capturing and
instantiating graphs. The conditional loop spent 16.3 ms in active steps
with no stopped replays. Refresh and retrieval took 1 ms, final derivatives
0.5 ms and process exit 101–105 ms. Context creation and exit alone exceeded
the 237 ms reference budget. Eager loading also exceeded that budget.
These separate profiles cannot attribute a change in whole-process time
to the smaller table.

The clipped compressed control exhausted 250 steps with 40 sign changes
at alpha point 7844 in the last 100 steps. All five native and fixed-basis
CPU diagnostics had Ritz residuals below 8.90e−11. Both strains retained
the wave sphere and changed the density sphere. The fixed-basis CPU xx
derivative was −0.04527961600721 eV/Å³ against analytic −0.04527921053809.

### Assemble both spin Hamiltonians by Γ mode pair

QE 7.6 evaluates the Hamiltonian action in
`PW/src/h_psi.f90:h_psi`. For this bounded local-potential
case, the Fourier matrix element is V(Gᵢ − Gⱼ). In the real Γ basis
used above, one CUDA lane handles an ordered pair of representatives
a, b for both spins. For each spin set M = V(Gₐ − Gᵦ) and P = V(Gₐ + Gᵦ).
Expanding the normalized cosine and sine columns in plane waves gives

```text
             cos b           sin b
cos a        Re(M + P)       Im(M − P)
sin a       −Im(M + P)       Re(M − P)
```

A self-conjugate mode has no sine column and contributes a factor
1/√2 for its row or column. Add the kinetic energy on the diagonal.
The representative and its partner uniquely own the corresponding
indices even when the input order changes. This gives p² potential
pairs per assembly in place of n², with the same 2n² matrix entries
and O(n²) cost. The p representative indices are uploaded once.
The CUDA unit also rotates the wave list by 17 positions and undoes
the permutation before checking the CPU Hamiltonian and spin densities.

Tack job `c-2042f653-0b2` passed 47 scoped tests. Changing the alpha
cosine–sine subtraction to addition in the job copy failed the Γ test.
Restoring the subtraction passed it. Across nine live comparisons the
maximum CUDA errors were below 1.828e−7 Ha including −TS, 2.392e−6
Ha/Bohr across nine force components and 1.475e−6 eV/Å³ across six
stress components. Against CPU the bounds were 5.56e−15 Ha, 1.43e−13
Ha/Bohr and 1.19e−13 eV/Å³.

Median fresh-process seconds over three runs per cell on A100 with
one MPI rank and one thread each for OpenMP, OpenBLAS and MKL:

| Cell | CPU | CUDA | QE 7.6 | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | --- | --- | --- |
| reference | 0.470033 | 0.412458 | 5.423669 | 11.54x faster than QE | 13.15x faster than QE | 1.14x faster than CPU |
| plus-xx | 0.472073 | 0.415541 | 5.374331 | 11.38x faster than QE | 12.93x faster than QE | 1.14x faster than CPU |
| minus-xx | 0.486169 | 0.404480 | 5.477497 | 11.27x faster than QE | 13.54x faster than QE | 1.20x faster than CPU |

The target of 2.00x faster than CPU remains open. These process times
exceed the preceding job's CUDA medians. The runs do not isolate the
assembly kernel's cost.

### One CUDA connection for the standalone H₃ solve

The Linux `mp_cuda` executable defaults `CUDA_DEVICE_MAX_CONNECTIONS` to
one before CUDA initialization. An explicit environment setting wins.
The process runs one solve and orders the SCF graph, refresh and derivatives
on one stream. Additional hardware queues cannot overlap those dependent
operations. The library leaves connection policy to the application because
other callers may have independent streams. The equations, graph, solver
fallbacks and work per iteration are unchanged.

In Tack profile `c-b37ec388-fec`, two warm lazy-loading processes spent
68–74 ms initializing the driver, 120–122 ms creating the context and
95–98 ms exiting. One connection brought context creation to 56 ms and
exit to 45 ms. Active iterations took 16.3 ms in both configurations.
Entry to main took about 10 ms, solver setup under 0.2 ms and joining
host preparation under 0.03 ms. This diagnostic job later failed a
clipping check on the reference cell. The documented negative control
uses minus-xx and passed in CPU job `c-83b7956d-b6b` and the clean job below.

Clean Tack job `c-b4e25ad9-9a6` ran both executable versions on one A100.
Times are best of three warm fresh processes in seconds including startup
and exit, with one MPI rank and one thread each for OpenMP, OpenBLAS and
MKL. CPU and live QE 7.6 times come from the after comparison.

| Cell | CUDA before | CUDA after | CPU | QE | CUDA vs CPU | CUDA vs QE | CPU vs QE |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| reference | 0.336217 | 0.211381 | 0.468680 | 5.562246 | 2.22x faster than CPU | 26.31x faster than QE | 11.87x faster than QE |
| plus-xx | 0.332571 | 0.228281 | 0.469227 | 5.547596 | 2.06x faster than CPU | 24.30x faster than QE | 11.82x faster than QE |
| minus-xx | 0.345418 | 0.228038 | 0.479458 | 5.393616 | 2.10x faster than CPU | 23.65x faster than QE | 11.25x faster than QE |

All ten scoped tests passed. Across nine live comparisons, maximum CUDA
errors were below 1.828e−7 Ha including −TS, 2.392e−6 Ha/Bohr over nine
force components and 1.475e−6 eV/Å³ over six stresses. Against CPU the
bounds were 5.56e−15, 1.43e−13 and 1.19e−13 respectively. Both backends
converged in 18, 18 and 19 steps. The fixed-basis CUDA xx derivative
was −0.04527961600669 eV/Å³.

### Simplification recheck

CPU and CUDA share the positive-density normalization, vacuum threshold,
and host Γ and MP tensor checks. The energy variation still uses the
original signed samples. The combined comparison now reports the minimum
of three warm fresh processes for each executable, including startup and
exit. Tack job `c-e294f38e-9b3` used one A100, one MPI rank and one thread
each for OpenMP, OpenBLAS and MKL. All ten scoped tests passed.

| Cell | CPU (s) | CUDA (s) | QE 7.6 (s) | CUDA vs CPU |
| --- | ---: | ---: | ---: | --- |
| reference | 0.470881 | 0.232834 | 5.511680 | 2.02x faster than CPU |
| plus-xx | 0.474163 | 0.240411 | 5.536813 | 1.97x faster than CPU |
| minus-xx | 0.485739 | 0.245692 | 5.635539 | 1.98x faster than CPU |

Both strained cells fell short of the CUDA speed target. Across all nine
comparisons, both backends agreed with live QE and the pins to within
1.828e-7 Ha including −TS, 2.392e-6 Ha/Bohr over all nine force components
and 1.475e-6 eV/Å³ over all six stresses. The fixed-basis xx derivatives
were −0.04527961600721 (CPU) and −0.04527961600669 (CUDA) eV/Å³.
CPU control job `c-a297ee9e-d16` reproduced the clipped minus-xx failure
with 40 sign changes and a residual of 3.12e-8 after 250 steps.
