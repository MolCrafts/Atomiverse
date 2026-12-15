# Scalar NC nonlinear core correction: displaced Si₂

`reference.json` contains only quantities printed by `/usr/local/bin/pw.x`
(Quantum ESPRESSO 7.6) and unit conversions. Each deck has a same-stem
directory containing unedited `stdout.txt` and `stderr.txt`. SHA-256 hashes
cover the executable, capture script, decks, UPFs and both streams. The
Tack image digest is `sha256:b8608178b8f0332f7e8284db0bc499031d0c14758fceeedce18873dbb1eeb020`.

`Si.upf` is the unmodified Si member of [PseudoDojo scalar-relativistic
PBE standard 0.4](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz),
SHA-256 `39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282`.
The embedded ONCVPSP 3.3.0 notice identifies the GNU GPL and credits
D. R. Hamann, Phys. Rev. B 88, 085117 (2013). The parser copies this as
`Si-on.upf` and constructs `Si-off.upf` only by removing `PP_NLCC` and
changing `core_correction` from T to F. Both codes read those same files.

The four Γ calculations share the skew cell and displaced positions in the
decks, 12/48 Ry cutoffs, PBE, eight valence electrons, mixing 0.25 and a
250-iteration limit. RKS uses seven bands and Fermi–Dirac width 0.02 Ry;
UKS fixes five up and three down electrons (five bands, multiplicity three).
QE uses `conv_thr=1d-12` Ry, no symmetry and a 48³ FFT; the native solver
uses its own padded XC quadrature and `tol=1e-9`. The energy is the final
`! total energy` including −TS, not the extrapolated zero-temperature energy.
Forces use the total Cartesian block, not a contribution. Stress uses the
first three columns of the Ry/Bohr³ tensor, compression positive, with no
factor of two for shear. The gate checks absolute errors of 1e-5 Ha,
1e-4 Ha/Bohr per force component and 2e-3 eV/Å³ per xx, yy, zz, xy, xz, yz.

## Shared final state

`forces(frame, true)` requests forces and the extensive virial together.
The comparator divides `kStress` by the cell volume to recover intensive
stress. Each call starts a new reference SCF: no result is reused across
changes in geometry, potential, occupations or tolerances. Force-only and
stress-only calls still request just their own derivative.

For each final band sweep, let `n` be the occupation-weighted orbital
density. Its integral `Ω Re n(0)` and the independent occupation sum must
both equal eight within 1e-8 electrons, including for core-off controls.
The expected spin moment is zero for RKS and two for UKS. Only XC sees
`n + c` (half the core in each spin channel). The CPU virial evaluation
returns the fully differentiated potential `V` to the force contraction
when needed: the spin average for UKS, including the GGA divergence.
With `P_a = exp(−i G·R_a)`, the two explicit contractions are

```
F_a      = Ω Σ_G G Re[i conj(V(G)) P_a C_s(|G|)]
W_ij,rad = Ω Σ_G≠0 Re[conj(V(G)) Σ_a P_a C′_s(|G|)] G_i G_j / |G|
```

Here `s` is the species of atom `a`. The augmented XC point virial already
contains the diagonal volume term, including the physical core zero mode.
Both sums use the full reciprocal sphere. This removes a second SCF and
final band sweep, and on CPU replaces another orbital XC evaluation
(`O(N log N)` for `N` quadrature points) with a copy of `O(N_G)` complex
coefficients, only for a combined core-on request. No orbital arrays are
transferred to obtain the CUDA integral: the final retrieval reads one real
coefficient alongside the derivative certificate.

`compare.py` validates each repeat independently, component by component.
It checks each **signed** on-minus-off change against the corresponding
change from the other solver. For single-case tolerance `t`, the difference
has bound `2t` by `|e_on − e_off| ≤ |e_on| + |e_off|`. Neither case gets
this wider bound. Energy and at least one component of each vector must
also change by more than `t` for each solver. These are relaxed SCF
differences, not isolated explicit core terms. Run CPU before CUDA in the
same fresh capture directory: CUDA also checks against the first passing
CPU sample there.

## Single-solve qualification

CPU Tack job `c-a8864800-90c` passed 56 filtered units and all four live
comparisons. In the isolated build, removing the shared XC output, reversing
the force sign, dropping the radial term and omitting XC augmentation each
failed the corresponding unit. All 56 passed again after restoration.
A100 job `c-85b46855-d3a` passed 14 CUDA units and all three comparison
pairs, including the signed changes. `shared-state.jsonl` is the latter
job's `results.json`; the fresh QE values reproduce the archived pins.
Worst native versus QE errors were below 7.79e-7 Ha, 1.89e-6 Ha/Bohr and
4.17e-5 eV/Å³. The integrated valence differed from eight by less than
1.0e-9 electrons for every case.

The same-job medians below include startup, SCF, forces, stress and process
exit, one rank with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Each entry
uses three fresh processes. QE timing excludes the capture script and input
copying. `outside_pwscf_s` is wall time minus QE's rounded internal WALL
timer (startup **and** teardown). The archived `setup_s` measured main entry
to the derivative call. The harness now records only process wall time.

| Case | QE s | CPU s | CUDA s | SCF iterations QE / CPU / CUDA |
| --- | ---: | ---: | ---: | --- |
| RKS off | 4.228 | 4.182 | 1.999 | 17 / 16 / 16 |
| RKS on | 4.283 | 4.327 | 1.998 | 16 / 17 / 16 |
| UKS off | 6.517 | 9.494 | 2.566 | 32 / 29 / 29 |
| UKS on | 6.139 | 8.561 | 2.513 | 27 / 25 / 26 |

For core-on RKS and UKS respectively, CUDA was 2.14x faster than QE and
2.44x faster than QE, and faster than CPU in both cases. CPU was 1.01x
slower than QE and 1.39x slower than QE. The CPU speed target remains open.

## Earlier qualification (separate solves)

Tack `c-5a11b943-653` ran the four decks and the CPU comparison together.
`results.json` is the job's JSON-lines record of all arrays, maxima, spin,
occupations, −TS and on-minus-off differences. The final orbital density's
zero mode times the volume was checked against the valence occupation sum
to 1e-8 electrons for both core-on cases. The force-sign unit failed with
the NLCC sign deliberately reversed, then passed after restoration.

| Case | Absolute energy error (Ha) | Max force error (Ha/Bohr) | Max stress error (eV/Å³) |
| --- | ---: | ---: | ---: |
| RKS off | 1.004e-7 | 1.866e-6 | 4.756e-7 |
| RKS on | 7.780e-7 | 3.916e-7 | 4.998e-7 |
| UKS off | 7.395e-8 | 1.334e-6 | 4.161e-5 |
| UKS on | 5.261e-7 | 7.198e-7 | 3.911e-5 |

Tack `c-2c7873cc-a00` repeated all four live QE captures and both native
comparisons in one A100 job. The CUDA results below also passed the same
componentwise limits against that job's CPU results. Times are single
process wall times in seconds, including startup and separate `forces` and
`stress` solves, not isolated kernel timings.

| Case | CUDA vs QE energy (Ha) | Max force (Ha/Bohr) | Max stress (eV/Å³) | CPU s | CUDA s |
| --- | ---: | ---: | ---: | ---: | ---: |
| RKS off | 1.051e-7 | 1.882e-6 | 4.521e-7 | 7.66 | 3.87 |
| RKS on | 7.760e-7 | 2.601e-7 | 5.383e-7 | 8.16 | 3.44 |
| UKS off | 7.528e-8 | 1.286e-6 | 4.159e-5 | 19.75 | 4.65 |
| UKS on | 5.250e-7 | 6.911e-7 | 3.911e-5 | 17.87 | 4.57 |

In Tack `c-8ddd8ff9-cdc`, deliberately omitting the core from device
packing failed `DeviceDensity.ExchangeCorrelationAugmentsOnlyXcWithCore`
on the effective potential. Restoring the implementation passed all five
selected XC tests.

## Reproduction in the isolated Tack source copy

With `JOB` pointing to the job directory, use the disconnected PW-only
Release configuration. The comparison executable is local to the scientific
job, not a CTest target. Before configuring the copy, append these two lines
to its root CMakeLists.txt:

```cmake
add_executable(nlcc_compare regressions/pw/nlcc/compare.cpp)
target_link_libraries(nlcc_compare PRIVATE atomiverse)
```

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qe_oracle/inputs/pw-nlcc/capture.py /usr/local/bin/pw.x --cases regressions/pw/nlcc --out "$JOB/qe-nlcc"
cmake --build build/autodev --target nlcc_compare atv_tests -j 12
python3 regressions/pw/nlcc/compare.py build/autodev/nlcc_compare "$JOB/qe-nlcc" --repeat 3
```

For the same-job comparison, also copy `compare.cpp` to
`build/autodev/compare.cu` in the isolated tree before configuring, enable
`ATV_BUILD_CUDA` with `CMAKE_CUDA_ARCHITECTURES=80`, and append:

```cmake
add_executable(nlcc_compare_cuda build/autodev/compare.cu)
target_compile_definitions(nlcc_compare_cuda PRIVATE NLCC_CUDA)
target_link_libraries(nlcc_compare_cuda PRIVATE atomiverse CUDA::cufft)
set_target_properties(nlcc_compare_cuda PROPERTIES CUDA_STANDARD 20)
```

Build `nlcc_compare_cuda`, `atv_tests_cuda` and
`test_cuda_planewave_internal_device_density`. Run CTest with
`-R 'DeviceDensity\.ExchangeCorrelation'`, then repeat `compare.py` with
the `nlcc_compare_cuda` executable and the same capture directory.

## Algorithm provenance

Ported from [QEF/q-e qe-7.6](https://gitlab.com/QEF/q-e/-/tree/9f93ddec427d2b9a45bb72d828c6d324f62fcabd),
commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`, GNU GPL, Quantum ESPRESSO
Foundation and contributors:

- `upflib/read_upf_new.f90:read_upf_new` and `Modules/read_pseudo.f90:readpp`:
  physical core samples, distinct from the radial valence charge, and odd
  Simpson integration prefix through the first node beyond 10 Bohr.
- `upflib/rhoc_mod.f90:init_tab_rhc, interp_rhc, interp_drhc, interp_tab,
  interp_dtab` and `PW/src/set_rhoc.f90:set_rhoc`: volume-normalized sinc
  table, 0.01 Bohr⁻¹ spacing, forward cubic value and physical derivative,
  density shells and species phases. Strain rebuilds the table and phases.
- `PW/src/v_of_rho.f90:v_xc` and `PW/src/gradcorr.f90:gradcorr`: augment
  only XC and gradients, splitting the core equally between spins. Potential
  double counting uses valence alone. There is no core-only subtraction.
- `PW/src/force_cc.f90:force_cc, add_nlcc_force`: average the final spin
  potentials and reuse atomic phases in the full-sphere force loop.
- `PW/src/stress.f90:stress`, `PW/src/stres_gradcorr.f90:stres_gradcorr` and
  `PW/src/stres_cc.f90:stres_cc`: the augmented point virial already includes
  the core diagonal, including G=0. Only the radial derivative tensor is
  added to it, using full-sphere unit weights and the final XC potential.

The CUDA transplant uses `DeviceDensity` for `v_xc` and `gradcorr`, with
one geometry upload of `set_rhoc` coefficients. `orbital_core_xc` evaluates
the final orbital density without replacing the SCF valence state.
`add_nlcc_force` reuses the local force kernel with the core form factor and
XC potential. `core_virial_tiles` contracts the same phase-weighted radial
derivative as the CPU for the radial part of `stres_cc`. Only the
FFT uses half-complex storage; neither contraction doubles conjugate pairs.

## CUDA radial stress reduction

For each mode, a thread reads the two complex coefficients once, forms
`w = Ω Re[conj(V) radial_over_q]` and accumulates `w (xx, yy, zz, xy, xz, yz)`
where `x, y, z` are Cartesian components of G. The zero mode contributes
nothing. CUB reduces the six entries together in 256-thread tiles, with a
grid stride beyond 128 tiles. The existing term-sum kernel adds the partials
in tile order to the XC tensor before summing all operators. This changes
the grouping, not the full-sphere weights or the physical shear convention.
Work is linear in the mode count. Scratch is at most 6144 bytes per workspace,
allocated only for core-on stress; the two launches replace the six-block
contraction and term sum without adding a launch or host transfer.

`FrozenFunctionalVirial.SumFrozenTermsMatchesCpuCoreAcrossTiles` compares
against `FrozenCore::add_virial` on 32771 modes, including a partial second
grid traversal, nonzero imaginary parts and an existing diagonal contribution.

A100 Tack job `c-065c9f96-268` passed all 29 selected tests. Reversing the
yz sign in the isolated copy failed the new test; restoring it passed.
All three repeats of all four decks passed CPU–QE, CUDA–QE and CUDA–CPU
component and signed-change checks. Median process wall seconds, one MPI
rank and one OpenMP and OpenBLAS thread, including startup and teardown:

| Case | QE 7.6 | CPU | CUDA |
| --- | ---: | ---: | ---: |
| RKS off | 4.304 | 4.154 | 2.095 |
| RKS on | 4.211 | 4.304 | 2.033 |
| UKS off | 6.239 | 9.432 | 2.653 |
| UKS on | 5.998 | 8.447 | 2.587 |

In a separate instrumented RKS-on process, CUDA events timed 2000 repeated
contractions plus term sums per batch on the same 6301 modes. After one
warmup batch, medians of three batches were 11.875 µs for the six-block
version and 8.132 µs for tiles (1.46x faster than the six-block version).
An empty launch took 1.975 µs. The 13 host `cufftPlan3d` calls each took
0.53–8.09 ms. The contraction runs once per stress request, so its gain
does not establish a whole-solve speedup over the earlier implementation.

## CPU PBE predictor (optimization round 1)

Tack `c-63c03dd0-f1e` timed CPU stages across the four decks. Ordinary XC
steps took 12.52 s of 25.83 s of solves, including 9.02 s in spin XC;
Davidson took 5.65 s. The predictor changes the quadrature schedule, not
the core augmentation or GGA derivative in QE 7.6 `PW/src/v_of_rho.f90:v_xc`
and `PW/src/gradcorr.f90:gradcorr`.

For the initial density guess iterations, evaluate
`E_h = (Ω/N_h) Σ_r f(n+c, ∇(n+c))` and its spectral derivative on the
existing 3/2-padded grid, splitting the core equally for spin. This uses
roughly one eighth as many points as the 3-padded grid for both the
`O(N_h)` point kernel and `O(N_h log N_h)` transforms. Keep the same
physical G modes, band basis, occupations and spectral divergence.
At `‖ρ_out − ρ_in‖₂ ≤ max(1e−7, 10 tol)` or half the iteration budget,
discard the Pulay history and continue from the mixed density on the full
grid. Only a full-grid residual can terminate successfully. Final energies,
forces and stress therefore use the original functional and tolerance.
Runs with user stages or criteria, fewer than ten iterations allowed, or
functionals other than PBE use the original grid throughout.

Tack `c-dfed1116-4e8` passed 11 CPU and 3 CUDA units, all live and archived
comparisons and signed changes. Warm best of three per deck, seconds,
one rank and one thread each for OpenMP and OpenBLAS:

| Case | QE 7.6 | CPU before | CPU predictor | A100 |
| --- | ---: | ---: | ---: | ---: |
| RKS off | 4.222 | 4.238 | 3.321 | 1.992 |
| RKS on | 4.243 | 4.328 | 3.383 | 2.006 |
| UKS off | 6.318 | 9.535 | 6.899 | 2.550 |
| UKS on | 6.055 | 8.558 | 6.383 | 2.493 |
| Total | 20.839 | 26.658 | 19.987 | 9.041 |

CPU was 1.33x faster than the baseline and 1.04x faster than QE, below
the target of 1.20x faster than QE. A100 was 2.21x faster than CPU and
2.30x faster than QE. Maximum CPU errors against QE were 7.780e−7 Ha,
1.855e−6 Ha/Bohr and 4.162e−5 eV/Å³.

## Fixed UKS Davidson guesses (optimization round 2)

Tack `c-d25bc3d6-66d` measured 4.630 s in 112 UKS Davidson calls across
the two fixed-spin decks, versus 4.278 s in spin XC. The previous solve
usually supplied orbitals from the opposite spin. Following QE 7.6
`PW/src/c_bands.f90:c_bands` (`get_buffer` and `save_buffer`), retain
coefficients by spin and local k-point for the duration of one SCF run.

At iteration `j`, start from `orth([atomic or kinetic seeds, C(σ,k,j−1)])`.
The first solve has only the seeds. Recompute all Hamiltonian images and
test `H(σ,k,j) C − C ε` with the unchanged Davidson tolerance. No eigenvalue,
occupation or density is reused. Swapping buffers costs constant time per
solve and stores `O(Σ_{σ,k local} Nbands NG(k))` coefficients. The final
band extraction still receives the last occupied channel's trial block.

Tack `c-f5739263-043` passed 11 CPU and 3 CUDA units, live and archived
checks, and signed NLCC changes. Warm best of three per deck in seconds,
one MPI rank, `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`:

| Case | QE 7.6 | CPU before | CPU after | A100 |
| --- | ---: | ---: | ---: | ---: |
| RKS off | 4.033 | 3.302 | 3.316 | 2.006 |
| RKS on | 4.137 | 3.356 | 3.372 | 2.032 |
| UKS off | 6.281 | 6.820 | 6.031 | 2.641 |
| UKS on | 5.974 | 6.360 | 5.615 | 2.556 |
| Total | 20.426 | 19.839 | 18.334 | 9.236 |

CPU was 1.08x faster than before and 1.11x faster than QE, below the
target of 1.20x faster than QE. A100 was 1.99x faster than CPU and 2.21x
faster than QE. Maximum CPU errors against QE were 7.780e−7 Ha,
1.855e−6 Ha/Bohr and 4.162e−5 eV/Å³.

## Adaptive predictor diagonalization (optimization round 3)

Tack `c-52f9d44c-a06` measured 4.44 s in 147 CPU Davidson calls and
5.94 s in XC across the four decks. Even provisional PBE Hamiltonians
used the final eigenvector residual threshold. QE 7.6 adjusts `ethr` in
`PW/src/electrons.f90:electrons_scf` before `PW/src/c_bands.f90:c_bands`.
Here the stopping quantity is instead the maximum band norm of `Hψ − εψ`.

For the small-grid predictor only, set `τ_final = 0.1 tol`,
`τ₀ = max(τ_final, 1e−3)` and
`τ_{j+1} = max(τ_final, min(τ_j, 0.5 ‖ρ_out − ρ_in‖₂))` in native units.
This constant-time update uses the unmixed density residual already measured
by the solver. Each avoided trial vector saves two `O(N log N)` grid FFTs
and the associated subspace work. Restore `τ_final` when clearing the
predictor history, before the first full-grid iteration. Only full-grid
iterations can converge; final bands, occupations, energy including −TS,
forces and stress retain their original definitions and tolerances.

Tack `c-6b7b927e-751` passed 11 CPU and 3 CUDA tests, live and archived
checks and signed NLCC differences. Seconds, one warmup then best of three
per deck, one MPI rank, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`:

| Case | QE 7.6 | CPU before | CPU after | A100 |
| --- | ---: | ---: | ---: | ---: |
| RKS off | 4.221 | 3.335 | 3.005 | 1.985 |
| RKS on | 4.343 | 3.398 | 3.054 | 2.006 |
| UKS off | 6.275 | 6.106 | 5.328 | 2.551 |
| UKS on | 6.041 | 5.639 | 4.891 | 2.529 |
| Total | 20.880 | 18.478 | 16.278 | 9.072 |

Across the four decks CPU was 1.14x faster than before and 1.28x faster
than QE. UKS off alone was 1.18x faster than QE. A100 was 1.79x faster
than CPU and 2.30x faster than QE. Maximum errors against QE across both
backends were 7.780e−7 Ha, 1.882e−6 Ha/Bohr and 4.162e−5 eV/Å³.

## A100 Gamma Davidson restarts and density mixing

The CPU reference, four inputs and oracle parser are unchanged. The GPU
implementation follows the spin separation in QE 7.6
`PW/src/c_bands.f90:c_bands` and the projection and residual expansion in
`KS_Solvers/Davidson/cegterg.f90:cegterg`. It adapts the device iteration
and batching from Atomiverse commits `96dcd31fc`, `9a9597eeb`, `a77fee00e`
and `a18c0949e`, and the separate spin guesses from `56c8cf642`.

For the standard Γ loop, an outer CUDA graph repeats SCF and an inner
conditional graph repeats Davidson for each spin. The first solve uses the
geometry seed. Subsequent solves use the previous orthonormal Ritz columns
for that spin, except when the initial basis already spans the full space.
Each run owns a fresh cache. For basis V and current Hamiltonian H, compute

```
W = HV
(V†W) X = X ε
Ψ = VX,   R = WX − Ψ ε
```

Only Ψ is reused across SCF steps. Since H changes by ΔV, the new residual
of a retained eigenvector is its old residual plus (ΔV − Δε)ψ. This makes
the previous vectors useful near convergence. Each new panel uses batched
complex FFTs and two matrix products for β D β† Ψ. Two orthogonalization
passes remove the current span before inserting a direction. The projected
Hermitian solve uses disjoint Jacobi rotations in shared memory for widths
up to 48. For seven bands the basis restarts within that width. A fresh
geometry-seeded solve independently checks the final residuals and norms
before the force and stress certificate permits publication.

With B bands, S subspace columns, P projectors, G plane waves and N FFT
points, one panel costs O(B N log N + B G P). Projection and rotation cost
O(G S² + G S B), with O(S³) per Jacobi sweep. The spin cache costs
O(Nspin B G). The device Pulay solve scales the residual Gram matrix,
drops dependent history and imposes Σ cᵢ = 1. Its O(depth³) solve and
the iteration counters stay on the same stream as the density.

RKS finds a common chemical potential and includes −TS. Fixed UKS uses
fσb = 1 for b < Nσ (zero-based) and zero elsewhere, so the 5/3 split
survives crossings between spin spectra. Each density uses
ρσ(r) = Σb fσb |ψσb(r)|² / Ω. The core enters only the XC fields.
The orbital zero mode travels in the final derivative packet alongside
the spin charges, residuals and six stress components.

### Setup and baseline profile

The derivative workspace folds the QE Simpson weights (including the
even-mesh endpoint correction in `upflib/simpsn.f90:simpson`) into the
local potential once per species. For g = |G| > 0 define
aᵢ = wᵢ rᵢ [rᵢ vᵢ + Z erf(rᵢ)] and s = Z exp(−g²/4). One block per
density mode reduces the two sums together with CUB.

```
v(g)  = (4π/Ω) [Σᵢ aᵢ j₀(g rᵢ) − s/g²]
v′(g) = (4π/Ω) [−Σᵢ aᵢ rᵢ j₁(g rᵢ) + s (1/2 + 2/g²)/g]
```

This is the derivative of the same screened local transform since
j₀′ = −j₁. At the origin the finite part uses rᵢ vᵢ + Z and zero slope.
The two Bessel functions share a sine/cosine evaluation, with Taylor
series for arguments below 0.01. For M modes and L radial points the work
is O(M L), with O(L + M) storage. The unit compares values and slopes
against the CPU jet on odd and even meshes to 1e−12 times max(1, |jet|).

Projectors use (Rₗ, R′ₗ/q) once per exact band radius. The scatter back
to mode order leaves angular factors, structure factors and phases
unchanged. Opposite vectors share a radius and adjacent floating-point
radii stay separate. For U distinct radii, work per projector becomes
O(U L + M) with O(U + M) temporary storage.

Tack `c-50d96591-e7d` first measured the unmodified solver with phase
boundaries synchronized in an isolated profiling build. Times in seconds
include instrumentation. FFT calls and Davidson rounds include the final
sweep. The phase times for images, projection, expansion, XC and mixing
cover SCF only. Final includes derivative evaluation and teardown.

| Deck | Rounds | FFT calls | Startup | Geometry | FFT plans | Derivative setup | Images | Projection | Expansion | XC | Mix | Final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RKS off | 153 | 2398 | .310 | .529 | .356 | .597 | .097 | .132 | .133 | .013 | .001 | .180 |
| RKS on | 153 | 2353 | .291 | .534 | .023 | .598 | .101 | .131 | .132 | .013 | .001 | .204 |
| UKS off | 545 | 6456 | .282 | .522 | .019 | .595 | .205 | .327 | .340 | .048 | .005 | .237 |
| UKS on | 510 | 5928 | .279 | .536 | .014 | .597 | .189 | .310 | .312 | .046 | .004 | .192 |

### Live comparison on sm_80

Tack `c-50d96591-e7d`, run `348c5a61ab10489a9711356f442a6264`, used the
image above, one MPI rank, `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1`. The four fresh QE 7.6 pins reproduced the
archived observables and matched the executable, script, input and UPF
digests. The checked-in decks and raw pins therefore stay unchanged.
The job ran the reproduction commands above, also building
`test_cuda_planewave_internal_device_solver`,
`test_cuda_planewave_internal_frozen_functional_virial` and
`test_cuda_planewave_pw_solver`. Deliberately extending the minority
occupation prefix and reversing the local slope each failed its unit.
The restored seven-band Fourier test couples occupied waves to modes
outside the initial basis, so it requires a Davidson expansion.

Every repeat checked all three comparison pairs and signed differences.
The maximum absolute differences over the four decks and three runs were

| Pair | Energy (Ha) | Force component (Ha/Bohr) | Stress component (eV/Å³) |
|---|---:|---:|---:|
| CPU vs QE | 7.780e−7 | 1.855e−6 | 4.162e−5 |
| CUDA vs QE | 7.773e−7 | 1.867e−6 | 4.162e−5 |
| CUDA vs CPU | 9.892e−9 | 1.311e−8 | 5.342e−9 |

The maximum integrated and occupied valence errors were below 7.1e−11
electrons. Moments were exactly zero and two. The following fresh-process
wall times in seconds include startup, SCF, forces, stress and teardown.
Each executable had one warmup per deck. The three measured samples are
in execution order. The aggregate sums the four per-deck medians.

| Deck | QE 7.6 (s) | CPU (s) | A100 (s) | A100 vs CPU |
|---|---|---|---|---|
| RKS off | 4.004, 3.902, 3.943 | 3.003, 2.998, 2.996 | 1.313, 1.248, 1.370 | 2.28x faster than CPU |
| RKS on | 4.029, 4.021, 3.990 | 3.030, 3.019, 3.017 | 1.311, 1.341, 1.304 | 2.30x faster than CPU |
| UKS off | 6.073, 6.080, 6.023 | 5.310, 5.283, 5.300 | 1.669, 1.724, 1.678 | 3.16x faster than CPU |
| UKS on | 5.759, 5.795, 5.729 | 4.990, 4.934, 4.894 | 1.672, 1.630, 1.623 | 3.03x faster than CPU |
| Sum of medians | 19.797 | 16.250 | 5.932 | 2.74x faster than CPU |

All 36 selected tests passed after restoration. At the summed medians
the A100 was 3.34x faster than QE and CPU was 1.22x faster than QE.
Individually the unchanged CPU was 1.15x faster than QE on UKS off and
1.17x faster than QE on UKS on, both below 1.20x faster than QE.
Using the earlier best-of-three convention, the totals were 19.644,
16.189 and 5.844 seconds respectively. A100 was 2.77x faster than CPU
and 3.36x faster than QE. CPU was 1.21x faster than QE.

### Panel residuals and wider projected systems

For the residual expansion in QE 7.6
`KS_Solvers/Davidson/cegterg.f90:cegterg`, the A100 path assigns one
256-thread block to each Ritz column. Threads stride over G, form
`r = Hψ − εψ` and `δ = −r / (T − ε)` with the CPU signed denominator
floor of 0.01 Ha, and reduce the pair `(Σ|r|², Σ|δ|²)` with CUB.
The first norm tests the original eigenproblem. The second normalizes
the direction before two ordered projection passes, so each later column
also projects out earlier accepted columns. The kernel uses the Hδ panel
until the Hamiltonian is applied to the accepted directions. Work is
O(B G) for B bands and G coefficients, with three norm scalars per band.
The five-band Fourier unit couples the initial modes to modes 257 rows
away and checks the spectrum and fresh residuals against CPU Davidson.

For projected widths S above 48, cuSOLVER Zheevd returned
`CUSOLVER_STATUS_INTERNAL_ERROR` during conditional graph capture on the
A100, including after a successful setup call with the queried workspace.
The wider path therefore applies the same disjoint Jacobi rotations
directly to the preallocated projected matrix. Each round partitions the
active columns into pairs. Sixteen warps rotate up to 16 pairs at a time,
completing both sides of the Hermitian transformation before the next
group. The groups act on disjoint indices, so their unitary factors
commute. Only the active block participates, with O(S³) work per sweep
and no additional matrix allocation. The ten-band Fourier unit starts
with 40 columns and expands beyond 48. It checks the resulting roots
against CPU Davidson and independently certifies the fresh residuals.

Tack `c-06e04241-dc4` on sm_80 passed all 38 selected tests after
restoration. Truncating residuals at 256 rows and omitting later Jacobi
groups each failed the corresponding new unit in the isolated copy.
All four fresh QE 7.6 captures matched the archived pins. All three
repeats passed the component and signed-difference gates. Maximum absolute
CUDA errors were 7.773e−7 Ha, 1.867e−6 Ha/Bohr and 4.162e−5 eV/Å³
against QE, and 9.892e−9 Ha, 1.311e−8 Ha/Bohr and 5.342e−9 eV/Å³
against CPU. The largest CUDA integrated valence error was 2.67e−14
electrons or less.

Fresh-process wall seconds with one warmup and three timed processes per
deck, one MPI rank, OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
The last row sums per-deck medians.

| Deck | QE median | CPU median | CUDA samples | CUDA median | CUDA vs CPU |
|---|---:|---:|---|---:|---|
| RKS off | 3.989 | 2.996 | 1.290, 1.289, 1.540 | 1.290 | 2.32x faster than CPU |
| RKS on | 4.074 | 3.020 | 1.571, 2.379, 1.452 | 1.571 | 1.92x faster than CPU |
| UKS off | 6.051 | 5.289 | 1.693, 1.648, 1.748 | 1.693 | 3.12x faster than CPU |
| UKS on | 5.787 | 4.894 | 1.702, 1.619, 2.005 | 1.702 | 2.88x faster than CPU |
| Total | 19.901 | 16.199 | | 6.255 | 2.59x faster than CPU |

Overall CUDA was 3.18x faster than QE and CPU was 1.23x faster than QE.
RKS on missed the CUDA target of 2.00x faster than CPU. CPU was 1.14x
faster than QE on UKS off and 1.18x faster than QE on UKS on, below
the individual target of 1.20x faster than QE.

### A100 Jacobi pivot normalization

Tack `c-5d439000-9bc` profiled the projected Hermitian solve in the
Davidson step corresponding to QE 7.6
`KS_Solvers/Davidson/cegterg.f90:cegterg`. Device timestamps attributed
101.7 ms of 163.8 ms across 222 RKS-on sweeps and 265.5 ms of 436.1 ms
across 757 UKS-on sweeps to Jacobi diagonalization. Timed processes ran
without instrumentation.

For pivot z and half diagonal gap g, let q = |z|² and
d = g + copysign(√(g² + q), g). Normalize the pair (d, √q) with
u = copysign(1/√(d² + q), d). Then c = d u and s = √q u satisfy
c² + s² = 1 and s/c = |z|/d, the original Jacobi tangent. The diagonal
shift is q/d and the phase is conj(z)/√q. This lets the warp compute the
phase independently of the angle and test q against 1e−28 before taking
square roots. If squaring overflows, the kernel uses the scaled hypot
formula. Work remains O(S³) per sweep with no additional matrix storage.
The same unitary transformation acts on the projected matrix and Ritz
coefficients, preserving the eigenproblem used for density and derivatives.

One A100 sm_80, one MPI rank, OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
Wall seconds are the best of three after one warmup per deck.

| Deck | QE 7.6 | CPU | CUDA before | CUDA after |
|---|---:|---:|---:|---:|
| RKS off | 4.1354 | 3.0286 | 1.2416 | 1.2110 |
| RKS on | 4.1514 | 3.0392 | 1.2432 | 1.2283 |
| UKS off | 6.1713 | 5.3129 | 1.5948 | 1.5712 |
| UKS on | 5.9289 | 4.9100 | 1.5559 | 1.5544 |
| Total | 20.3870 | 16.2907 | 5.6354 | 5.5649 |

CUDA was 1.01x faster than the prior CUDA solver, 2.93x faster than CPU
and 3.66x faster than QE. CPU was 1.25x faster than QE overall and
1.16x faster than QE on UKS off, below the per-deck target.
All 29 selected tests passed before and after. All live pins matched the
archive. Every repeat passed the component and signed change checks
against QE and CPU. Maximum absolute CUDA errors against QE were
7.773e−7 Ha, 1.867e−6 Ha/Bohr and 4.162e−5 eV/Å³.
