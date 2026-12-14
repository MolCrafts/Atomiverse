# Scalar NC f projectors: displaced Si₂

## Fixture and controls

`Si.dat` is the complete independent generator input. The scalar-relativistic
ONCVPSP 4.0.1 (`oncvpsp/oncvpsp`, commit
`5c11bbe06d2c843bbdfaf223df5669a317c79c6e`, GPLv3, D. R. Hamann,
Phys. Rev. B 88, 085117 (2013)) generated the numerical data here. These
are original regression inputs distributed with this repository, not a
third-party pseudopotential collection or a recommended production Si model.
In particular, ONCVPSP warns about a positive-energy **s** ghost at 6.195598
Ha. This is an occupied-state operator comparison, not a transferability
claim. No D entry was fitted. The earlier 2.3 Bohr f radius gave weak force
differences in QE; the retained 3.6 Bohr input was selected using QE alone.

In an offline compute job with the generator sources staged, run:

```sh
make -C "$ONCV/src" -j4 oncvpsp F90=gfortran F77=gfortran CC=gcc LIBS=-lopenblas \
  FFLAGS='-O2 -fallow-argument-mismatch' FCCPPFLAGS=-ansi OBJS_LIBXC=exc_libxc_stub.o
"$ONCV/src/oncvpsp.x" < Si.dat > generator.out
sed -n '/^ *<UPF version=/,/<\/UPF>/p' generator.out > Si-f.upf
python3 ../../../tools/qe_oracle/inputs/pw-nc-f-projectors/control.py Si-f.upf Si-no-f.upf
```

The generator stamps a date. SHA-256 of the supplied files:

- `Si-f.upf`: `04eafec5e62ef98ce571548e3f420e1582ca1e0e40cbe7a1c694feacdc98a7b6`
- `Si-no-f.upf`: `a735b59d28272ccab8a842c724f1762246dffa2e0747cc0484ed0ec9f1d5a78a`

PBE Si, Z=14, valence 4, no core correction, SOC or augmentation. The
1,524-point uniform mesh runs from 0 to 15.23 Bohr by 0.01. All eight
β records use the first 364 points (through 3.63 Bohr). In s,s,p,p,d,d,f,f
order the diagonal D in Ry is `(9.6728751796, 0.65386193113, 3.4248025408,
0.50129545254, -4.5131940389, -0.77204059106, -1.0333919258, -0.13757898941)`.
The control deletes terminal β records 7 and 8 and their D rows/columns,
updates D size, projector count and maximum l, and retains the original
indices, local potential, initial orbitals, density and mesh. The embedded
generator input describes the parent in both files. Each deck uses the
corresponding `Si.upf` symlink.

## Observable and implementation

QE 7.6 `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`:
`upflib/beta_mod.f90:init_tab_beta,interp_beta,interp_dbeta` tabulate the
Simpson transform at 0.01 Bohr⁻¹ spacing. `PW/src/init_us_2.f90:init_us_2`
and `upflib/init_us_2_acc.f90:init_us_2_acc` expand the spherical harmonics.
For q = G+k and atom a the full-complex columns are

    B(G,apm) = (4π/√Ω) (-i)^l exp(-i q·R_a) H_lm(q) R_p(q)
    H_lm = |q|^l Y_lm,   R_p = ∫ r^(l+1) β_p(r) b_l(qr) dr
    b_l(x) = j_l(x)/x^l,   b'_l(x)/x = -b_(l+1)(x).

For f, the phase is +i. The seven real cubics use m = −3…3 and satisfy
Σ H² = 7|q|⁶/(4π). The regular series gives 1/105 and −1/945 at zero.
The Cartesian derivative is `(∂H)R + H q_b R'/q`, without angular division
at the origin. The exact-shell caches and accepted-panel layout come from
#32 (`cca1b64db`). Stress jets still use direct quadrature at distinct
radii and are shared across atoms and bands.

### Multi-k radial setup

The A100 full222-f profile sampled fixed-basis setup in 1,923 of 2,669
stacks, including repeated β and starting-orbital transforms in the twelve
strain probes. Like QE's `init_tab_beta`, both backends now tabulate the
discrete Simpson transform once per species and channel per geometry,
not once per k sphere. For β and atomic orbitals the transform is a sum
`f(q) = Σ_i a_i j_l(q r_i)` with the original prefix, Jacobian and endpoint
weights. For support radius R, sample at `h = 0.2/R` in reciprocal Bohr.
At `q/h = n + u`, `0 ≤ u < 1`, use barycentric Lagrange interpolation on
`n−7,…,n+8` with weights `(-1)^j binom(15,j)` for `j = 0,…,15`. Reflection
uses `f(−q) = (−1)^l f(q)`, so the origin needs no one-sided extrapolation.

The plane-wave integral of the Legendre polynomial gives `|j_l^(16)| ≤ 1`.
Thus the exact-arithmetic interpolation error is bounded by
`Σ_i |a_i| (hR)^16 ∏_{s=−7}^8 |u−s| / 16!`, below `2.1e−17 Σ_i |a_i|`.
The radial unit compares off-grid values with direct quadrature for s–f.
For M radial points, S distinct shell queries across k and T table nodes,
work per channel changes from O(SM) to O(TM + 16S), with O(T) extra
storage. Single-k and channels needing more nodes than modes retain direct
quadrature. No strain, band, phase or D-matrix data cross geometries.

For the **local** transform only, QE `Modules/read_pseudo.f90:readpp`
chooses the prefix ending at the first r > 10 Bohr or the mesh end, rounded
down to odd length. `upflib/vloc_mod.f90:init_tab_vloc` uses this domain
also at G=0. Keeping the entire numerical tail caused a common ≈1.6e−5 Ha
error even without f; a 72³ QE grid did not fix it. The UPF transform now
uses 1,001 points here, independently of β support and non-UPF providers.

`Modules/becmod.f90:calbec` gives C = B†Ψ. Diagonalizing each same-l D
block and rotating its radial columns preserves BDB† for each m. The
Davidson action is BDC. For `PW/src/force_us.f90:force_us` the CPU forms
T = Ψ diag(2w) (DC)† once per panel. Each force is the sum of
`q Im(conj(B) T)` over modes and that atom's columns. The common k term
cancels by Hermiticity. For N modes, L columns and K bands this takes
two O(NLK) complex products and one O(NL) pass for all axes, with one
mode-by-panel scratch array. No Γ half-sphere doubling is applied.

`PW/src/stres_knl.f90:stres_knl` calls `stres_us.f90:stres_us` for the
radial and angular derivatives (`gen_us_dj`, `gen_us_dy`). At fixed
fractional position the phase is invariant, so the strain derivative
contains −δ_ab B/2 and −q_a times the unphased Cartesian derivative with
the original prefactor. The frozen contraction retains the original full
D, equivalent to rotating both derivatives and values. The comparison is
against `PW/src/stress.f90:stress` **total** compression-positive stress,
not just this term. Both CPU meshes use the fixed-occupation analytic path.

For CUDA Davidson, each f radial column group starts at magnetic index
zero. One thread per G computes the common phase, normalizes the rotated
radial transform by |q|³ (zero angular contribution at q = 0), and writes
all seven cubics with the current k sphere's leading dimension. This is
O(NL) with one phase evaluation per radial group and mode. Frozen strain
uses the same cubics with regularized radial jets instead, preserving the
contiguous same-m full-D blocks. The separate derivative panels reuse the
value buffer and contract each of the nine derivatives with Ψ by complex
GEMM, O(9NLK). The packed test checks complex first-band overlaps against
CPU jets because a common erroneous phase cancels from BDB†.

## Replay and evidence

Use the disconnected PW Release job settings with Evaluate enabled and
`-DCMAKE_PROJECT_INCLUDE=$PWD/regressions/pw/nc-f-projectors/probe.cmake`.
The standalone target is not registered with CTest. In the staged source:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake --build build/autodev --target nc_f_bench atv_tests -j 14
python3 regressions/pw/nc-f-projectors/check.py build/autodev/nc_f_bench "$JOB/replay"
```

For the A100 replay enable CUDA with architecture 80, also build
`atv_tests_cuda`, and append `--cuda` to the Python command. It measures
all three processes in the same job, comparing CUDA with both CPU and QE.

`nc_f_bench --backend cpu|cuda --input qe.in` reads this fixture's cutoff,
cell, positions and mesh. The fixed settings are PBE, four doubly occupied
bands, 26/104 Ry, 24³ density grid, no reduction, mixing 0.5. QE uses
`conv_thr=1e-12` Ry; PW uses density tolerance 1e-8 and its automatic
oversampled GGA quadrature. One Evaluate pass requests forces and virial
from the same reference SCF. Fresh processes are timed including startup
and output, not the parser, at one rank and one thread, without affinity.

Each `qe.json` is a cold pin from `tools/qe_oracle/inputs/pw-nc-f-projectors/pin.py`
with the original output line numbers, deck and UPF hashes, convergence,
crystal coordinates and spin-summed weights (2 or eight times 0.25).
Energy and forces are divided by two; stress is multiplied by
`0.5 × 27.211386245988 × 1.8897261245650618³`. The two force vectors
are in atom order and stress is xx, yy, zz, xy, xz, yz.

Tack `c-3fa23ee0-cbf`, run `ac22192512cf4c8db7337c8eb823c06a`, **final**
stage: raw `final/{cold,warm}/<variant>/qe.out`, `cpu.out` and all errors
and differences in `final/comparison.json`. All 25 scoped units passed.
Both samples pass every absolute and on-minus-off comparison: maximum
absolute errors below 8.32e−7 Ha, 8.08e−6 Ha/Bohr and 1.34e−6 eV/Å³
against limits 1e−5, 1e−4 and 2e−3 respectively.

| QE f minus control | ΔE (Ha) | ΔF₁ (Ha/Bohr; F₂ opposite) | Δσ xy, xz, yz (eV/Å³) |
|---|---:|---|---|
| Γ | −0.000155845 | −0.000077975, 0.000004270, −0.000019860 | 0.000059680, 0.000044990, 0.000190977 |
| full222 | −0.000249250 | −0.000117385, 0.000029160, −0.000032350 | 0.000043153, −0.000030299, 0.000182713 |

The energies exceed the gate and the QE SCF threshold; only full222 Fx
exceeds the force gate. All shears are below the absolute gate but exceed
30 printed increments (≈9.18e−7 eV/Å³). The independent cubic, signed
force and nine strain derivative units therefore matter even when total
stress passes. The two fresh QE runs reproduced the same printed signals.

| Deck | Cold QE / CPU (s) | CPU vs QE | Warm QE / CPU (s) | CPU vs QE |
|---|---|---|---|---|
| gamma-f | 3.424 / 1.918 | 1.79x faster than QE | 3.459 / 1.911 | 1.81x faster than QE |
| gamma-no-f | 3.386 / 1.836 | 1.84x faster than QE | 3.411 / 1.845 | 1.85x faster than QE |
| full222-f | 5.606 / 5.707 | 1.02x slower than QE | 3.705 / 5.831 | 1.57x slower than QE |
| full222-no-f | 3.572 / 5.266 | 1.47x slower than QE | 3.621 / 5.269 | 1.46x slower than QE |

## A100 port replay

Tack `c-3d6c3887-89b`, run `8661bcf790074b799b739dcb277cd74f`,
`clean/comparison.json`: all twelve cold/warm rows (active, control and
difference for each mesh) passed the componentwise gates for CPU vs QE,
CUDA vs QE and CUDA vs CPU. Both scoped CUDA units passed. These are fresh
process times in seconds, one rank and one thread for all participants.

| Deck | Cold QE / CPU / CUDA | CUDA vs QE | Warm QE / CPU / CUDA | CUDA vs QE |
|---|---|---|---|---|
| gamma-f | 3.440 / 1.986 / 1.531 | 2.25x faster than QE | 3.373 / 1.987 / 1.297 | 2.60x faster than QE |
| gamma-no-f | 3.319 / 1.946 / 1.270 | 2.61x faster than QE | 3.286 / 1.931 / 1.408 | 2.33x faster than QE |
| full222-f | 3.644 / 5.800 / 13.318 | 3.66x slower than QE | 3.645 / 5.818 / 15.089 | 4.14x slower than QE |
| full222-no-f | 3.413 / 5.358 / 11.707 | 3.43x slower than QE | 3.900 / 5.382 / 11.788 | 3.02x slower than QE |

The full222 performance target remains open on both backends. The CUDA
multi-k replay uses the existing strained-state stress path, not a fused
multi-k analytic contraction.

## Multi-k tabulation replay

Tack `c-b040195a-f41`, run `b459abaa411d4e5b94130b09fee30651`, A100,
one rank, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`. All 27 scoped units
and 24 comparisons passed. Raw QE outputs and per-component comparisons
are in `samples/{cold,warm1,warm2,warm3}/<variant>/qe.out` and
`samples/comparison.json`. Only gamma-no-f warm2 differed from the QE
pin, by one printed force increment (5e−9 Ha/Bohr). Maximum errors across
both backends were 8.48e−7 Ha, 8.09e−6 Ha/Bohr and 1.38e−6 eV/Å³ or less.

| Deck | Cold QE / CPU / CUDA (s) | Best of three warm QE / CPU / CUDA (s) |
|---|---|---|
| gamma-f | 3.413 / 1.950 / 1.282 | 3.431 / 1.969 / 1.294 |
| gamma-no-f | 3.388 / 1.940 / 1.236 | 3.383 / 1.928 / 1.249 |
| full222-f | 3.735 / 5.226 / 5.350 | 3.697 / 5.204 / 5.281 |
| full222-no-f | 3.578 / 4.862 / 5.256 | 3.521 / 4.821 / 5.199 |

Against the full222-f baseline `c-a07ade4a-218` (5.807 s CPU, 13.266 s
CUDA), CPU was 1.12x faster than before and CUDA was 2.51x faster than
before. CPU remained 1.41x slower than QE and CUDA 1.43x slower than QE.

## Density-grid radial tabulation

Tack `c-91299933-63b`, run `7c9750a8dec548d1af10ca458586986d`, A100,
one rank, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`. Before the change,
`nc_vloc_to_gspace` appeared in 236 of 1,061 CUDA wall samples and 33 of
1,054 CPU samples on full222-f. CUDA rebuilds the density grid for each
of twelve strains. CPU spent more time in Davidson subspace operations.

Following QE 7.6 `upflib/vloc_mod.f90:init_tab_vloc`, tabulate only the
smooth integral `I(g) = ∫ r [r V(r) + Z erf(r)] j₀(gr) dr`. For nonzero g
restore `4π [I(g) − Z exp(−g²/4)/g²] / Ω` analytically. The interpolation
node at zero uses the smooth limit, **not** the physical G=0 coefficient,
which retains its separate direct quadrature. The atomic seed uses the
same interpolator for `∫ PP_RHOATOM(r) j₀(gr) dr / Ω` on its full mesh.
Both are even sums of j₀ with the error bound above. For S distinct radii
and M radial points, use O(TM + 16S) instead of O(SM) if T table nodes
fit within S; otherwise keep exact shell quadrature. Stress jets remain
direct. The UPF cutoff unit compares the table with direct quadrature.

All 27 scoped tests and 24 comparisons passed. All four live QE decks
matched the pins exactly after the change. Maximum absolute errors were
8.48e−7 Ha, 8.09e−6 Ha/Bohr and 1.38e−6 eV/Å³ or less. Raw QE output
and comparisons are under `before/` and `samples/` in the same job.

| Deck | Cold QE / CPU / CUDA (s) | Best of three warm QE / CPU / CUDA (s) |
|---|---|---|
| full222-f before | 3.657 / 5.219 / 5.325 | 3.727 / 5.181 / 5.307 |
| full222-f after | 3.789 / 5.077 / 4.028 | 3.715 / 5.060 / 4.013 |
| full222-no-f after | 3.674 / 4.755 / 3.953 | 3.603 / 4.720 / 3.919 |
| gamma-f after | 3.445 / 1.835 / 1.261 | 3.517 / 1.815 / 1.216 |
| gamma-no-f after | 3.464 / 1.774 / 1.144 | 3.385 / 1.782 / 1.174 |

On full222-f, CUDA was 1.32x faster than before and 1.26x faster than CPU.
CPU was 1.02x faster than before. CPU remained 1.36x slower than QE and
CUDA 1.08x slower than QE, so the full-mesh speed targets remain open.

### Round 3: CPU Davidson projection

Tack `c-59a415a8-2ee` (A100, one MPI rank, OMP and OpenBLAS threads
both 1) sampled the conjugated projection in 166 of 1,025 full222-f CPU
stacks. CUDA instead spent 474 of 799 samples in the two stress probe
call sites. This round changes only the CPU subspace products.

For the full complex sphere (the ZGEMM convention of QE 7.6
`Modules/becmod.f90:calbec`), let V = [U W] contain the old and appended
basis columns. H is fixed within one Davidson solve, so U†HU is unchanged.
Compute only V†(HW), complete the opposite triangle by Hermiticity, and
discard the cache at the end of the solve. For N plane waves, S columns and
A additions this costs O(NSA + S²) rather than O(NS²) per expansion.
The contiguous band rows already store column-major V and HV. Rotate them
by the same retained eigenvectors C directly into Ψ = VC and the buffer
for (HV)C − Ψε, without conjugating C or doubling Γ. The residual test,
occupations and observable definitions are unchanged.

| Deck | Cold QE / CPU / CUDA (s) | Best of three warm QE / CPU / CUDA (s) |
|---|---|---|
| full222-f before | 3.714 / 5.107 / 4.033 | 3.631 / 5.031 / 4.022 |
| full222-f after | 3.737 / 4.059 / 4.013 | 3.691 / 4.046 / 4.000 |
| full222-no-f after | 3.556 / 3.701 / 3.947 | 3.535 / 3.719 / 3.910 |
| gamma-f after | 3.384 / 1.768 / 1.219 | 3.431 / 1.754 / 1.200 |
| gamma-no-f after | 3.377 / 1.728 / 1.178 | 3.357 / 1.714 / 1.150 |

On full222-f CPU was 1.24x faster than before but 1.10x slower than QE.
CUDA was 1.01x faster than CPU and 1.08x slower than QE. All 27 scoped
tests, four Davidson step tests and 24 comparisons passed. Maximum errors
against live QE were below 8.48e−7 Ha, 8.09e−6 Ha/Bohr and 1.38e−6 eV/Å³.
Only the cold gamma-no-f QE forces differed from the archived post-change
comparison pins (one printed digit, 5e−9 Ha/Bohr); all warm pins matched.
Raw outputs are in the job's `before/` and `samples/` directories.

### Round 4: one fixed-occupation k sweep

The full222-f baseline in A100 job `c-8f9ba62a-1b9` sampled the two
`pw_stress_from_state` strain call sites in 479 of 814 CUDA wall stacks
(5 ms interval). The CPU profile instead showed Hamiltonian applications
inside Davidson. This change targets only the CUDA stress epilogue.

Use the fixed-Miller derivative above, as in QE 7.6
`PW/src/stres_knl.f90:stres_knl`, with one residual-certified final solve
per k. At fixed occupations the stationary orbital variation vanishes.
For normalized mesh weights w, accumulate

    ρ(r) = Σ_k w_k Σ_n 2 |ψ_nk(r)|²
    W = Σ_k w_k (W_kin,k + W_NL,k) + W_H[ρ] + W_loc[ρ] + W_XC[ρ] + W_ion.

Compute the nonlocal force from the same projected bands before replacing
the value columns with their strain derivatives. Transform the summed
density once, not one density per k: Hartree and XC are nonlinear.
For N_k modes, L columns and B bands, the projection work is
O(Σ_k N_k L B) for a fixed number of derivatives. Reuse O(max_k N_k
(L+B) + LB) scratch, keeping only geometry per sphere and sharing exact
radial shells across the mesh. This removes the twelve strained mesh
solves without changing the SCF, Γ normalization or residual threshold.

One MPI rank, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`; complete
SCF, forces and stress. Raw QE outputs and comparisons are in `before/`
and `samples/` of the same job.

| Deck | Cold QE / CPU / CUDA (s) | Best of three warm QE / CPU / CUDA (s) |
|---|---|---|
| full222-f before | 3.577 / 4.057 / 4.270 | 3.559 / 4.040 / 4.112 |
| full222-f after | 3.670 / 4.054 / 2.568 | 3.559 / 4.057 / 2.581 |
| full222-no-f after | 3.469 / 3.730 / 2.437 | 3.518 / 3.733 / 2.446 |
| gamma-f after | 3.426 / 1.768 / 1.207 | 3.372 / 1.764 / 1.219 |
| gamma-no-f after | 3.306 / 1.716 / 1.213 | 3.257 / 1.715 / 1.212 |

On full222-f CUDA was 1.59x faster than before, 1.38x faster than QE
and 1.57x faster than CPU. CPU remained 1.14x slower than QE.
All 27 scoped tests and 24 comparisons passed. Maximum errors across
both backends versus live QE were below 8.48e−7 Ha, 8.09e−6 Ha/Bohr
and 1.38e−6 eV/Å³. Only cold gamma-no-f QE forces differed from the
archived pins, by 5e−9 Ha/Bohr; all warm observables matched.

### Round 5: CPU Davidson starts by k-point

Tack `c-06c7506a-c18` sampled Davidson inside SCF in 387 of 1,023
full222-f CPU stacks. A single trial buffer previously held the preceding
k-point's coefficients, often with an incompatible plane-wave count.
Following the per-k wavefunction reuse in QE 7.6 `PW/src/c_bands.f90:c_bands`,
the restricted fixed-occupation solve now starts iteration t+1 with
`orth([atomic or kinetic seeds, Ψ_k(t)])`. Each rank swaps its own panels
into the solver in O(1) per point, storing O(Σ_local N_G(k) N_band) complex
numbers. Only the initial span changes: Davidson recomputes H[ρ(t+1)]Ψ,
retains independent seed directions and uses the same residual test.
Final forces and stress still use the separately certified bands.

One MPI rank, one OMP and OpenBLAS thread, A100. Complete wall times:

| Deck | Cold QE / CPU / CUDA (s) | Best of three warm QE / CPU / CUDA (s) |
|---|---|---|
| gamma-f | 3.435 / 1.779 / 1.231 | 3.285 / 1.761 / 1.221 |
| gamma-no-f | 3.262 / 1.722 / 1.185 | 3.270 / 1.716 / 1.112 |
| full222-f | 3.612 / 3.557 / 2.565 | 3.564 / 3.537 / 2.531 |
| full222-no-f | 3.520 / 3.248 / 2.399 | 3.518 / 3.235 / 2.396 |

On full222-f CPU was 1.15x faster than before (4.059 s), but only
1.01x faster than QE, below the 1.20x target. CUDA was 1.41x faster than
QE and 1.40x faster than CPU. All 27 scoped tests and 24 comparisons
passed. Maximum errors versus live QE across both backends were below
8.48e−7 Ha, 8.09e−6 Ha/Bohr and 1.38e−6 eV/Å³. The gamma-no-f warm2
QE forces differed from the pin by 5e−9 Ha/Bohr. Raw outputs are under
`before/` and `samples/` in the job directory.

### Round 6: residual-driven CPU Davidson tolerance

Tack `c-622c156e-420` sampled 897 full222-f CPU stacks: 578 in SCF,
287 in the SCF Davidson call, 190 in XC, 34 in the Hermitian eigensolve
and 132 in the final nonlocal virial. Davidson applied the FFT-based
Hamiltonian to final accuracy even while the input density was changing.
QE 7.6 `PW/src/electrons.f90:electrons_scf` tightens `ethr` as SCF
progresses (`PW/src/c_bands.f90:c_bands`); the live deck starts at
0.01 Ry. Atomiverse instead controls the orbital residual in Hartree.

For restricted fixed occupations let `f = 0.1 tol`, `τ₁ = max(f, 1e-3)`
and `τ_next = max(f, min(τ, 0.02 ‖ρ_out − ρ_in‖₂))` in atomic units.
This costs O(1) using the existing unmixed residual and avoids early
subspace expansions, each requiring two O(N log N) grid FFTs per new
direction. Only a sweep at `τ = f` can pass the density convergence test.
The Hamiltonian, energy functional and independent final-band residual
check for forces and stress are unchanged. Both full222-f solves took
ten SCF iterations.

One MPI rank, one OMP and OpenBLAS thread, A100. Complete wall times:

| Deck | Cold QE / CPU / CUDA (s) | Best of three warm QE / CPU / CUDA (s) |
|---|---|---|
| full222-f before | 3.781 / 3.514 / 2.548 | 3.674 / 3.511 / 2.517 |
| full222-f after | 3.678 / 3.005 / 2.498 | 3.620 / 2.984 / 2.485 |
| full222-no-f after | 3.539 / 2.756 / 2.380 | 3.526 / 2.748 / 2.340 |
| gamma-f after | 3.454 / 1.791 / 1.146 | 3.401 / 1.774 / 1.151 |
| gamma-no-f after | 3.436 / 1.744 / 1.119 | 3.409 / 1.735 / 1.122 |

On full222-f CPU was 1.18x faster than before and 1.21x faster than QE.
CUDA was 1.46x faster than QE and 1.20x faster than CPU. All 27 scoped
tests and 24 comparisons passed. Maximum errors across both backends
versus QE were below 8.48e−7 Ha, 8.09e−6 Ha/Bohr and 1.38e−6 eV/Å³.
All post-change QE samples matched the archived pins exactly. Raw outputs
are in `before/` and `samples/` under job `cb86951648f54423a32a8684d295d71f`.
