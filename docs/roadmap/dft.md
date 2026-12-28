# Density-Functional Theory

Tutorial: [KS](../tutorial/ch05-kohn-sham-dft.md) · [hybrids](../tutorial/ch06-hybrid-dft.md) · [PW](../tutorial/ch08-plane-wave.md) · [GPW](../tutorial/ch09-gpw.md).

Molecular KS shares the Gaussian SCF solver with
[Hartree–Fock](hartree-fock.md). Periodic DFT (plane-wave + GPW) lives in
§4–6. Legend: [Roadmap index](index.md).

The tables retain the historical **`dev`** inventory and its stated scope.
The [scientific regression runner was removed](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/README.md);
the linked case sources and reference outputs are now archives, not executable
checks of the current checkout. Current molecular acceptance runs through
[`benchmarks/scf/bench_rks.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/scf/bench_rks.py) and
[`benchmarks/scf/bench_uks.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/scf/bench_uks.py), using live
PySCF and the public Python methods. Historical marks below do not substitute
for current benchmark results.

The [periodic acceptance campaign](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/README.md)
runs the archived PBE-family inputs against live QE 7.6 and CP2K 2026.2.
The PW campaign also includes skew H₂O with H GTH and O NC-UPF.
It compares energy, every force component and six PW or three GPW stress
components through the public CPU methods at the original tolerances.

For the automatic GPW multigrid ladder, CP2K 2026.2
(`c92cc08`) printed 162, 54, 18 and 6 Ha at a 324 Ry cutoff with four
levels and the default progression factor. With a 320 Ry cutoff, three levels
and a factor of 2.5, it printed 160, 64 and 25.6 Ha. The CPU grid-construction
unit reproduces both ladders in Ry. With one 80 Ry grid, CP2K converged
to −1.158385101259486 Ha for H₂ with the factor omitted or set to 0, 0.5
or 1. The native grid builder returns the same grid in each case. With two
levels, both programs reject a factor of 1 because the cutoffs coincide.
With one 384 Ry grid and an explicit factor of 1, the public CPU and CUDA
methods also passed the two-k-point UKS H₃ comparison. Across both methods
and their cold and warm runs, the maximum errors against CP2K were
3.86×10⁻⁸ Ha in energy, 1.74×10⁻⁶ Ha/Bohr across nine force components,
and 1.54×10⁻⁹ Ha/Bohr³ across the three diagonal stresses (GH200 job
5955909, Atomiverse `ad618aa4c`, campaign `f570bcc3b1974c3b9a6616b426ad4b3e`).
[Single-grid H₃ input](https://github.com/MolCrafts/Atomiverse/blob/ad618aa4c58a9af1768de1f84f2388d570ba9f12/benchmarks/periodic/fixtures/h3-uks-kpoints-pbe.inp).

The H₂ periodic benchmark varies the progression factor at fixed cutoff and relative cutoff to test the effect on
energy, all forces and diagonal stress.
[Grid unit](https://github.com/MolCrafts/Atomiverse/blob/dev/tests/cpu/gpw/internal/test_multigrid.cpp)
· [CP2K grid controls](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT/FORCE_EVAL/DFT/MGRID.html).

With an empty MGRID section, CP2K 2026.2 used four levels starting at
280 Ry, a progression factor of three and a 40 Ry relative cutoff. The final
H₂ grid assignment counts were 194, 162, 265 and 8. The converged reference
energy was −1.136712286026673 Ha. The H₂ benchmark constructs the CPU and
CUDA methods with `GpwDft{kinds, xc}` to exercise all four defaults. Both
passed the energy, force and diagonal stress comparisons on GH200.
[H₂ input with default grid controls](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/fixtures/h2-rks-implicit-multigrid-pbesol.inp).

For periodic H₂ PBEsol, CP2K 2026.2 (`c92cc08`) selected 384 Ry for the
density grid when the input requested 500 Ry and listed 384, 144 and 72 Ry
at a relative cutoff of 96 Ry. The public CPU and CUDA methods used
`GpwDft{kinds, 384.0, xc, {144.0, 72.0}}` with `rel_cutoff = 96.0`.
GH200 job 5956310 at Atomiverse `867b8de04` ran four H₂ grid settings.
All 24 cold and warm invocations passed. For the explicit list, the largest
errors against CP2K across both native methods were 6.55×10⁻¹⁰ Ha in
total energy, 1.20×10⁻⁸ Ha/Bohr across six force components and
6.45×10⁻¹⁰ Ha/Bohr³ across the three diagonal stresses. CUDA also matched
the AArch64 CPU in each component within the same tolerances. The campaign
ID is `46bdd618095344248c34536a6a9cc787`.
[Manual-grid H₂ input](https://github.com/MolCrafts/Atomiverse/blob/867b8de04e1bfa7a434aad6660a0ce92ea35f316/benchmarks/periodic/fixtures/h2-rks-manual-multigrid-pbesol.inp).

Across the five automatic-grid inputs (three H₂ settings, Si₄ and H₃),
the CPU grid constructor matched CP2K on all 48 axis lengths across the
grid levels. The earlier even-length rounding differed on 27 of them.
For H₂ with an empty MGRID section, the grids run from 64 × 60 × 54 to
15 × 12 × 12. CPU transfer of the highest sine mode on a 15-point axis
passed in both directions at an absolute tolerance of 1e−12.
[Grid and transfer units](https://github.com/MolCrafts/Atomiverse/blob/dev/tests/cpu/gpw/internal/test_multigrid.cpp).

For three H₂ inputs and a fourth cell at an FFT size boundary, the CPU grid
constructor matched CP2K on all 252 axis and level counts under ±0.001 Bohr
diagonal cell displacements. At an x edge of 12.015348539025 Bohr with
default MGRID settings, the finest x grid grew from 64 to 72 points on
expansion and stayed at 64 on compression. For the 12 Bohr H₂ cell, CP2K's
xx stress at the benchmark's relative strain of ±0.002 differed from its
built-in numerical stress by 5.34×10⁻⁷ Ha/Bohr³. These stress values come
from CP2K. For the empty MGRID input, the largest diagonal stress error
against CP2K was 5.34×10⁻⁷ Ha/Bohr³ for both native methods on GH200.

The CPU GGA gradient and divergence now compute wavevectors from the current
cell during the FFT traversal. On a 75 × 60 × 45 grid, 32 changes of cell
length raised the old process peak by 73,280 KiB after warmup. The revised
kernel stayed at its warmup peak when the probe was repeated. For a plane wave on the
highest odd x and z modes, the largest absolute gradient and Laplacian
errors were below 1.4×10⁻¹² and 1.9×10⁻¹¹ in atomic units.

For the H₂ ladder at 384, 192 and 96 Ry, CP2K kept 289 assignments on the
coarsest grid when a primitive pair required 96 Ry plus 1.5×10⁻⁶ Ry.
At 2.5×10⁻⁶ Ry above the cutoff, 32 of those assignments moved to the
middle grid. The Atomiverse CPU product builder selected the same levels
for the pair of 0.4852531032 Bohr⁻² Gaussian exponents.

The four inputs with explicit density and relative cutoffs gave the following independent
CP2K 2026.2 reference values. At fixed 384 Ry cutoff and 96 Ry relative cutoff,
changing the H₂ progression factor shifted 176 assignments off the coarsest
level while changing the total energy by only 2.33 × 10⁻¹¹ Ha. The benchmark
therefore checks every printed level cutoff and the relative cutoff as well as
the observables.

For the H₂ PBEsol ladder at 384, 192 and 96 Ry, CP2K 2026.2 assigned
all 557 Gaussian products to the 96 Ry grid when `REL_CUTOFF` was 0,
−1 or 10⁻⁶ Ry. All three inputs gave −1.136460231705785 Ha in the
energy-and-force calculation, with identical printed forces and diagonal
stresses. The native grid-selection unit places every tested product on
the coarsest grid at zero and negative relative cutoff. On GH200, AArch64 CPU and CUDA reproduced the three CP2K results
(job 5959919, commit `a4ed93a9f`). Across all cold and warm runs the
largest errors were 1.00×10⁻⁶ Ha in energy, 5.89×10⁻⁶ Ha/Bohr in a
force component and 5.15×10⁻⁹ Ha/Bohr³ in a diagonal stress.
[Zero-cutoff H₂ input](https://github.com/MolCrafts/Atomiverse/blob/41a28f0c8/benchmarks/periodic/fixtures/h2-rks-zero-relative-multigrid-pbesol.inp)
· [Small positive cutoff](https://github.com/MolCrafts/Atomiverse/blob/41a28f0c8/benchmarks/periodic/fixtures/h2-rks-small-relative-multigrid-pbesol.inp).

For the Si₄ and H₃ multigrid inputs, the Atomiverse CPU k-point sampler and
CP2K both returned (0, 0, −¼) and (0, 0, ¼) with weights of ½. The
Atomiverse H and Si basis lookups reproduced every exponent and contraction
coefficient in the corresponding CP2K release entries. The GTH-PBE-q1 and
GTH-PBE-q4 lookups also matched the valence charges, local parameters and
nonlocal projector channels.

| CP2K input | Grid assignments, finest first | Total energy [Ha] |
| --- | --- | ---: |
| [H₂, factor 2](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/fixtures/h2-rks-multigrid-pbesol.inp) | 192, 76, 289 | −1.136716862031935 |
| [H₂, default factor 3](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/fixtures/h2-rks-default-multigrid-pbesol.inp) | 268, 176, 113 | −1.136716862055191 |
| [Si₄, two k points](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/fixtures/si4-rks-kpoints-multigrid-pbe.inp) | 4571, 4948, 26946 | −15.348165487667460 |
| [H₃ UKS, two k points](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/fixtures/h3-uks-kpoints-multigrid-pbe.inp) | 308, 234, 701 | −1.612321967440717 |

For the four inputs above, the CPU grid constructor reproduced CP2K's point
counts on every axis and level. In the default H₂ cell (12 × 11 × 10 Bohr),
the three FFT grids are 75 × 72 × 64, 45 × 40 × 40 and 25 × 24 × 24.
At a cutoff ratio of four the ordinary grids are 75 × 72 × 64, 40 × 36 × 32
and 20 × 18 × 15. Enabling `COMMENSURATE` gives 80 × 72 × 64, 40 × 36 × 32
and 20 × 18 × 16 in the same cell.
[Grid construction unit](https://github.com/MolCrafts/Atomiverse/blob/dev/tests/cpu/gpw/internal/test_multigrid.cpp).

The x86 CPU grid initializer (`c1444406f`) matched CP2K 2026.2
(`c92cc08`) on 5,632 orthorhombic inputs. The comparison called CP2K's
installed `pw_grid_init_setup` and covered three-level ordinary grids and
one to ten commensurate levels. Every one of the 89,088 axis dimensions
matched, including all 81 default FFTSG lengths from 2 to 1024. At 4 Ry,
changing one cell length from 25.13274122871834 to 25.13274122871835 Bohr
changed that axis from 15 to 18 points in both programs.
[CP2K grid initializer](https://github.com/cp2k/cp2k/blob/c92cc08/src/pw/pw_grid_info.F)

The independent x86 CTest run passed all 25 multigrid units on the automatic
branch (`a4ed93a9f`), all 27 on the manual branch (`99d1e8dae`), and all 29
on the commensurate branch (`c1444406f`). Each build included the FFT unit cases.

GH200 jobs 5952956 (automatic), 5956310 (manual) and 5956311
(commensurate) also repeated shared inputs. Pairing the same program,
physical settings and cold or warm phase gave 70 comparisons, including
the CP2K repeats. Across the Atomiverse AArch64 CPU and CUDA comparisons,
the largest changes between builds were at most 7.11×10⁻¹³ Ha in energy,
2.70×10⁻⁷ Ha/Bohr in any atomic force component and 5.72×10⁻¹¹ Ha/Bohr³
in any diagonal stress component.

For the periodic H₂ PBEsol cell of 12 × 11 × 9.4 Bohr, CPU and CUDA
`GpwDft` with `commensurate = true` use nested grids of 80 × 72 × 60,
40 × 36 × 30 and 20 × 18 × 15 at 384, 96 and 24 Ry. Job 5956311
compared cold and warm runs of Atomiverse `63bd02471` with CP2K 2026.2
(`c92cc08`) on a GH200 node. Maximum absolute differences cover all six
atomic force components and the xx, yy and zz stress components.
[CP2K input](https://github.com/MolCrafts/Atomiverse/blob/63bd02471e72aca6a759e73520454c557889338b/benchmarks/periodic/fixtures/h2-rks-commensurate-multigrid-pbesol.inp).

| H₂ comparison | Energy [Ha] | Force [Ha/Bohr] | Diagonal stress [Ha/Bohr³] |
| --- | ---: | ---: | ---: |
| AArch64 CPU vs CP2K | 2.27×10⁻¹⁰ | 5.63×10⁻⁸ | 6.75×10⁻¹⁰ |
| CUDA vs CP2K | 6.61×10⁻¹⁰ | 1.50×10⁻⁸ | 6.83×10⁻¹⁰ |
| CUDA vs AArch64 CPU | 4.34×10⁻¹⁰ | 7.12×10⁻⁸ | 1.85×10⁻¹¹ |

Across the periodic GPW campaign (`39a16d5eb0804535a92a55bafd60f00a`),
all 53 required input/program combinations passed in both cold and warm
runs. These covered 18 inputs on the AArch64 CPU and 17 on CUDA, with
CP2K references for all 18.

In the automatic MGRID scientific acceptance campaign, job 5952956 ran
Atomiverse `6fb522714` and CP2K 2026.2 (`c92cc08`) on
the same GH200 node. Campaign `889060dab656436187ac53c82392b5d9` passed
all 14 required combinations of input and program, with 28 cold and warm
samples. The AArch64 CPU method covered all five inputs. The CUDA method
covered the three restricted H₂ inputs and restricted two-k-point Si₄.
The two-k-point spin-polarized H₃ multigrid calculation ran on the CPU.

The table reports maximum absolute errors against CP2K over both invocations,
every atomic force component and the xx, yy and zz stresses. The H₂ rows
also take the maximum over the factor-two, default-factor and empty-MGRID
inputs. The limits were 5×10⁻⁶ Ha, 5×10⁻⁵ Ha/Bohr and 5×10⁻⁵ Ha/Bohr³.

| Input | Atomiverse method | Energy (Ha) | Force (Ha/Bohr) | Diagonal stress (Ha/Bohr³) |
| --- | --- | ---: | ---: | ---: |
| H₂, three grid settings | AArch64 CPU | 2.06×10⁻¹⁰ | 1.05×10⁻⁸ | 5.34×10⁻⁷ |
| H₂, three grid settings | CUDA | 9.17×10⁻¹⁰ | 4.68×10⁻⁸ | 5.34×10⁻⁷ |
| Si₄, two k points | AArch64 CPU | 2.05×10⁻⁶ | 4.93×10⁻⁸ | 3.54×10⁻⁸ |
| Si₄, two k points | CUDA | 2.05×10⁻⁶ | 4.94×10⁻⁸ | 3.54×10⁻⁸ |
| H₃ UKS, two k points | AArch64 CPU | 3.86×10⁻⁸ | 1.42×10⁻⁶ | 1.54×10⁻⁹ |

Across all four CUDA inputs, the differences from the corresponding CPU
samples were at most 7.80×10⁻¹⁰ Ha, 4.01×10⁻⁸ Ha/Bohr and 1.20×10⁻¹¹
Ha/Bohr³. Independent x86-64 measurements are recorded below.
[Benchmark inputs and reproduction commands](https://github.com/MolCrafts/Atomiverse/blob/6fb522714265fa2ba43193958e979584b7234e17/benchmarks/periodic/README.md).

### Γ-centered two-point GPW sampling

For a full 1 × 1 × 2 mesh, CP2K 2026.2 selects fractional z coordinates
−¼ and ¼ on the ordinary mesh, and 0 and ½ on the Γ-centered mesh. Each
point has weight ½. Centering raised the CP2K total energy by 0.0266842733
Ha for displaced Si₄ RKS and by 5.29×10⁻⁷ Ha for H₃ UKS. For H₃,
the changes in all forces and diagonal stresses were also below the
acceptance tolerances. The native sampler has a separate coordinate
and weight check against the CP2K output.

The table gives maximum absolute differences over the cold and warm runs
of each centered case on GH200 (job 5957795, `5c78135f2`). Force
errors include every atom and Cartesian component. Stress errors cover xx,
yy and zz. The ordinary native cases in this job stopped while reading
the benchmark input. Commit `54d09744f` fixes the end-of-input check.
The rerun at `647de20b3` (job 5959146) completed all 24 cold and warm
calculations on ordinary and centered meshes. Across AArch64 CPU and CUDA,
the maximum errors against CP2K were 1.91×10⁻⁶ Ha in energy,
3.16×10⁻⁶ Ha/Bohr in force and 3.08×10⁻⁸ Ha/Bohr³ in diagonal stress.

| Centered input | Comparison | Energy (Ha) | Force (Ha/Bohr) | Diagonal stress (Ha/Bohr³) |
| --- | --- | ---: | ---: | ---: |
| Si₄ RKS | CPU vs CP2K | 1.90×10⁻⁶ | 2.36×10⁻⁷ | 2.94×10⁻⁸ |
| Si₄ RKS | CUDA vs CP2K | 1.90×10⁻⁶ | 2.36×10⁻⁷ | 2.94×10⁻⁸ |
| Si₄ RKS | CUDA vs CPU | 1.14×10⁻¹³ | 4.39×10⁻¹⁵ | 1.64×10⁻¹⁴ |
| H₃ UKS | CPU vs CP2K | 3.86×10⁻⁸ | 1.31×10⁻⁶ | 1.14×10⁻⁹ |
| H₃ UKS | CUDA vs CP2K | 3.82×10⁻⁸ | 3.15×10⁻⁶ | 2.72×10⁻⁹ |
| H₃ UKS | CUDA vs CPU | 3.27×10⁻¹⁰ | 1.84×10⁻⁶ | 1.58×10⁻⁹ |

[Centered Si₄ input](https://github.com/MolCrafts/Atomiverse/blob/5c78135f21ffc7683eb4bf9cd1d49473665a98eb/benchmarks/periodic/fixtures/si4-rks-centered-kpoints-pbe.inp)
· [Centered H₃ input](https://github.com/MolCrafts/Atomiverse/blob/5c78135f21ffc7683eb4bf9cd1d49473665a98eb/benchmarks/periodic/fixtures/h3-uks-centered-kpoints-pbe.inp).

### Inversion reduction on a four-point GPW mesh

For H₃ UKS on a Γ-centered 1 × 1 × 4 mesh, CP2K 2026.2
(`c92cc08`) gave −1.612321702875144 Ha with both `FULL_GRID T` and
`INVERSION_SYMMETRY_ONLY T` with `SYMMETRY T` and `FULL_GRID F`.
The reduced mesh retained z = −¼, 0, ½ with weights ½, ¼, ¼.
All nine atomic force components and the three diagonal analytical stresses
agreed at CP2K's printed precision. GH200 job 5961822 (`8a8424d7c`) completed all 12 cold and warm
calculations for the full and reduced meshes. Across AArch64 CPU and CUDA,
the largest errors against CP2K were 3.86×10⁻⁸ Ha in energy,
3.01×10⁻⁶ Ha/Bohr in force and 2.57×10⁻⁹ Ha/Bohr³ in diagonal stress.

### Independent x86-64 CPU acceptance

Each Quickstep GPW feature branch was also run on x86-64 CPU against CP2K
2026.2 (`c92cc08`). Each run was a cold and a warm calculation of every
required case on that branch. All samples were within the limits:
5×10⁻⁶ Ha in energy, 5×10⁻⁵ Ha/Bohr in each force component and
5×10⁻⁵ Ha/Bohr³ in each diagonal stress. The table gives the largest CPU
error against CP2K.

| Feature | Job | Commit | Samples | Energy (Ha) | Force (Ha/Bohr) | Diagonal stress (Ha/Bohr³) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| automatic MGRID | 5980843 | `03edf6817` | 32 | 2.04×10⁻⁶ | 5.89×10⁻⁶ | 5.34×10⁻⁷ |
| manual MGRID | 5980846 | `788e185e9` | 28 | 9.98×10⁻⁷ | 5.89×10⁻⁶ | 5.34×10⁻⁷ |
| COMMENSURATE and full periodic GPW | 5980848 | `1043660a4` | 84 | 2.04×10⁻⁶ | 5.89×10⁻⁶ | 5.34×10⁻⁷ |
| Γ-centered sampling | 5980850 | `d19fedbec` | 16 | 1.90×10⁻⁶ | 1.41×10⁻⁶ | 3.08×10⁻⁸ |
| explicit k-point weights | 5981415 | `754324648` | 12 | 3.85×10⁻⁸ | 1.35×10⁻⁶ | 4.41×10⁻⁸ |
| inversion reduction | 5980859 | `bd6301e49` | 8 | 3.86×10⁻⁸ | 1.16×10⁻⁶ | 1.16×10⁻⁹ |

Historical CPU validation on 2026-10-25 passed 1785
unit tests and all 68 enabled regression cases (301 sections at their declared
thread widths), plus the relocated installed XC extension project. Affected
PW cases were rechecked after the final repair; unchanged cases retain their
accepted results. CUDA was not rerun. Energy, forces and stress have separate
coverage; a ✓ remains limited to the systems, quantities and settings in its
cited case. Passing an existing check does not close the qualification gaps below.

The CPU NC-extension repair was rechecked on 2026-10-26: 1817 unit tests and
14 affected regression cases (63 sections, maximum 26.5 s per section) passed.
The 50 Python PW tests and all five modes of the relocated independent NC
project passed, along with its three required modes on a fresh minimal
PW+Evaluate installation. This is a scoped recheck, not a new run of all 68 cases.
CUDA was not rerun.

## Execution checklist

This is the working queue for autonomous design, implementation, validation
and optimization. Work on the highest-priority item whose dependencies are
ready; CPU and CUDA proceed independently when a hardware queue is pending.
The capability tables below retain their narrower evidence scopes.

An item is checked only for its stated backend and envelope after its required
checks pass. Source implementation, compilation, native numerical acceptance
and external-engine qualification are recorded separately. A queued job is
unfinished. Preserve failed runs and original numerical gates; extend a check
when a physical boundary is missing, rather than dropping the failed setting.

For each item: inspect the public contract and accepted state ownership;
implement the smallest complete vertical slice; run primitive and public-method
checks appropriate to it; compare energy, full forces and supported stress
against an independent reference; record convergence, settings, native outputs
and source/binary hashes. Profile accepted calculations before optimizing;
remeasure with the same physical settings and retain their numerical gates.
Complete-method solves stay outside unit tests; `regressions/` checks them against
physical principles.

**P0 — finish current numerical acceptance**

- [x] `nc-projector-normalization`: twenty normalization-dependent amplitude
  skips now use exact-zero semantics across setup, CPU/CUDA Hamiltonians,
  forces and response. The original beta -> a beta, D -> D/a^2 controls
  dropped a 0.187354647692 Ha nonlocal term to zero at a=1e9 or1e-35;
  the repaired finite controls recover H*C, full forces and strain terms.
  Actual CPU/CUDA H*C, Sternheimer and selected finite-q response checks
  pass. Five of thirteen response screen sites have direct numerical
  coverage; the remaining edits retain compilation/algebraic coverage,
  not a new Hessian qualification. Arbitrary exponent ranges remain limited
  by representable intermediates.
- [x] `pbe-cpu`: shared PBE-family parameters, point/gradient checks and
  public fixed/FD PW checks; final CPU run passes 39 units and 16 cases.
- [x] `gpw-stage-reference`: correct periodic images and Gaussian-tail
  support without changing production kernels or gates; all ten native
  GH200 stage tests pass, including the five previously failed comparisons.
- [x] `pw-cuda-acceptance`: native post-refactor fixed/FD, move/reuse,
  standalone and nested lifecycle/accumulation, original stress baselines,
  and existing actual-QE Si₂ energy/full-force pin. The unused queued job
  4521991 is superseded by combined PW/GPW acceptance directly on reusable
  GH200 allocation 4522779. The scoped envelope passes 72 units, three moved
  full-SCF cases, 16 fixed/FD model cases, four nested branches and the existing
  actual-QE Si₂ energy/full-force pin.
- [x] `pbe-pw-periodic-oracles-cpu`: six actual QE 7.6 references for
  PBEsol/revPBE/RPBE × Si₂ RKS/skew H₃ UKS at Γ with FD smearing. Absolute
  Mermin energy, every force and six numerical strain-FD stress components
  pass the original gates.
- [x] `pw-pw86pbe` CPU and CUDA accuracy at Γ with FD smearing. Si₂ RKS and skew
  H₃ UKS pass live QE 7.6 Mermin energy, every force component and all six
  analytic stress components, including matched PBE controls
  ([pins and method](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pbe-family/REFERENCE.md#pw86pbe-and-pbe-against-qe-76)).
  Behaviour changes carried with it: CPU spin XC uses the restricted path's
  2048-point block partition and ordered virial reduction; the CUDA collinear
  FD SCF reuses each spin's stashed Ritz vectors for the density on every
  k-mesh instead of re-solving; the CUDA Ritz cache is per spin; the CUDA
  frozen XC virial reduces six symmetric entries with CUB block reductions;
  Fermi–Dirac occupations follow QE's 200 cutoff while the entropy keeps
  QE's 36 cutoff, and all smearing bisections allow 300 steps;
  non-finite `degauss` is rejected; `calc_forces()` then `calc_stress()` at an equal
  geometry and settings reuse the first call's final state.
- [x] `pw-periodic-d3`: PBE-D3 zero and BJ damping, with optional ATM three-body
  term, on CPU and CUDA PW (`pw::D3` passed to the `PW` constructor). Energy,
  every force component and six analytic stress components pass QE 7.6 on 18
  Γ decks (14 with D3; water, dense, two-H and skew-cell geometries, H and O
  only), totals and D3-only differences
  ([pins and method](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/periodic-dispersion/REFERENCE.md)).
  The D3 reference tables now live once in `core/dispersion` and serve GPW,
  molecular SCF, semiempirical and PW. Behaviour changes carried with it:
  none outside dispersion (the PR's solver changes were not merged).
- [x] `pw-periodic-d2`: Grimme D2 on CPU and CUDA PW (`pw::D2` passed to the
  `PW` constructor: s6, cutoff and optional per-element C6/R0), one more
  alternative of the D3 dispersion term with the same lattice images,
  publication, forces and stress. Energy, every force component and six
  stresses pass QE 7.6 on 9 Γ decks (skew H₂O with explicit O/H parameters:
  off, on, half scale, short and long cutoffs, O self images only, nothing
  within the cutoff; displaced skew SiC off/on), totals and D2-only
  differences ([pins and method][pw-d2]). The Grimme 2006 C6/R0 table
  (Z = 1..86, QE `mm_dispersion.f90` values) lives in `core/dispersion` next
  to D3. Python CPU PW takes `dispersion=atomiverse.pw.D2(...)`.
  Behaviour changes carried with it: the C
  GTH-PBE-q4 potential row (Krack 2005, CP2K `GTH_POTENTIALS`); none in the
  solvers (the PR's CUDA Davidson Ritz restart was not merged).
- [x] `pw-nlcc`: scalar NC nonlinear core correction (XML UPF `PP_NLCC`)
  on CPU and CUDA PW. XC sees ρ + ρ_c (half the core per spin), the double
  counting stays valence; the core transform uses the shared `RadialTable`
  with QE's 10 Bohr mesh cut, and the core force and strain term follow QE
  `force_cc`/`stres_cc`. Displaced Si₂ PBE at Γ, restricted FD and fixed
  collinear spin, each with the core and its core-free control, pass QE 7.6
  energy, −TS, every force and six stresses, totals and on − off core
  effects ([pins and method][pw-nlcc]). CUDA forces need the closed-form
  frozen-functional slice (Γ RKS fixed/FD, collinear Γ fixed/FD, restricted
  FD on k meshes) and otherwise reject NLCC forces; stress outside it is
  strain FD. Not supported: positional UPF v1 cores, DFPT response.
  Behaviour changes carried with it: the CUDA collinear double counting
  is the G-space Parseval sum for LSDA too (was the real-space sum; equal to
  roundoff); UPF header flags also accept QE's `.false.` spelling. The PR's solver changes (PBE-only CPU
  predictor, zgemm Davidson, device Davidson/Jacobi/Pulay rewrite,
  `calc_forces(frame, with_stress)`) were not merged.
- [x] `pw-nc-f-projectors`: scalar NC f projectors (l = 3) on CPU and
  CUDA PW, as one more channel of the KB projector, force and stress path
  (shared `RadialTable` radial transforms; one host/device real solid
  harmonic table through l = 3 with the (−i)^l phase,
  `cpu/planewave/internal/projector_harmonics.h`). Displaced skew Si₂ with
  an ONCVPSP potential carrying two f projectors and its f-free control,
  PBE fixed occupations at Γ and on the full 2³ mesh, pass QE 7.6 energy,
  every force and six stresses, totals and f − control effects
  ([pins and method][pw-nc-f]). Atomic orbitals with l = 3 seed the
  Davidson subspace. Not supported: l ≥ 4, f channels in GTH rows.
  Behaviour change carried with it:
  - the local-potential transform (every G, including G = 0) integrates
    QE's `msh` prefix, the first mesh point beyond 10 Bohr rounded down to
    odd (`NcPotentialData::cutoff_points`, shared with the NLCC core); this
    changes every NC species whose mesh extends past 10 Bohr.
  The PR's solver changes (incremental zgemm Davidson, restricted SCF
  tolerance schedule and warm start, per-species radial tables across k,
  BLAS nonlocal force rewrite, multi-k CUDA frozen analytic stress) were
  not merged.
- [x] `pw-cpu-multispecies`: assemble NC providers by element on the
  CPU PW operator path. The skew PBE H₂O benchmark combines H GTH with
  O NC-UPF and checks energy, all nine forces and all six stresses against
  live QE 7.6 under the existing PW tolerances.
- [x] `pbe-pw-periodic-oracles-cuda`: the same six independent references
  pass on GH200, including nonzero thermal and collinear-spin states.
- [x] `pw-cuda-multispecies`: GH200 uses the CPU element assignment and
  NC radial tables for both builtin provider types. Skew PBE H₂O and all
  six original PW periodic cases pass the same QE 7.6 energy, full-force
  and six-component stress gates on cold and warm runs. All 81 CUDA PW
  unit tests pass in GH200 job 5143898.
- [x] `pbe-gpw-periodic-oracles-cpu`: qualify the actual CP2K 2026.2
  PBEsol/revPBE/RPBE Γ RKS references after repairing Gaussian-core overlap.
  Absolute energy, every force and supported diagonal stress pass their
  unchanged gates after the core correction.
- [x] `pbe-gpw-periodic-oracles-cuda`: the same independent GPW gates
  pass natively on GH200.
- [x] `pbe-gpw-uks-periodic-oracles-cpu`: four actual CP2K 2026.2
  PBE/PBEsol/revPBE/RPBE H3 Gamma UKS references (alpha2/beta1), with
  matched grids, basis and CORE_PPL GRID. Absolute energy, all nine forces
  and three supported diagonal stresses pass unchanged independent gates;
  the current CPU envelope also passes 233 units and existing Driver/MPI
  checks. This does not qualify empty-beta boundary derivatives or shear.
- [x] `pbe-gpw-uks-periodic-oracles-cuda`: the same four actual CP2K
  Gamma H3 UKS references pass on GH200 with unchanged absolute E/full-F/
  diagonal-stress gates, after coupled-spin DIIS and residual control.
- [x] `gpw-gaussian-core-overlap`: include the missing short-range correction
  between Gaussian ionic cores in every supported CPU/CUDA energy, full-force
  and cell-strain path. Actual CP2K 2026.2 H₂ references expose a
  `5.338928237e-6` Ha energy term and an `8.0368611e-5` Ha/Bohr x-force
  correction; the original independent gates currently fail. Preserve those
  runs, periodic/self-image counting and controlled tails, then verify ionic
  and strain derivatives and repeat the unchanged independent gates.
  The repaired scoped envelope passes 188 CPU units, 46 native CUDA units,
  29 x86 host guards, existing Driver/MPI/physical differences and both new
  three-case independent CP2K matrices. Maximum E/full-F errors are below
  `7e-10` Ha / `8e-9` Ha/Bohr; original failed runs remain failed.

**P1 — unify GPW execution and complete the periodic foundation**

- [x] `gpw-cpu-ot-driver`: route all six existing OT outer paths
  through the method's typed-stage Driver; preserve line searches, DIIS
  polish and total iteration budget. Preserve user stages/criteria across
  paths and moves. Require Γ RKS/UKS and supported multi-k physical checks,
  force/energy consistency, reuse and nested lifecycle checks. Allocation
  4522778 passes 180 units, the 11-case Driver matrix, four one/two-rank
  k-point comparisons, eight physical preflights and the retained CP2K water
  gates.
- [x] `gpw-cuda-driver-frame`: use `Driver<gpw::Phase>` for Γ RKS
  SG/MG, Γ UKS and multi-k RKS; remove public atom-list/cell/free-function
  entry points. Require one reference SCF per derivative call, real standalone
  Frame, borrowed parent Backend/Frame/stream, request preservation, nested
  accumulation, move/exception/reuse checks and unchanged physical gates.
  GH200 allocation 4522779 passes 41 units, all four complete Driver cases
  and four public PBE-family twins. The initial lifecycle-check count failure
  is retained; only its diagnostic expectation changed, with the production
  archive byte-identical.
- [ ] `gpw-propagator-mount`: migrate remaining `GPWEvaluator` consumers
  together with CPMD/XL/second-generation electronic propagation state;
  preserve each propagator's accepted-history and zero-SCF contracts.
- [x] `gpw-cuda-gamma-uks-pbe`: single-grid PBE/PBEsol/revPBE/RPBE
  through the existing typed Driver and Frame. Coupled alpha/beta DIIS
  matches the CPU algorithm; explicit positive finite `residual_tol` retains
  its old 1e-5 production default. All eight strict H3/empty-beta complete
  Driver cases pass at residual 1e-9 and original H3 100/H2 200 budgets,
  including nested request/stream/exception/retry checks. The scoped current
  envelope passes 233 CPU units, 131 distinct native CUDA units, 30 x86 host
  guards, original public gates and both actual CP2K UKS matrices. Five new
  coupled-DIIS primitives also pass memcheck with zero errors/leaks. UKS
  forces remain host-assembled; empty-beta parity does not qualify XC floor
  derivatives.
- [ ] `gpw-cuda-semilocal-depth`: extend UKS to multigrid and larger Bloch
  meshes. Job 5956311 covers the single-grid, two-k-point H₃ PBE case with
  energy, every force and the three diagonal stresses against CP2K 2026.2.
  Three-grid H₃ has a CPU result and remains open on CUDA.
- [x] `xc-spin-domain-derivatives` — On CPU and CUDA the opt-in PBE
  endpoint `PbeEndpoint::LowDensity` matches LibXC 7.2.2 for all
  56 points in both threshold modes and both projected Fourier fields in
  [`scf/xc_spin_domain`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/xc_spin_domain). Each component passes at 1e-12
  absolute or relative error with exact structural zeros. The default
  native operator differs at 44 points in each mode, including all six dense
  cases. For the zero-gradient negative-beta probe, its potential is −0.2479758895 Ha
  and the raw energy slope is −0.0309003897 Ha. GPW retains its prepared
  native operator.
  The CUDA selector applies only to the FP64 polarized PBE grid
  `xc_pbe_spin_grid`. PBEsol and revPBE use native endpoints.
  CUDA reproduces both local potentials and all six flux components for
  the signed point deck under both policies. On the separate periodic H2
  triplet in the same archive, CPU and CUDA match the CP2K 2026.2 energy
  and each other’s eight canonical levels with tight screening and residual
  convergence. The historical empty-beta levels reproduce to published
  precision with the earlier raw grid evaluator. Current GPW prepares
  the densities before evaluation. With screening at 1e-14, the recovered
  case passes the CP2K energy and CPU/CUDA level checks.
  [Contract and compatibility study](../developer/xc-spin-domain.md).
- [x] `gpw-cuda-scf-control`: [periodic GPW](../tutorial/ch09-gpw.md#periodic-gpw-on-cuda)
  evaluates energy, residuals, DIIS and stopping criteria on the GPU for
  Γ RKS, coupled Γ UKS and multi-k calculations. The driver keeps at most
  two chunks of four iterations in flight and reports the first terminal
  iteration. SCF setup rejects host-only criteria and extra phase
  components. All 27 CPU/CUDA pairs passed the CP2K 2026.2
  checks. Multigrid force and stress differences above 1e−9 relative
  stayed within the corresponding CPU replay ranges.
- [ ] `gpw-cuda-residency`: implement device cold start, retain SCF grid
  and density data on the device for force paths that still re-upload them,
  and eliminate remaining multi-k setup, payload and stress transfers.
- [x] `gpw-cuda-gamma-force-handoff`: Γ RKS single-grid calculations use
  the accepted SCF density for the energy and potentials. Force assembly
  uses the occupied projector P and energy-weighted density matrix W from
  the final physical Hamiltonian. The GPU contracts the AO Pulay terms
  with precomputed derivative tables and reuses the resident potentials
  without re-upload. Native acceptance passes 45 units, four Driver cases, four
  public PBE-family twins and five p-shell water cases (90 force lanes).
  Captured H2D is zero; only the 4-byte eigensolver status and independently
  proven 8-byte vendor matrix-norm scalar return to the host. Memcheck reports
  zero errors/leaks. This does not close UKS/MG/k force, cold setup or stress
  residency.
- [x] `pw-analytic-stress-cpu-components`: closed-form Ewald and XC
  six-component virials plus NC radial/Cartesian projector and local-potential
  derivatives. All 37 component tests pass, including independent discrete
  energy strain differences, shear and rotations. Existing energy/potential
  laws and the public numerical total-stress path are preserved. The broader
  current CPU envelope passes 233 units and actual QE/CP2K comparisons.
- [x] `pw-analytic-stress-cpu-gamma-fixed-lsda`: the public Gamma RKS,
  fixed-occupation LSDA path now assembles all six closed-form tensor entries
  from one final-band ensemble, with no strained band solves. Force/stress
  combined requests share that one unstrained sweep and derivative Ewald
  object, and preserve accepted SCF metadata. Public run/forces/stress and a
  nested combined call pass the actual QE VWN5 E/full-F/six-stress gates,
  real Frame/metrics/criterion checks and one SCF lifecycle per call.
  The affected envelope passes 268 CPU units, 106 native CUDA units,
  three opt-in SCF stress baselines, 31 x86 guards and nine memcheck cases
  with no errors/leaks. Existing PW and actual QE matrices pass unchanged.
- [x] `pw-analytic-stress-cuda-operator-components`: device kinetic,
  Hartree, local and full-D nonlocal energy/W9 operators with borrowed
  stream/BLAS/scratch. Eight native tests cover signed f, full/unequal radial
  prefixes, Gamma/nonzero k, rotations, all strain lanes and normalization
  controls. Cold radial setup remains on the host; this is not CUDA total
  analytic stress or a device-only complete workflow.
- [x] `pw-analytic-stress-cpu-gamma-semilocal`: extend the same public tensor
  assembly to Gamma LSDA/PBE-family RKS/UKS with fixed or Fermi–Dirac
  occupations. Six actual-QE thermal/spin references pass unchanged E/full-F/
  six-stress gates; measured internal calls prove one SCF and one all-spin
  unstrained sweep per standalone stress or nested combined request. The
  original 16-family numerical stress comparison also passes. Final-library
  acceptance passes 278 CPU units, the new public/general/family checks on
  x86 and ARM, 14 affected native CUDA units and existing physical matrices;
  all 1426 captured source fingerprints agree. Fixed empty-spin, Gaussian/MP
  and multiple-k dispatch retain their earlier paths. This wave adds no new
  MPI or auxiliary-eigenstate completion qualification.
- [x] `pw-final-state-completion`: CPU final bands now require the existing
  Davidson target `tol*.1` in the actual Hpsi residual and norm-squared error
  below 1e-8, within the unchanged 40-expansion budget. Local auxiliary-work
  failures are synchronized before spectrum/density collectives. Real short
  budgets reject without publishing outputs; the same parent can retry.
  Prepared false reference verdicts remain false. Serial and MPI2 Gamma/
  eight-k checks cover empty ranks and remote failures. This guard does not
  cover every earlier admission/allocation error.
- [x] `pw-analytic-stress-cpu-k-fixed-lsda`: restricted fixed LSDA now uses
  the same tensor on general k meshes. Distributed T/nonlocal E+W and weighted
  electron count share one 21-scalar SUM; replicated terms are not multiplied
  by rank count. Actual QE eight-k Si2, serial/MPI2 public and nested calls,
  rotation and fixed-Miller full-SCF strain checks pass their original gates.
  Separate zero-SCF admission checks reject remote bad counts/shapes/weights
  consistently. Native acceptance includes 280 CPU units and ARM components.
- [x] `pw-analytic-stress-cuda-gamma-fixed-lsda`: the public Gamma RKS fixed
  LSDA derivative path now owns one final-band ensemble, requested device
  force/virial scratch and one parent publication kernel. Force and virial
  share a raw full-D projection; energy-only allocates no derivative workspace.
  Actual auxiliary Hpsi/norm and device finite/reference/raw-antisymmetry
  checks precede publication. Nine complete modes, 15 affected GTests (one
  with eight certificate controls), original physical matrices and two fresh
  zero-error/leak memchecks pass. Three initial ARM MPI startup failures remain
  failed and are closed by explicit unchanged-binary supplemental executions.
  Cold radial/Ewald work, auxiliary metadata and requested host outputs remain
  explicit boundaries; PBE-family, smear, spin and multi-k total tensors are
  separate open capabilities.
- [x] `pw-xc-energy-precision`: compensate the two existing padded-grid
  XC energy reductions without changing the point law, potentials or W.
  The retained Si2 tiny-strain failure is reproduced by the old accumulator;
  the actual candidate passes all original RKS/UKS component gates with
  active density/potential/force/W payloads bit-identical. Ten uniform-density
  exact-integral cases fail on the old library and pass the unchanged
  precision bound on both x86 and ARM. The scoped wave passes 278 CPU units,
  ARM precision/public checks and the original physical matrices.
- [x] `pw-analytic-stress-cpu-k-fd-semilocal`: reuse the final-band tensor
  for semilocal Fermi–Dirac RKS/UKS on supported k layouts. Ten matched actual
  QE cases cover full 2x2x2 meshes, five models, nonzero UKS magnetization and
  nontrivial entropy. Serial/MPI2 energy, full forces and six stress entries
  pass unchanged gates, with exact local band budgets and one publication.
  ARM repeats all ten cases. General-k admission does not imply independent
  qualification of every k layout; Gaussian/MP retain their earlier path.
- [x] `pw-analytic-stress-cuda-gamma-fixed-pbe-family`: extend the existing
  certified owner to PBE/PBEsol/revPBE/RPBE with the shared XC point law,
  distinct raw-gradient/flux buffers and 3x quadrature. Four matched actual
  QE references pass E/full-F/six-stress gates; 36 complete request/retry modes,
  four pure model controls and two current memchecks pass. Force-only skips
  tensor quadrature; energy-only has no owner. Current native acceptance
  binds 1453 source files, 18 CUDA artifacts, 16 affected GTests and the old
  physical matrices. The private missing-return diagnostic exit 139 remains
  false; its corrected current binary passes. Spin, smear and multiple-k
  CUDA total tensors remain open.
- [x] `pw-analytic-stress-cpu-gaussian`: the common final-band tensor now
  admits semilocal Gaussian RKS/UKS at Gamma and supported k layouts. Twelve
  matched actual-QE primary cases cover two Gamma and ten full-eight-k cases;
  serial/MPI2 E/full-F/six-stress, Ne/M/generalized entropy, exact band budgets
  and shared C/f/Ewald checks pass. The original near-integer .02-Ry control
  keeps its failed entropy qualification; an independent .04-Ry case supplies
  nontrivial broadening. Nominally empty fixed/Gaussian spin channels and MP
  retain their earlier paths. Gaussian entropy is not physical temperature.
- [x] `pw-analytic-stress-cuda-gamma-fd`: Gamma RKS LSDA/PBE-family final
  spectra now determine consistent mu/f/S and exact orbital density. Five
  matched QE references, 45 FD and 45 retained fixed method modes pass; full
  reference metadata remains unchanged on normal and exceptional exits.
  Auxiliary internal energy/free energy are separate; no entropy pressure is
  added. Actual Hpsi1e-6/norm1e-8 and the 20-round budget are unchanged.
  Native acceptance binds 1463 sources and 21 CUDA artifacts, with 17 GTests
  and four zero-error/leak memchecks. Spin, other smear kinds and k meshes
  remain separate CUDA total-tensor work.
- [x] `pw-final-occupation-tails`: CPU final nonlocal force and CUDA final
  density retain every nonzero occupation. Prepared positive/signed tiny-tail
  controls fail old screening and pass the scaled original gates; ordinary
  CUDA SCF density remains bit-identical and retains its prior cutoff policy.
  CPU/ARM NC and native GPU controls pass. This does not qualify signed-XC
  SCF, a density-floor extension or MP response.
- [x] `pw-analytic-stress-cpu-k-fixed-semilocal`: general-k fixed band-index
  semilocal RKS/populated UKS shares the final-band tensor. Ten matched actual-QE
  cases pass E/full-F/six-stress on serial/MPI2 and ARM, with original budgets,
  Ne/M/S and one publication. This is a per-k occupation constraint; the observed
  negative indirect-gap control remains unqualified as a global insulator.
- [x] `pw-analytic-stress-cuda-spin-xc`: strictly positive-spin LSDA/PBE-family
  device XC tensors pass all nine strain lanes at two steps, CPU/point/primal
  checks, rotation and nontrivial negative cross-gradient controls. One GTest
  covers five models with zero SCF/band solves; current memcheck has zero
  errors/leaks. This component does not qualify a public UKS owner or empty,
  clipped or signed-density XC domains.
- [x] `pw-analytic-stress-cpu-empty-beta`: Gamma fixed LSDA with Na>0/Nb=0
  uses a producer declaration, canonical zero-row beta blocks and collective
  validation. A matched actual-QE stretched-triplet reference passes E/full-F/
  six-stress on serial/MPI2 and ARM, including rotation; all nine frozen strain
  lanes pass at two steps. Zero-band/full-D and malformed/empty-rank controls
  pass. Short-bond and GGA failures remain independently unqualified. Other
  empty-spin/filling/k domains retain their earlier paths.
- [ ] `pw-analytic-stress-cpu-empty-spin`: CPU dispatch now sends every
  fixed/FD/Gaussian LSDA/PBE-family UKS request to the closed-form tensor,
  including fixed empty beta at general k and nominally empty Gaussian
  channels. LSDA MP1 also admits an empty minority seed. The final-band state
  records whether minority weights are exactly zero or finite tails; only an
  exact zero skips the beta orbital density, and the functional virial checks
  per-channel orbital counts for every spin ensemble. Units cover the
  empty-beta frozen tangent (nine lanes, two steps), the zero-beta spin-XC
  tangent for five models and extraction from empty fixed/Gaussian/MP1
  seeds at Γ and 2×2×2. All ten QE 7.6 LSDA pins in
  [`pw/empty-spin`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) pass public energy, forces, stress and
  both strain checks. MP1 H has negative minority populations at
  0.025 and 0.04 Ry at both Γ and 2×2×2. The 0.04 Ry mesh now passes with
  an absolute energy error of 6.54e-8 Ha against the 1e-5 Ha limit.
  Empty-seed PBE-family MP1 retains numerical stress.
  Spin-GGA tails (ρ_β≈1e-22–1e-27 at 14 Ry, 2×2×2) give V_xc,β ≈ 160 Ha in
  `evaluate_point` and the final-band check rejects them; this boundary is
  still open for FD and Gaussian filling.
- [x] `pw-cuda-joint-spin-pulay`: alpha/beta histories reuse the restricted
  Pulay engine and retain the unmixed joint residual. Depth-one/history-wrap,
  opposite-spin and CPU parity checks pass, together with original public
  fixed/FD/Gaussian/MP1 and request/retry scopes. Asynchronous coefficient and
  cold upload sources have explicit lifetime ownership; the separate linear
  kernel is removed. An isolated same-input Si2 control converges in 105 rounds within the
  unchanged 200-round budget; its different QE electronic state remains false.
  This is no wall-time speedup or new signed-XC variational qualification.
- [x] `pw-cuda-packed-spin-operators`: independent spin blocks share one
  band-sum projection/force/tensor implementation. Seventeen zero-SCF controls
  cover full-D projectors, signed/tiny weights, scale gauges, all-nine strain
  and ionic force differences, collapsed RKS and packed bands exceeding G.
  The shared header owns the project → force → virial scratch contract;
  nonfinite expected oracles reject. Current native unit and memcheck pass.
  This is a pure operator component, separate from the public UKS owner.
- [x] `pw-analytic-stress-cpu-gamma-mp1-pbe`: the integrated MP1 PBE tensor
  for actual Gamma and initially populated UKS channels passes matched QE
  E/full-F/six-stress on serial/MPI2, together with independent
  all-nine frozen strains and twelve independent full-SCF deformations.
  Its actual negative occupations, signed density and generalized entropy
  are retained. The 1487-source CPU wave covers 84 groups/126 rank records,
  281 units and 16 private artifact identities, including relocated replay.
  Three original parser-helper exits remain failed; seven same-log strict
  recollections pass without another SCF. The LSDA compressed-strain failure
  is closed by `pw-mp-density-boundary`; broader MP/response gaps remain open.
- [x] `pw-analytic-stress-cpu-gamma-rks-mp1-pbe`: restricted MP1 PBE at
  actual Gamma passes the Si2 12-Ry/.02-Ry/six-band matched-QE envelope.
  Actual occupations below zero and above two retain degeneracy two,
  total charge eight, zero moment and generalized entropy. Nonzero nonlocal
  energy/tensor, all forces/six stresses, all-nine frozen strains at two
  steps and twelve independent full-SCF deformations pass their original
  gates. The fresh 1508-source main wave completes 88 groups/132 rank
  records, 281 units and 18 artifact identities with unchanged input hashes.
  Its current-library mathematical oracle is separately linked against the
  normal build's actual Rust/vendor/bridge dependencies. Independent review
  and relocated parser replay hide the original repository, molpy and SDK.
  Earlier declaration/tool refusals remain recorded; other MP domains
  remain open (the LSDA signed-density boundary is `pw-mp-density-boundary`).
- [x] `pw-analytic-stress-cpu-mp`: [MP1 matrix](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/mp1-stress/REFERENCE.md)
  on Si₂ RKS and initially populated skew H₃ UKS, LSDA and all four PBE
  variants, at actual Γ and on the full Γ-centred 2×2×2 mesh. All 20
  combined requests pass live QE 7.6: maximum absolute errors 1.54e-6 Ha,
  1.91e-5 Ha/Bohr and 3.64e-5 eV/Å³ over every force and stress component.
  The full-mesh H₃ PBE stress-only and combined traces each show one SCF,
  one final sweep (16 spin/k solves), one tensor and no numerical fallback.
  CPU recheck `c-b54a43f8-221` passed all 20 live comparisons and eight
  controls, including fresh MPI2 and independent deformation runs. The
  same two request shapes used eight final solves for full-mesh Si₂
  PBEsol and two for H₃ PBE Γ, each with one analytic tensor.
  See the empty-spin entry for LSDA MP1 with an empty seed. MP2/3 and
  MP response remain outside this matrix.
- [x] `pw-analytic-stress-cuda-gamma-uks`: two immutable final spin ensembles,
  shared total/spin densities, nonlocal force/tensor accumulation and one
  publication for fixed occupations and nonempty spin channels. The current
  joint-mixer source passes 162 native GH200 records: 135 request cases,
  33 unit tests, independent frozen strain/force differences, finite-domain
  fallback/retry and three zero-error/zero-leak memchecks. Eighteen separate
  artifact copies and a repository-independent relocated parser replay are
  sealed and independently reviewed. The original gate-representation refusal
  and archive-tool failures remain recorded; physical gates are unchanged.
  Finite unsupported spin-XC fields retain numerical epilogues and explicit
  host transfers. FD, multiple k points and empty endpoints remain separate.
- [ ] `pw-analytic-stress-cuda-gamma-uks-fd`: cache both fresh spin spectra
  and coefficient blocks, fill once at a shared chemical potential, and build
  both orbital densities from their corresponding cached coefficients through
  one density implementation. Preserve accepted result metadata and the
  per-call publication/fallback contract. Require shared-mu and tiny-tail
  component controls, matched-QE H3 plus a nonzero-projector spin case,
  full force/stress and all-nine frozen strains, request/lifecycle checks
  and native memcheck. Fixed-UKS or hydrogen-only coverage is insufficient.
- [x] `pw-cuda-nl-force-stream`: both legacy nonlocal-force kernel launches
  now explicitly use the solver's borrowed stream. Captured before/after
  execution moves the twelve custom launches from the default stream to the
  same stream as all twelve cuBLAS GEMVs; original force and public gates pass.
  The old numerical pass is retained as insufficient proof of stream
  ownership. This does not remove legacy per-call force scratch allocation.
- [ ] `pw-analytic-stress-cpu`: implement closed-form kinetic, ionic,
  nonlocal, Hartree and XC strain derivatives with correct fixed-basis and
  thermal/free-energy conventions. Require six-component reference stress,
  full-SCF deformation checks and rotation checks, fixed/FD/Gaussian/MP
  and restricted/collinear envelopes recorded separately.
  [Algorithm and operator-derivative design](../developer/pw-analytic-stress.md)
  is available; this does not mark its implementation complete.
- [ ] `pw-analytic-stress-cuda`: device counterpart with the same physical
  definitions and independent six-component gates; do not qualify it from
  the existing frozen-density strain-FD implementation.
- [ ] `gpw-general-cell-stress`: general cells and physical shear, followed
  by analytic derivatives and device assembly. Current orthorhombic fixed-P
  diagonal differences do not close a six-component tensor.
- [x] `pw-mp-density-boundary`: all CPU collinear PW LSDA MP1 calculations,
  including those with both spin channels populated, use QE 7.6's clipped
  polarization. The energy per particle is weighted by the signed total
  density. Where clipping occurs, the spin potentials need not be derivatives
  of that energy. See [the signed-density convention](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin/REFERENCE.md#signed-density-convention).
  CUDA still passes the raw spin densities to `signed_lsda_point` in
  `electronic/vwn5_endpoint.h`, which continues Slater+VWN5 linearly through
  a negative spin channel with exact partial derivatives.
  The [Γ H₃ MP1 0.04 Ry reference and ±xx decks](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/mp-density-boundary/REFERENCE.md)
  passed QE 7.6 energy, −TS, forces and six stress components when both
  backends used that continuation (CPU analytic stress, CUDA strain-FD).
  The new CPU mesh results do not extend CUDA coverage.

**P2 — expand physical models through the existing methods**

- [ ] `molecular-ks-cuda`: RKS/UKS LSDA/PBE energy and analytic full forces,
  then broader basis/GGA and hybrid coverage; require live matched PySCF
  references, open-shell/empty-spin cases and actual device execution.
- [ ] `xc-provider-periodic`: extend the public batched mathematical XC
  contract to CPU PW/GPW; add device implementations with explicit admission.
  Preserve energy-density, spin/sigma, derivative-order and ownership units.
- [ ] `meta-gga`: kinetic-density τ ingredients and matched operator/force/
  stress derivatives before adding r2SCAN/TPSS models; qualify each backend.
- [ ] `periodic-hybrids`: orbital-dependent exact/screened exchange for
  periodic PBE0/HSE, with separate convergence, energy, force and stress
  qualification. Do not encode exchange in a density-only XC callback.
- [ ] `dispersion-depth`: public-consumer D3/D4/TS/MBD energy/full-F/stress
  coverage and device counterparts; replace XDM's reimplementation pins
  with an accepted independent engine reference.
- [ ] `dftu-matched-model`: extend the Γ UKS H₃ net Mulliken pins to other
  shells, multi-k, RKS, OT, stress and CUDA.

**P3 — response, long trajectories and scale**

- [ ] `response-depth`: MP signed-weight DFPT projectors, metallic/spin
  response boundaries and analytic CPKS/Hessian; retain existing CPU scopes.
- [ ] `analysis-cuda`: PW bands/DOS needs resident multi-k fixed and smeared SCF first.
  Also pending are device phonons, Berry polarization and
  MLWF over an accepted reference state, with no implicit duplicate SCF.
- [ ] `aimd-reuse`: density/orbital prediction and cache reuse across geometry
  edits; preserve trial rejection and accepted history. Check long-trajectory
  energy drift, cell changes and thread/MPI repeatability.
- [ ] `pw-device-synchronization`: reduce PW band-side scalar synchronization
  after profiling; GPW scientific-state transfers remain P1 above.
- [ ] `large-engine-extensions`: PAW/USPP/GAPW, noncollinear/SOC and multi-GPU,
  each as a separately designed and independently validated capability.

## Current executable evidence

The current empty-beta and mixing wave
covers CPU Gamma/supported general-k semilocal fixed/FD/Gaussian derivatives
with populated spins, plus the narrow Gamma fixed-LSDA empty-beta tangent.
The ten fixed, ten FD and twelve Gaussian references retain their original
E/full-F/six-stress gates; one new stretched-triplet LSDA reference adds
serial/MPI2, rotation and ARM checks. All 102 primary per-rank records pass.
Fixed band indices per k do not imply a global insulating gap.
CUDA retains its Gamma RKS fixed/FD tensor and positive-spin pure XC component;
joint-spin Pulay now passes its own density and public filling/mode checks.
The public CUDA UKS tensor owner remains open.
Current acceptance records 281 CPU units, 82 groups/123 rank records/15 identities,
183 GH200 command leaves (121 GPU and62 CPU-only ARM),31 component GTests,
90 RKS method modes,31 x86 guards, five separate ARM primitives and six
zero-error/leak memchecks. ARM overlapping steps use disjoint cores, live PMI
and no GPU GRES, with observed peak eight. Three CPU and one ARM entropy
controls retain raw exit1 and false scientific qualification.
All 1480 captured source identities match in an actual read-only execution
view. Shared-workspace PPPM updates caused the first host-view precheck to
reject before science; this attempt and a launcher/parser rejection remain
separate. The accepted view preserves the captured source without overwriting
host work. Exact source bytes and50 native archive/ELF copies are archived;
relocated replay passes through the same source and artifact views. Prior
profiles, negative-gap and unmatched-state failures retain their attribution.
Broader source/build/repository qualification flags remain false.

The PBE-family follow-up
passes 39 distinct CPU units, eight public PW RKS/UKS cases and four public
GPW RKS cases across PBE, PBEsol, revPBE and RPBE. Independent ionic force
differences are within 2.705e-7 eV/Å on PW and 2.249e-5 eV/Å on GPW. Both
backends share immutable model parameters and GPW probe admission. CUDA GPW
now has `calc_stress(Frame&)`, using one device solve plus host fixed-density
strain assembly, with orthorhombic shear still zero. The CUDA library and
both diagnostics compile, and 20 host admission checks pass. Actual GH200
job 4519883 passed all eight PW and four GPW public CPU/CUDA cases, but five
GPW stage comparisons failed among 74 units; its overall record remains
failed. The separate frozen-library recheck
passes all ten corrected periodic/windowed stage references at the original
gates (GH200 job 4521262). The subsequent CUDA PW Driver refactor still needs
its own native acceptance. These consistency results supply no new
independent periodic qualification.

The subsequent PW Driver recheck
unifies CUDA PW under `Driver<pw::Phase>` and fixes CPU/CUDA preservation
and execution of user-mounted stages/criteria. The final CPU run passes 39
units and 16 fixed/FD public cases with actual stage measurements; a frozen
pre-fix CPU archive fails all eight intended lifecycle probes. Reusable
GH200 allocation 4522779 now passes the complete PW post-refactor envelope:
72 units, three moved SCF baselines, 16 fixed/FD model cases, four nested
branches and the existing QE Si₂ energy/full-force pin. The separate
GPW Driver envelope
passes 41 units, four complete Driver cases and four PBE-family public twins;
overlapping unit cases are counted once. Final x86 CUDA compilation and
29 host admission checks also pass. CPU allocation 4522778 supplies direct build/test/MPI
steps; each allocation lasts two hours and avoids a new queue per iteration.

The follow-up public molecular matrix (campaign `2026-10-26-dft-wave2`)
passed 67 workloads / 134 required CPU-oracle cells, retaining the preceding
35-workload envelope and adding standard CAM-B3LYP, PBEsol, revPBE and RPBE.
Maximum errors were 1.287e-9 Ha and 1.208e-9 Ha/Bohr. The
standard CAM record
also passed 62 native units and six additional live molecular energy/full-force
comparisons. The three historical scalar discrepancies are covered by the
[108-point CAM reference](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/cam-scalar-extremes/REFERENCE.md)
against PySCF 2.15.1 and LibXC 7.2.2. The earlier molecular diagnostics
recorded 28 affected native units, 24 comparisons and the initial CAM failures.
The GH200 record separately
passed 37 actual units, public PW result/reuse checks, and a matched builtin
GTH Si₂ PBE/Γ/smearing QE energy/full-force pin. These are scoped numerical
results; dirty-source/build-attestation and broader capability gaps remain.

The shared smearing repair
passes 65 local points and 20 spectra from actually compiled QE 7.6 routines,
plus nine native units. The archived production implementation retains 61
failed comparisons, including one NaN. MP quasi-occupations are now signed,
the generalized entropy has the correct degeneracy, and chemical-potential
search stops on electron count instead of drifting to a gap edge. Six public
DFPT admission tests separately verify that MP response is rejected before
SCF at all three q paths in restricted and collinear settings; response
projectors still require a signed-weight implementation.

The CPU PW follow-up
records LSDA/PBE × FD/Gaussian/MP1 at Γ on skew H₃. All six reference-cell
energies and six-component stress tensors pass matched actual QE 7.6 pins:
maximum errors 1.193e-6 Ha and 1.984e-5 eV/Å³. Five independent full-SCF
simple-deformation checks pass within 4.162e-7 eV/Å³, and both FD rotation
checks within 3.365e-7 eV/Å³. The LSDA-MP compressed sample does not converge;
the complete matrix remains explicitly failed. Stress now retains the
reference integer basis and FFT shape, accounts for both symmetric-shear
lanes, and refills the two spin spectra at one chemical potential. This is
still a numerical frozen-density strain derivative, not closed-form stress.
The same CPU record compares one and two MPI ranks on a 2×2×2 k mesh:
energy and stress differences are 3.047e-12 Ha and 2.039e-9 eV/Å³. Its original
source and cutoff-reselection negative controls retain their expected failures.

Campaign `9d6af9a65069414b83d739d432387d79`; profile `linux-x86_64-cpu1-acceptance`; tier `acceptance`.

Numerical acceptance and roadmap qualification are separate.

| Capability ID | Capability | CPU | CUDA | Evidence |
| --- | --- | :---: | :---: | --- |
| `dft.rks.energy` | RKS molecular energy | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `dft.rks.gradient` | RKS molecular gradient | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `dft.uks.energy` | UKS molecular energy | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `dft.uks.gradient` | UKS molecular gradient | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |

**Blocked on periodic engines** (no CP2K-comparable twin in tree): hybrids,
meta-GGA, GAPW/PAW, stock VV10. rVV10 ships.

## 1. Molecular Kohn–Sham

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| RKS / UKS | ✓ | ◐ | [scf/rks][scf-rks], [scf/uks][scf-uks]. Water LSDA/STO-3G covers total energy, grid electron count and XC energy against PySCF 2.15.1. CUDA RKS supports this energy path with H, C, N, O and F. CUDA UKS, other functionals and gradients remain open. |
| ROKS | ✓ | ○ | [scf/roks][scf-roks]: energy + analytic gradient Python ROKS.calc_energy, triplet O₂ LSDA energy and determinant spin against PySCF [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/roks) |
| RKS / UKS analytic gradient | ✓ | ○ | Current live matrix (campaign `2026-10-26-dft-wave2`): standard CAM and PBE-family full forces, plus the previous LSDA/PBE/PBE0 envelope; spherical def2-SVP for PBE/PBE0/CAM, including non-symmetric water and empty-spin H₂⁺. The archived external-provider pins cover scaled Slater only; other models remain open · Spherical def2-SVP PBEsol, revPBE and RPBE moving-grid forces agree with PySCF 2.15.1 on water, asymmetric water, H₂⁺ and triplet O₂. [scf/gga-family-def2svp](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/gga-family-def2svp/REFERENCE.md) PBEsol also matches all 69 components for the seven-water chain with terminal OH. |
| UKS ΔKS frozen IMOM | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks/delta-ks) |
| External CPU XC provider | ✓ | ○ | [Independent installed project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/xc/README.md); batched rho/sigma contract on existing RKS/UKS, energy + first derivatives; the cited force pins exercise rho-only exchange. No injected PW/GPW, ROKS, meta-GGA, hybrid or response kernel support |
| ROKS analytic gradient | ✓ | ○ | [scf/roks][scf-roks], `roks-grad-o2-sto3g`: PySCF full gradient Python ROKS.calc_forces, triplet O₂ LSDA against PySCF with full grid response [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/roks) |
| RKS / UKS Hessian | ✓ | ○ | [scf/rks][scf-rks], [scf/uks][scf-uks]: `Hessian<Method>::run`, FD of analytic forces, PySCF FD-gradient pins (not full CPKS) Python `scf.Hessian(ks).run(frame)` supports both references. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rks) |
| Molecular DFT+U / ΔSCF-DFT / GKS | ◐ | ○ | Periodic DFT+U is GPW (§4) Only UKS ΔKS with frozen IMOM is covered. Molecular DFT+U and GKS remain open. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks/delta-ks) |

## 2. Functionals (molecular + shared)

Hand-coded; libxc is an optional test oracle only (`ATV_BUILD_XC_ORACLE`).

| Rung / functional | CPU | CUDA | Notes |
| ----------------- | :-: | :--: | ----- |
| LSDA (Slater+VWN5) | ✓ | ✓ | CPU molecular: [scf/roks][scf-roks]; CUDA PW LDA/spin: [pw/rks][pw-rks], [pw/collinear-spin][pw-spin]; PW LDA has a broad ABINIT-class energy band |
| PZ81 (Slater + Perdew–Zunger) | ◐ | ◐ | CPU and CUDA resident FD `PW` Γ energy, full forces and six analytic stress components against QE 7.6 for skew Al₂ RKS and magnetic H₃ UKS with FD occupations and paired VWN5 controls. Both also cover fixed fully polarized H₂. See [`pw/pz81/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pz81/REFERENCE.md). |
| PW92 correlation base | ✓ | ◐ | Molecular RKS and UKS with standalone PW92 correlation and analytic forces on CPU. CUDA uses PW92 inside PBE. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/pw92) |
| LibXC 7.2.2 analytic spin PBE endpoints | ✓ | ✓ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/xc_spin_domain) |
| Molecular PW86PBE | ✓ | ○ | RKS and UKS energies and analytic forces against PySCF 2.15.1 with full grid response. [scf/pw86pbe](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/pw86pbe/REFERENCE.md) |
| PBE | ✓ | ✓ | CPU molecular energy: [scf/tddft][scf-td]; GPW: [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA PW: [pw/rks][pw-rks], [pw/collinear-spin][pw-spin]; see PW limits below |
| BLYP | ✓ | ○ | [scf/rks][scf-rks], `blyp-water-sto3g`; GPW reachable, not separately pinned |
| PBEsol / revPBE / RPBE | ◐ | ◐ | Current live matrix (campaign `2026-10-26-dft-wave2`): CPU molecular RKS/UKS energies/full forces against live PySCF. Periodic actual-QE/CP2K pins: [pw/pbe-family](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pbe-family/REFERENCE.md), [gpw/pbe-family](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family/REFERENCE.md). Shared-model follow-up: native PW fixed/FD RKS/UKS and GPW RKS energy/full-force/supported-stress twins now pass, including post-Driver acceptance. The five original stage-reference failures are retained and separately repaired. Matched periodic PW follow-up adds CPU FD eight-k RKS/UKS and CUDA Γ fixed-RKS E/full-F/six-stress pins; broader periodic ranges, GPW independent pins and molecular CUDA KS remain open · Molecular RKS and UKS with spherical def2-SVP agree with PySCF 2.15.1 for 21 energies and 12 full force arrays. [scf/gga-family-def2svp](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/gga-family-def2svp/REFERENCE.md) — CPU Python PW at Γ matches QE 7.6 for energy, full forces and six stresses on explicit FFT grids. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pbe-family/qe-periodic-python.jsonl) The spherical PBEsol UKS doublet on seven waters and OH matches PySCF for energy and all 69 force components. CPU PBEsol RKS matches PySCF 2.15.1 on chains of 12 and 16 waters with spherical def2-SVP. |
| optB88 | ✓ | ○ | GPW (with vdW-DF); no end-to-end pin (cases removed) Molecular RKS and UKS with original PW92, energies and analytic forces [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/optb88-molecular) |
| BP86 / other GGA catalog | ○ | ○ | |
| Meta-GGA (TPSS, r2SCAN, …) | ◐ | ○ | Molecular CPU grid engine carries the τ channel (ωB97M below); no other meta-GGA is wired |
| ωB97M-V / ωB97M (no VV10) | ◐ | ○ | CPU Gaussian RKS/UKS `XCType::WB97M` (range-separated meta-GGA hybrid, erf ERIs, def2-TZVPPD + def2-ECP): energy and analytic forces without VV10 against offline PySCF 2.15.1 pins. `set_vv10(true)` adds the self-consistent VV10 term to RKS/UKS energies: total and nonlocal energy of water and its cation against PySCF 2.15.1 (`python/tests/test_vv10.py`). Forces, response and CUDA of VV10 are open · Python RKS/UKS accept `xc="WB97M"`. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/wb97m) |
| B3LYP | ✓ | ○ | Gaussian only; [scf/rks][scf-rks], `b3lyp-fused-jk-h2o`: energy |
| PBE0 | ✓ | ○ | Public RKS and UKS energies and full moving-grid forces on the eight STO-3G and spherical def2-SVP campaign rows, with PySCF exchange-disabled controls. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/pbe0) |
| CAM-B3LYP | ◐ | ◐ | Current standard-model evidence: short-range ITYH-B88 and VWN5 replace the old B3LYP semi-local mixture; RKS/UKS energy/full-force pins include spherical def2-SVP. CPU and CUDA pass all 108 six-channel points and 30 standalone ITYH triples at 1e-12. Worst scaled CAM errors against LibXC are 9.49e-15 and 1.12e-14 respectively. CUDA also matches CPU on 302 switch and vacuum probes in all three precision modes. Periodic and device molecular CAM remain open |
| Other RSH / screened hybrids | ○ | ○ | |
| B2PLYP | ✓ | ○ | [scf/rks][scf-rks], `b2plyp-h2o`: hybrid KS + scaled RMP2 energy via `RKS.b2plyp(frame)`. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rks) |
| Other double hybrids | ○ | ○ | |
| HF-3c / PBEh-3c / … | ○ | ○ | |

## 3. Dispersion and nonlocal correlation

| Method | Molecular | GPW | CUDA | Notes |
| ------ | :-------: | :-: | :--: | ----- |
| D3 zero | ✓ | ✓ | ◐ | Molecular E/F via CPU and CUDA `Evaluate` and `scf::D3Zero`: isolated PBE, two-body only, [simple-dftd3 1.7.0 pins][d3-zero]. [gpw/d3][gpw-d3]: E, stress and ATM pins; force/ATM sections still include private headers. GPW ATM stress uses the complete energy strain derivative; the standalone internal D3 virial lacks the direct ATM term |
| D3-BJ | ✓ | ✓ | ◐ | Isolated two-body E/F via CPU and CUDA `Evaluate` and `scf::D3BJ` with [PBE and ωB97M pins][d3-bj] (simple-dftd3 v1.7.0 reference set, Z = 1..103; composed beside RKS/UKS, no `d3bj` flag), dual-oracle pins in [`tools/pyscf_oracle/wb97m_d3bj_cpu.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/pyscf_oracle/wb97m_d3bj_cpu.md), [scf/dispersion][scf-disp]; GPW E: [gpw/d3][gpw-d3]; GPW force/stress sections still include private headers |
| PW D3 zero / BJ (+ATM) | — | — | ✓ | CPU and CUDA PW E/F/σ: [pw/periodic-dispersion][pw-d3], QE 7.6 pins for H and O; other elements are rejected |
| GPW D2 | — | ◐ | ◐ | Standalone CPU and CUDA GpwDft energy, full forces and diagonal stress for periodic Γ RKS PBEsol H₂ and a water dimer with explicit parameters. [CP2K 2026.2 pins][gpw-d2] |
| PW D2 | — | — | ✓ | CPU and CUDA PW E/F/σ: [pw/d2-dispersion][pw-d2], QE 7.6 pins for skew H₂O and displaced SiC; Grimme 2006 table for Z = 1..86, any functional (s6 is explicit) |
| PW TS | — | — | ✓ | CPU and CUDA restricted Γ PBE with Fermi–Dirac occupations and UPF atomic densities. [QE 7.6 Si₃ pins][pw-ts] cover self-consistent energy, site volumes, forces and stress. CUDA requires CUDA 12.4 or later. All ten Si₃ decks meet the 1e−9 componentwise CPU parity bound. Other species lack public reference coverage. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/ts-dispersion) |
| D4 | ✓ | ✓ | ◐ | CPU and CUDA isolated PBE-D4 E/F with EEQ and ATM off/on (dftd4 4.3.1): [scf/dispersion][scf-disp]. CPU GPW E/F/σ + ATM: [gpw/d4][gpw-d4], dftd4 pins · CPU Python replay of all six molecular pins. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/d4-molecular.py) |
| TS | ◐ | ✓ | ◐ | [Molecular TS][mol-ts] on CPU and CUDA for isolated RHF/STO-3G H, C, O densities with moving-grid Hirshfeld and relaxed CPHF forces, tested against PySCF, HORTON and libMBD. [gpw/tkatchenko-scheffler][gpw-ts], [gpw/hirshfeld][gpw-hirshfeld]; free-atom periodic E pinned to libMBD; force/stress public-consumer coverage incomplete. |
| MBD@rsSCS | ○ | ✓ | ○ | [gpw/mbd][gpw-mbd], [gpw/hirshfeld][gpw-hirshfeld]; libMBD E pins; force/stress public-consumer coverage incomplete |
| XDM | ◐ | ◐ | ◐ | CPU and CUDA molecular `scf::XDM` on matched neutral restricted H/O STO-3G determinants with supplied atom splines, two-body BJ energy and fixed-parameter forces ([postg pins and componentwise CPU/CUDA replay][mol-xdm]). No density response. [gpw/xdm][gpw-xdm]: free-atom path; numerical pins are independent Python reimplementations, not an accepted external oracle; private-header leaks also remain |
| vdW-DF / rVV10 | ○ | ✓ | ○ | [gpw/vdw-df][gpw-vdw]: SC nonlocal potential + F/σ in the recorded envelope |
| vdW-DF2 / optB88-vdW | ○ | ◐ | ○ | Same kernel path; no end-to-end pin (cases removed) |
| VV10 (stock) | ○ | ○ | ○ | **Blocked** in GPW — no CP2K `TYPE VV10`; molecular RKS/UKS have it as part of ωB97M-V |

GPW dispersion has Γ and multi-k, RKS and UKS paths, with uneven evidence.
An energy pin does not close force/stress coverage, and an independent Python
implementation does not qualify as a numerical oracle. See the cases above and
[tutorial/methods catalog](../tutorial/methods/catalog.md).

## 4. Periodic Kohn–Sham

Two engines: **plane-wave** (`cpu::pw::PW` / `cuda::pw::PW`) and **GPW**
(`cpu::gpw::GpwDft` / `GPWEvaluator`). CUDA GPW is a partial product slice
(◐), not full CPU parity.

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Plane-wave DFT | ✓ | ✓ | [pw/rks][pw-rks]; CPU GTH and scalar NC-UPF share one operator path, including mixed-element cells; the independent NC project below has a matched Si₂ energy/full-force pin. CUDA ⊂ CPU |
| External scalar NC provider | ✓ | ◐ | [Independent installed project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/nc/README.md): immutable radial data/local callback on existing PW; published Si GTH-PBE-q4, Mermin energy, six force components and six standalone stress components against QE 7.6, plus Frame virial publication. The installed CUDA comparison targets restricted Γ Si₂ with Fermi–Dirac smearing. This example omits the optional NLCC `core_density`. Real scalar l≤3 only, excluding USPP, PAW and spin-orbit data. [CUDA NLCC forces][pw-nlcc] require LSDA or PBE-family correlation within the closed-form XC domain. At Γ, restricted and collinear calculations allow fixed occupations or Fermi–Dirac smearing. Fixed collinear occupations allow an empty minority channel. Multi-point meshes require restricted Fermi–Dirac smearing. |
| GPW DFT | ✓ | ◐ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA first product slices |
| Γ-point RKS | ✓ | ◐ | [gpw/rks][gpw-rks]; CUDA CPU-twin slice · CPU Python fixed-occupation GPW diagonal stress against CP2K [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family) |
| k-point RKS | ✓ | ✓ | [pw/rks][pw-rks] on both; [gpw/rks][gpw-rks] CPU; CUDA GPW remains ◐ |
| Γ / k-point UKS | ✓ | ◐ | CPU: [pw/collinear-spin][pw-spin], [gpw/uks][gpw-uks]; CUDA PW collinear subset. GPW covers Γ H₃ and single-grid two-k-point H₃. Multi-k multigrid UKS remains open on CUDA for GPW. For Γ H₃ with four PBE variants, the CPU Python GPW benchmark compares energy and forces with CP2K and checks that the signed Mulliken populations sum to the prescribed electron-count difference, Nα − Nβ = 1. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family) |
| Periodic LDA / GGA | ✓ | ✓ | Cases above; no periodic hybrid / meta-GGA |
| Periodic DFT+U | ◐ | ○ | [gpw/dft-plus-u][gpw-u]: CPU Γ UKS H₃ PBE net Mulliken matches CP2K 2026.2 for energy, EU, forces and printed occupations. Multi-k and stress remain gross only |
| Periodic dispersion | ◐ | ◐ | See §3: method-dependent E/F/σ evidence; PW D3 and D2 run on CPU and CUDA; GPW D2 covers standalone CPU and CUDA Γ solves; GPW XDM oracle and public-consumer gaps remain — Python CPU PW accepts D2 and reproduces nine QE 7.6 decks. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/d2-dispersion) |
| Periodic RI-MP2 / SCS-MP2 (Γ) | ✓ | ○ | [gpw/periodic-mp2][gpw-mp2]: CP2K correlation-energy pins; declared CPU sections rechecked |
| PW signed MP1 forces from an empty minority seed | ✓ | ○ | PBE and PBEsol H at Γ and 2×2×2, plus PBE H₂ on the mesh. Ten polarized QE 7.6 pins, including signed .002 Ry tails. Stress remains numerical. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) |
| PW post-force collinear minority eigenvalues and occupations | ✓ | ○ | PBE spin levels after forces against QE 7.6 for H and H₂ with signed MP1 and H with a zero Gaussian minority (rounded_pw92=True). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) |
| PW PBE fixed empty-spin mesh energy and forces | ✓ | ○ | The 4.20 Å triplet H₂ mesh passes against a fully polarized QE 7.6 start on CPU. The original cold start misses both limits. No stress qualification. |
| PW same-element species | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/same-element-species) |
| PW BLYP RKS and UKS Fermi–Dirac stress | ✓ | ○ | Γ Si₂, magnetic skew H₃ and Si₃₂ against QE 7.6, including free energy, forces and all six analytic stress components. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/blyp) |
| Periodic UMP2 / multi-k MP2 | ◐ | ○ | GPW; no external pin, self-pinned cases removed |
| Periodic dRPA / URPA | ◐ | ○ | Restricted Γ PBE H₂ and H₄ pinned to CP2K 2026.2 RI-RPA. URPA, multi-k and finite-q validation remains open. Restricted Γ PBE H₂, H₄ and water pinned to CP2K 2026.2 RI-RPA. URPA, multi-k and finite-q validation remains open. [evidence](../../python/tests/test_gpw.py) |
| Periodic G0W0 / UGW | ◐ | ○ | Γ, multi-k, finite-q reachable; no external pin, self-pinned cases removed |
| Periodic GPW Python energy and forces | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family) Python energy and forces for H₂ and displaced Si₄, including full and folded ordinary and Γ-centered meshes against CP2K 2026.2. One Γ RKS solver also reproduces independently pinned translated and displaced PBEsol H₂ energies, forces and diagonal stresses before restoration. Shear is unsupported. |
| GAPW / PAW / USPP | ○ | ○ | NC-UPF or GTH only |

### Plane-wave depth (CPU)

| Capability | Status | Notes |
| ---------- | :----: | ----- |
| Analytic ionic forces | ✓ | [pw/rks][pw-rks]: local HF + Ewald symmetry gate; [external NC project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/nc/README.md): local + full off-diagonal KB, all six nonzero Si₂ force components against QE at 1e-4 Ha/Bohr. Broader elements/potentials remain unqualified |
| Cell stress (one-SCF frozen-density strain FD) | ✓ | Current public diagnostic: fixed reference basis, physical shear and shared-μ spin/smearing free energy at strain step 2e-3. Six Γ reference-cell E/σ QE pins pass; five independent full-SCF deformation checks pass, with the LSDA-MP compressed sample explicitly failed. Not a closed-form tensor |
| Closed-form analytic cell stress | ◐ | Fixed/FD/Gaussian scoped wave: Γ and supported general-k semilocal RKS/populated UKS share one final-band tensor, with serial/MPI2 and ARM checks. MP1 uses the same signed tensor for LSDA/PBE-family RKS and populated UKS, tested at Γ and full 2×2×2. Fixed per-k band indices do not imply a global insulating gap. Empty seeds use the tensor for fixed/FD/Gaussian and LSDA MP1, with Γ and full 2×2×2 LSDA pins. Higher MP orders and empty-seed PBE-family MP1 retain numerical stress |
| True GGA PBE + collinear spin-GGA | ✓ | [pw/rks][pw-rks]: symmetry/activation gates; [pw/collinear-spin][pw-spin]: O₂ absolute energy pinned to an actual QE 7.5 run, alongside magnetization and GGA activation |
| Metallic smearing | ✓ | Current shared implementation: FD/Gaussian/MP occupation, entropy and chemical-potential pins from real QE 7.6; nine variational/endpoint units. Full-SCF stress and response have separate qualification limits |
| Bands / DOS | ✓ | [pw/bands-dos][pw-bands]; includes spin + metallic sections |
| CELL_OPT | ✓ | [pw/variable-cell][pw-cell]; reference states the geometry/energy comparison limits |
| BOMD | ✓ | [dynamics/bomd][bomd], `pw-bomd-h`: foothold |
| Berry / MLWF | ✓ | [pw/berry-phase][pw-berry], [pw/wannier][pw-wannier]; includes spin |
| DFPT phonons | ◐ | [response/dfpt][dfpt] includes restricted Γ MP1 and Gaussian against QE 7.6. The older all-q MP rejection checks are historical. Spin and finite-q MP remain excluded. |

### Plane-wave depth (CUDA)

| Capability | Status | Notes |
| ---------- | :----: | ----- |
| LSDA + PBE energy | ✓ | Current GH200 diagnostic: shared CPU/device padded XC quadrature; builtin GTH Si₂ PBE/Γ/FD-smearing Mermin energy pinned to actual QE 7.5. Broader LSDA/PBE evidence remains the archived CPU-twin/symmetry envelope |
| Analytic forces + cell stress (closed-shell) | ◐ | Current scoped wave: Γ fixed/FD LSDA/PBE-family has certified device force/tensor assembly and matched actual-QE full-force/six-stress pins. The new FD scope has five matched actual-QE references; broader spin/smear/k settings remain separate |
| Collinear spin forces / cell stress | ✓ | [pw/collinear-spin][pw-spin]; includes spin-PBE CPU twins; Γ H₃ FD with PBE and PW86PBE passes analytic stress against QE 7.6. Other spin domains retain their separate qualification limits |
| Closed-form analytic cell stress | ◐ | Γ RKS fixed/FD LSDA/PBE-family and fixed nonempty UKS pass their matched-QE/public/native scopes. The UKS owner shares independent spin band sums and one publication with the current joint mixer; finite unsupported XC fields retain numerical epilogues. Γ H₃ UKS FD passes PBE and PW86PBE with a shared chemical potential. Broader UKS FD, Gaussian/MP, multiple k points and empty endpoints remain open |
| Metallic smear energy + F/σ | ◐ | Current Γ RKS FD LSDA/PBE-family has matched actual-QE E/full-F/six-stress pins and closed-form tensors. Γ H₃ UKS FD passes PBE and PW86PBE. Gaussian and MP retain their separate qualification limits |
| Host Ritz + SCF control | — | Hot path (H·ψ, FFT, Poisson, V_eff) on device |

### GPW depth (CPU)

RKS/UKS, Γ/Monkhorst–Pack and DIIS/OT paths exist. The registered sections
validate specific combinations; they do not establish every Cartesian product
of solver, functional, spin, grid, dispersion and k-mesh.

| Area | Status | Notes |
| ---- | :----: | ----- |
| Functionals | ✓ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]: PADE/LSD, PBE; other reachable functionals lack GPW pins (§2) |
| DFT+U | ◐ | [gpw/dft-plus-u][gpw-u], [gpw/orbital-transformation][gpw-ot]: net Mulliken validated for Γ UKS H₃ SZV and DZV. OT and historical NiO use gross Mulliken |
| Smearing / multigrid / OT | ✓ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks], [gpw/orbital-transformation][gpw-ot]; only the recorded combinations |
| Analytic forces + fixed-P strain-FD stress | ◐ | Public stress is an orthorhombic diagonal strain difference with zero shear; it is not a closed-form tensor. [gpw/rks][gpw-rks], [gpw/uks][gpw-uks] retain their quantity-specific historical pins; broader k/spin/metallic depth remains open |
| Dispersion / vdW | ◐ | §3: energy pins for several methods; XDM oracle and public force/stress coverage remain open |
| Bands / DOS / Berry / MLWF | ✓ | [gpw/bands-dos][gpw-bands], [gpw/berry-phase][gpw-berry], [gpw/wannier][gpw-wannier]; recorded spin/metallic sections |
| BOMD / CPMD / SGCP / XL-BOMD | ✓ | [dynamics/bomd][bomd], [dynamics/car-parrinello][cpmd], [dynamics/second-gen-cpmd][sgcp], [dynamics/xl-bomd][xlbomd]; see [MD § AIMD](molecular-dynamics.md#5-ab-initio-md) |
| Periodic correlated | ◐ | RI-MP2, SCS-MP2 and restricted dRPA at Γ pinned. GW, UMP2, URPA and multi-k remain open (§4 table) |

For collinear H₃ UKS, CP2K 2026.2 accepts explicit Γ and (0, 0, ½)
points with relative weights. The 1:3 input and its normalized form
gave −1.612482992775653 Ha. With weights 0:1, CP2K gave
−1.612645011789316 Ha, matching the calculation using only (0, 0, ½).
With weights −1:3, CP2K gave −1.612971017276037 Ha, matching weights
−0.5:1.5. Within each pair, the nine force components and three diagonal
stresses also agreed at printed precision.

The shared GPW sampler preserves the signed normalized weights in input
order. Commit `2f5266c8d` uses their magnitudes to measure the DIIS
residual. A two-history CPU unit with weights −0.5 and 1.5 reproduced the
analytic extrapolation coefficient ¼. GH200 job 5981412 at `70d568fd9`
passed 60 CUDA unit cases and all 18 cold and warm calculations for
the three inputs. Applying the CP2K density cutoff and minority-spin floor
at the GPW PBE grid points reduced the signed-weight x86 energy error
from 1.97×10⁻⁵ to 3.84×10⁻⁸ Ha. For the signed case, the largest CUDA
errors against CP2K were 3.80×10⁻⁸ Ha in energy, 8.13×10⁻⁶ Ha/Bohr in a
force component and 4.65×10⁻⁸ Ha/Bohr³ in diagonal stress. Against the
same-host CPU, the CUDA force components differed by at most
7.98×10⁻⁶ Ha/Bohr.
[Signed H₃ reference input](https://github.com/MolCrafts/Atomiverse/blob/2f5266c8d711f0af4245766543ebbbd18764f96f/benchmarks/periodic/fixtures/h3-uks-signed-weighted-kpoints-pbe.inp)
· [CPU DIIS unit](https://github.com/MolCrafts/Atomiverse/blob/2f5266c8d711f0af4245766543ebbbd18764f96f/tests/cpu/gpw/test_diis.cpp).

**Public shape:** `GpwDft` is a `Driver<gpw::Phase>`, with kinds/cutoff/XC as
constructor identity and Frame `run` / `forces` / `stress`. Born–Oppenheimer
work mounts the method directly on the parent Driver; forces/stress follow
the parent's requests and use the converged state. `GPWEvaluator` remains for
electronic propagators and unmigrated callers. DIIS and all six OT outer
paths now share the method's typed Driver loop; bounded line searches and
fixed-H optimizers remain internal numerical kernels. Keep
`local_pp_on_grid` consistent between energy and gradient calls.

### CUDA GPW

| Capability | Status | Notes |
| ---------- | :----: | ----- |
| Γ RKS energy, forces and diagonal stress | ◐ | Job 5956311 compared periodic H₂ PBEsol, revPBE and RPBE with CP2K. The PBEsol cases also covered automatic, explicit and commensurate grid levels. The [single-grid CPU and CUDA replay](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family/REFERENCE.md#single-grid-γ-rks-derivative-check) passed CP2K 2026.2. The three H₂ cases and the PBEsol water dimer passed 1e−9 relative for energy, each force component and all three diagonal stresses. CUDA contracts forces on device. Strain runs on the host after retrieval. Shear is unsupported. [GPW RKS](../tutorial/methods/gpw-rks.md) |
| Γ UKS energy, forces and diagonal stress | ◐ | Single-grid H₃ PBE, PBEsol, revPBE and RPBE passed against CP2K and the same-node CPU for these quantities. Both backends match CP2K 2026.2 for the signed α HOMO, β HOMO and β LUMO within 1e−5 Ha. All eight empty-β H₂ spin levels agree between backends within 1e−9 relative at default screening. CUDA controls both spins through one SCF gate. UKS force assembly uses the host after retrieval. [GPW UKS](../tutorial/methods/gpw-uks.md) |
| Two-k-point RKS energy, forces and diagonal stress | ◐ | Displaced periodic Si₄ PBE passed with one and three grid levels. [Three-grid Si₄ input](https://github.com/MolCrafts/Atomiverse/blob/63bd02471e72aca6a759e73520454c557889338b/benchmarks/periodic/fixtures/si4-rks-kpoints-multigrid-pbe.inp) |
| Two-k-point UKS energy, forces and diagonal stress | ◐ | Single-grid H₃ PBE passed against CP2K and the same-node CPU. Three-grid H₃ remains open on CUDA. [Single-grid H₃ input](https://github.com/MolCrafts/Atomiverse/blob/63bd02471e72aca6a759e73520454c557889338b/benchmarks/periodic/fixtures/h3-uks-kpoints-pbe.inp) |
| Full method parity with CPU | ○ | Table stays ◐ until production depth + external pins |

## 5. Periodic response and analysis

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Periodic analytic forces | ✓ | ◐ | [pw/rks][pw-rks], [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA PW frozen analytic forces at Γ (fixed/FD RKS, fixed-spin UKS) and on multi-k restricted Fermi–Dirac meshes ([pw/nc-upf-v1](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-upf-v1/REFERENCE.md) 2³); quantity limits in §4 Python GPW weighted Fermi–Dirac forces and free energies match CP2K 2026.2 on displaced Al4, Al8 and Al32. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/rks) |
| Periodic cell stress | ◐ | ◐ | PW has scoped closed-form CPU semilocal fixed/FD/Gaussian and CUDA Γ fixed/FD LSDA/PBE-family tensors plus CUDA multi-k restricted Fermi–Dirac LSDA/PBE-family tensors (§4); other PW domains retain numerical paths. GPW public stress remains fixed-P orthorhombic diagonal strain FD; CUDA GPW uses host assembly |
| DFPT | ✓ | ○ | [response/dfpt][dfpt] Python Γ against QE 7.6 for fixed Si₂ and restricted Gaussian and MP1 Si₂ and Al₂. MP spin, higher orders and finite q remain open. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/dfpt) |
| FD phonons / ω(q) | ✓ | ○ | [response/phonons][phonons]: classical SW supercell/dispersion pins; isolated GPW Si₂ energy/full forces, stationary geometry and stretch pinned to actual CP2K 2026.2 outputs, with five unprojected near-zero modes [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/phonons) |
| Berry polarization | ✓ | ○ | [pw/berry-phase][pw-berry], [gpw/berry-phase][gpw-berry]; spin PW Python restricted and collinear phases against QE 7.6 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/berry-phase) |
| MLWF | ✓ | ○ | [pw/wannier][pw-wannier], [gpw/wannier][gpw-wannier]; spin Restricted Python replay against QE 7.6 and Wannier90 3.1.0 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/wannier) |

## 6. Periodic infrastructure

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Monkhorst–Pack k-mesh | ✓ | ✓ | [pw/rks][pw-rks], [gpw/rks][gpw-rks] |
| Block Davidson | ✓ | ✓ | [pw/rks][pw-rks]; exercised inside the method, no standalone product claim. CPU and CUDA certify the final band residual against `R = 0.1 × tol` Ha. Restricted fixed-occupation SCF uses up to three guard digits to limit orbital error in derivatives. Its working threshold is `G = min(R, max(1e-13 Ha, R/1000))`. Final post-SCF solves target `min(R/2, G)` for restricted fixed occupations and `R/2` otherwise. Restricted smeared SCF starts at 1e-3 Ha and tightens to 0.1× the best SCF residual, bounded below by `R` (QE `ethr` schedule). Restricted smeared CPU SCF also predicts non-accepting sweeps with PBE on the smaller LDA quadrature grid, applies V·ψ on a compact alias-free band grid, uses real BLAS at time-reversal-invariant k and reuses seeds/Ritz vectors; CUDA batches band FFTs and caches rotated KB columns (64 MiB) |
| NC-UPF (KB) | ✓ | ✓ | XML UPF (v2) and positional UPF v1 (QE 7.6 `read_upf_v1` record layout: sparse upper-triangle D, compact projector prefixes) read into one scalar NC operator, projectors through l = 3 ([f projectors][pw-nc-f]: displaced skew Si₂, Γ and 2³, f and f-free control vs QE 7.6 E/full F/six σ on CPU and A100); V_loc (over QE's 10 Bohr `msh` prefix), β, atomic-orbital and ρ_atom transforms (and the V_loc/β slopes for stress) are tabulated on QE's dq = 0.01 Bohr⁻¹ grid with its four-point Lagrange interpolation (CPU and the host setup of CUDA). [Displaced Si₂](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-upf-kb-force/REFERENCE.md): restricted Γ PBE/FD on CPU and A100 vs QE 7.6 on its explicit 60³ grid: free energy, all six total forces (KB components ≥0.0092 Ha/Bohr) and six stresses. [Skew Si₂, UPF v1](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-upf-v1/REFERENCE.md): off-diagonal same-l D (coupled and diagonal control), Γ and 2³ PBE/FD on CPU and A100 vs QE 7.6 E/full F/six σ. CPU contracts KB moments with one GEMM per projector panel; CUDA forms one weighted band adjoint per k and takes force and virial from it in one pass |
| NLCC (NC core correction) | ✓ | ◐ | XML UPF `PP_NLCC` on CPU; CUDA forces in the closed-form frozen-functional slice only (stress elsewhere by strain FD). [Displaced Si₂][pw-nlcc]: Γ PBE, RKS FD and fixed UKS, core on/off vs QE 7.6 E/−TS/full F/six σ. No positional UPF v1 core, no DFPT support. Public Python PW verifies both spin pairs. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nlcc/replay.py) |
| PW charge density cutoff (ecutrho) | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/density-cutoff) |
| GTH PP | ✓ | ◐ | CPU PW uses the public NC protocol and canonical radial operators; [external Si₂ project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/nc/README.md) pins E/full F and stress. CUDA builtin Si₂ now has a matched QE PBE/Γ/smearing E/full-F pin. CPU GPW retains its Gaussian-projector path; CUDA GPW remains partial |
| Explicit PW FFT grid | ✓ | ✓ | `PW::set_grid` (C++ CPU/CUDA and Python) fixes the dense grid like QE `nr1/nr2/nr3`; XC is then evaluated on that grid instead of the padded 3/2 (LDA) / 3× (GGA) quadrature. Without the call the grid is automatic [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/fft-grid) |
| FFT Poisson | ✓ | ✓ | [pw/rks][pw-rks], [gpw/rks][gpw-rks] |
| Martyna–Tuckerman Poisson | ✓ | ○ | [gpw/rks][gpw-rks], `gpw-water-pbe-mt` and [isolated product clipping with optional CP2K tail wrapping][gpw-rks] |
| OT minimizer | ✓ | ○ | [gpw/orbital-transformation][gpw-ot]; CPU DIIS/OT now share typed Driver execution, with current scoped lifecycle/MPI checks above. CUDA OT remains unsupported |
| Multigrid collocation | ✓ | ◐ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA MG energy CPU-twin slice exists |
| Metallic smearing | ✓ | ◐ | [pw/smearing][pw-smear], [gpw/rks][gpw-rks]; current CUDA PW Γ fixed/FD restricted/collinear E/F/strain-FD stress passes. Broader settings and CUDA GPW metallic support remain open. CPU PW LSDA MP1 with an empty minority seed now passes QE 7.6 energy, forces, stress and both strain checks at .025 and .04 Ry on Γ and 2×2×2. This supersedes the .04 Ry mesh failure in pw-analytic-stress-cpu-empty-spin. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) CPU collinear PW MP1 with an empty spin seed matches QE 7.6 for PBE, PBEsol, RevPBE and RPBE on H at Γ (.04 Ry) and 2×2×2 (.025 and .04 Ry), plus PBE H₂ on 2×2×2 (.04 Ry). Stress remains numerical. At .002 Ry on 2×2×2 meshes, both direct SCF and final-band calculations reproduce the negative MP1 minority populations reported by QE 7.6 for PBE H, PBEsol H and PBE H₂. The signed MP1 force checks also pass on those three meshes. |
| Bands / DOS post-process | ✓ | ○ | [PW Si₂ paths and meshes][pw-bands] (QE 7.6, fixed and FD, restricted and collinear), [gpw/bands-dos][gpw-bands] |
| GPW bands / DOS | ✓ | ○ | Si and smeared Na₂ spectra match CP2K 2026.2. Na₂ paths and meshes use analytic local GTH at 150 and 600 Ry with EPS_DEFAULT 1e-7. Grid sampling misses the Na₂ spectral gates and is checked separately for 150 Ry energy stability. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/bands-dos) |

## 7. Validation gaps

The entries distinguish observed numerical failures from qualification and
coverage gaps.

| State | Scope | Evidence / remaining check |
| ----- | ----- | -------------------------- |
| Historical CPU baseline (2026-10-25) | Registered Gaussian, PW, GPW and composed workflows | 1785 units and all 68 enabled cases passed; all 301 reported section times were ≤60 s (maximum 52.4 s). The independent installed XC project passed RKS/UKS energies, full forces and lifecycle checks after relocation. CPU only; CUDA still requires GH200 validation. |
| Pending broader qualification | Molecular functional/basis/system range; GPW functional variants | The current live matrix closes specific RKS/UKS energy/full-force combinations, including PBE0 and spherical def2-SVP. Other systems, functionals, providers and GPW variants do not inherit those passes. |
| Partial matched-model qualification | DFT+U | [H₃ Γ UKS][gpw-u] covers printed s diagonals and traces. CP2K omits DZV off-diagonals. Net stress, multi-k and CUDA remain open. |
| Verified model and scalar boundary repair | Standard CAM-B3LYP | New standard-model evidence passes molecular E/full F and normal-domain scalar/ITYH checks. The original four failed standard-CAM comparisons remain historical records. CPU CAM and each of B88, ITYH, VWN5 and LYP pass the 1e-12 channel gate on the expanded grid. All 14 molecular CAM workloads pass. |
| Pending oracle replacement | XDM | Literature supplies formulas; the numerical pins are Python reimplementations. Obtain numbers printed by an independent established engine for the same free-atom model. |
| Partial algorithm coverage | Closed-form PW cell stress, CPU and CUDA | Scoped waves qualify CPU Γ/supported general-k semilocal fixed/FD/Gaussian RKS/populated UKS, Γ/full 2×2×2 LSDA empty-seed fixed/FD/Gaussian/MP1 and LSDA/PBE-family MP1 RKS/populated UKS with signed occupations and spin densities; CUDA Γ RKS fixed/FD and fixed nonempty UKS LSDA/PBE-family have their own native evidence. CUDA Γ H₃ UKS FD additionally passes PBE and PW86PBE. Higher MP orders, PW86PBE MP1, CPU empty-seed PBE-family MP1 and wider LSDA tails and broader CUDA UKS FD/Gaussian/MP/k remain open; numerical NSCF strain gates do not qualify closed-form implementations. |
| Partial response coverage | Methfessel–Paxton DFPT | Signed occupations and their derivatives enter the restricted Γ MP1 response. Spin, higher orders and finite q still require independent phonon references. |
| Backend-specific treatment | LSDA × MP signed density near zero | CPU collinear PW LSDA MP1 uses QE's clipped polarization for empty and populated spin channels. CUDA retains the linear continuation with exact partials. The Γ H₃ reference and ±xx results in `pw-mp-density-boundary` document the earlier shared law. CUDA MP stress still uses strain-FD. |
| Verified repaired slice | Molecular spherical XC forces and range-separated integrals | CPU evidence: correct Cartesian density dual, erf Rys-root mapping and analytic derivatives, and the missing UKS long-range term. The follow-up standard-CAM repair has its own separate evidence; the earlier native-composition FD checks do not substitute for standard-functional pins. |
| Verified repaired slice | CUDA PW XC quadrature and derivative results | GH200 evidence: 37 actual units, public result/reuse checks, builtin Si₂ QE E/full-F pin, original-source negative control and zero-error padded-stage memcheck. Private LSDA/PBE quadrature now matches CPU; force/stress results carry their own SCF status. Spin×smearing stress rejects the missing occupation derivative path. No GPW or general device-residency qualification follows from these checks. |
| Pending public-consumer coverage | GPW dispersion forces/stress | 17 CPU section sources across D3, TS, MBD, Hirshfeld and XDM still include `internal/`. Their energy pins do not certify the whole F/σ surface. |
| Verified repaired slice | GPW finite-displacement Si₂ phonons | [response/phonons][phonons], `gpw-fd-phonon-si`: actual MT Poisson and matching Gaussian-product density/force contractions; CP2K stationary input replaces the nonstationary frequency fixture. Original energy/full-force, five raw modes below 80 cm⁻¹, stretch and 60 s bounds retained. |
| Verified repaired slice | GPW UKS forces / O₂ stress | Coupled-spin DIIS, energy-only XC for strained energies and reuse of the accepted SCF state remove redundant work. Both existing sections pass their numerical gates within 60 s at the declared 8 threads; this is section-runtime evidence, not a matched-engine speedup claim. |
| Rechecked declared CPU envelope | Γ RI/SCS-MP2, UKS+U/OT repeatability, second-gen CP OT | Surviving registered sections pass their original numerical and runtime gates. This does not close the DFT+U projector-definition mismatch or qualify unregistered settings. |
| Verified PW XC/response repair | GGA quadrature, joint-spin SCF and finite-q C(q) | Historical captures and current scope: fixed 3/2 LDA and 3x GGA quadrature with adjoint projection, shared Pulay mixing for ground-state/response solves, true Fourier C(q), and exact-zero empty-channel density. Current 14-case recheck retains the original science and 60 s section bounds, with no force/ASR projection. |
| Partial device product | CUDA GPW; broader CUDA PW metallic/spin settings | GPW public methods now use Frame/Kind and typed Driver execution; remaining scientific-state transfers and host force/stress assembly have separate residency tasks. CPU-twin sections do not qualify every physical combination. |
| Blocked by missing engine work | Periodic hybrids, meta-GGA, GAPW/PAW | No matched implemented periodic path; meta-GGA also lacks a τ channel. Stock VV10 has no CP2K `TYPE VV10` twin. |

The PW references also contain matched Quantum ESPRESSO timing/output records.
Those output values are not automatically correctness gates: e.g.
`pw-pbe-gga-si` still asserts symmetry and GGA activation. GPW timing records
affected by OpenMP binding require an unbound re-measurement before quoting a
current performance gap. No new performance qualification is implied here.

[scf-rks]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rks/REFERENCE.md
[scf-uks]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks/REFERENCE.md
[scf-roks]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/roks/REFERENCE.md
[scf-td]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/REFERENCE.md
[scf-disp]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/REFERENCE.md
[mol-xdm]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/molecular-xdm/REFERENCE.md
[d3-bj]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/molecular-d3-bj/REFERENCE.md
[d3-zero]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/molecular-d3-zero/REFERENCE.md
[mol-ts]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/molecular-ts/REFERENCE.md
[pw-rks]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/rks/REFERENCE.md
[pw-spin]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/collinear-spin/REFERENCE.md
[pw-d3]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/periodic-dispersion/REFERENCE.md
[pw-ts]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/ts-dispersion/REFERENCE.md
[pw-d2]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/d2-dispersion/REFERENCE.md
[pw-nlcc]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nlcc/REFERENCE.md
[pw-nc-f]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-f-projectors/REFERENCE.md
[pw-smear]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/smearing/REFERENCE.md
[pw-bands]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/bands-dos/REFERENCE.md
[pw-cell]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/variable-cell/REFERENCE.md
[pw-berry]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/berry-phase/REFERENCE.md
[pw-wannier]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/wannier/REFERENCE.md
[gpw-rks]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/rks/REFERENCE.md
[gpw-uks]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/uks/REFERENCE.md
[gpw-u]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/dft-plus-u/REFERENCE.md
[gpw-ot]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/orbital-transformation/REFERENCE.md
[gpw-d2]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/d2/REFERENCE.md
[gpw-d3]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/d3/REFERENCE.md
[gpw-d4]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/d4/REFERENCE.md
[gpw-ts]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/tkatchenko-scheffler/REFERENCE.md
[gpw-mbd]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/mbd/REFERENCE.md
[gpw-hirshfeld]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/hirshfeld/REFERENCE.md
[gpw-xdm]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/xdm/REFERENCE.md
[gpw-vdw]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/vdw-df/REFERENCE.md
[gpw-mp2]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/periodic-mp2/REFERENCE.md
[gpw-bands]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/bands-dos/REFERENCE.md
[gpw-berry]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/berry-phase/REFERENCE.md
[gpw-wannier]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/wannier/REFERENCE.md
[bomd]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/bomd/REFERENCE.md
[cpmd]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/car-parrinello/REFERENCE.md
[sgcp]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/second-gen-cpmd/REFERENCE.md
[xlbomd]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/xl-bomd/REFERENCE.md
[dfpt]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/dfpt/REFERENCE.md
[phonons]: https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/phonons/REFERENCE.md
