# Density-Functional Theory

Tutorial: [KS](../tutorial/ch05-kohn-sham-dft.md) · [hybrids](../tutorial/ch06-hybrid-dft.md) · [PW](../tutorial/ch08-plane-wave.md) · [GPW](../tutorial/ch09-gpw.md).

Molecular KS shares the Gaussian SCF loop with
[Hartree–Fock](hartree-fock.md). Periodic DFT (plane-wave + GPW) lives in
§4–6. Legend: [Roadmap index](index.md).

The tables give the state of each method and the system, quantity and settings
that were compared. A pass covers only that combination. Links to evidence
point to the commit that held the comparison with another program.

## GPW grids and k-points against CP2K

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
and 1.54×10⁻⁹ Ha/Bohr³ across the three diagonal stresses (GH200, Atomiverse `ad618aa4c`, campaign `f570bcc3b1974c3b9a6616b426ad4b3e`).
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
Atomiverse `867b8de04` ran four H₂ grid settings on GH200.
All 24 cold and warm invocations passed. For the explicit list, the largest
errors against CP2K across both native methods were 6.55×10⁻¹⁰ Ha in
total energy, 1.20×10⁻⁸ Ha/Bohr across six force components and
6.45×10⁻¹⁰ Ha/Bohr³ across the three diagonal stresses. CUDA also matched
the AArch64 CPU in each component within the same tolerances. The campaign
ID is `46bdd618095344248c34536a6a9cc787`.
[Manual-grid H₂ input](https://github.com/MolCrafts/Atomiverse/blob/867b8de04e1bfa7a434aad6660a0ce92ea35f316/benchmarks/periodic/fixtures/h2-rks-manual-multigrid-pbesol.inp).

Across the five automatic-grid inputs (three H₂ settings, Si₄ and H₃),
the CPU grid constructor matched CP2K on all 48 axis lengths across the
grid levels.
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

The CPU GGA gradient and divergence compute wavevectors from the current
cell during the FFT traversal. On a 75 × 60 × 45 grid, 32 changes of cell
length leave the process at its warmup peak. For a plane wave on the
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
(commit `a4ed93a9f`). Across all cold and warm runs the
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

The automatic, manual and commensurate runs on GH200 repeated shared inputs.
Pairing the same program,
physical settings and cold or warm phase gave 70 comparisons, including
the CP2K repeats. Across the Atomiverse AArch64 CPU and CUDA comparisons,
the largest changes between builds were at most 7.11×10⁻¹³ Ha in energy,
2.70×10⁻⁷ Ha/Bohr in any atomic force component and 5.72×10⁻¹¹ Ha/Bohr³
in any diagonal stress component.

For the periodic H₂ PBEsol cell of 12 × 11 × 9.4 Bohr, CPU and CUDA
`GpwDft` with `commensurate = true` use nested grids of 80 × 72 × 60,
40 × 36 × 30 and 20 × 18 × 15 at 384, 96 and 24 Ry. The run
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

In the automatic MGRID scientific acceptance campaign,
Atomiverse `6fb522714` and CP2K 2026.2 (`c92cc08`) ran on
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
of each centered case on GH200 (`5c78135f2`). Force
errors include every atom and Cartesian component. Stress errors cover xx,
yy and zz. The run at `647de20b3` completed all 24 cold and warm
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
agreed at CP2K's printed precision. On GH200, `8a8424d7c` completed all 12 cold and warm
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

| Feature | Commit | Samples | Energy (Ha) | Force (Ha/Bohr) | Diagonal stress (Ha/Bohr³) |
| --- | --- | ---: | ---: | ---: | ---: |
| automatic MGRID | `03edf6817` | 32 | 2.04×10⁻⁶ | 5.89×10⁻⁶ | 5.34×10⁻⁷ |
| manual MGRID | `788e185e9` | 28 | 9.98×10⁻⁷ | 5.89×10⁻⁶ | 5.34×10⁻⁷ |
| COMMENSURATE and full periodic GPW | `1043660a4` | 84 | 2.04×10⁻⁶ | 5.89×10⁻⁶ | 5.34×10⁻⁷ |
| Γ-centered sampling | `d19fedbec` | 16 | 1.90×10⁻⁶ | 1.41×10⁻⁶ | 3.08×10⁻⁸ |
| explicit k-point weights | `754324648` | 12 | 3.85×10⁻⁸ | 1.35×10⁻⁶ | 4.41×10⁻⁸ |
| inversion reduction | `bd6301e49` | 8 | 3.86×10⁻⁸ | 1.16×10⁻⁶ | 1.16×10⁻⁹ |

## Open work

- **GPW propagators**: mount Car–Parrinello, second-generation CP and XL-BOMD
  without `GPWEvaluator`.
- **CUDA GPW**: UKS with several grid levels and larger k meshes; device cold
  start; grid and density data that force paths still upload again; stress
  assembly on the device.
- **Closed-form PW stress on CPU**: PBE-family MP1 from an empty minority seed
  keeps the numerical stress. With Fermi–Dirac or Gaussian filling, a
  spin-GGA minority tail near zero density gives a large potential, and the
  final-band check rejects it. See the
  [operator derivatives](../developer/pw-analytic-stress.md).
- **Closed-form PW stress on CUDA**: Gaussian and MP filling, and spin on
  general k meshes.
- **GPW cell stress**: general cells, shear and analytic derivatives.
- **Molecular KS on CUDA**: UKS, GGA, hybrids and analytic forces.
- **External XC providers**: PW, GPW and CUDA.
- **Meta-GGA**: kinetic-energy density for r2SCAN and TPSS.
- **Periodic hybrids**: PBE0 and HSE exchange.
- **Dispersion**: force and stress coverage of D3, D4, TS and MBD, and an
  independent reference for XDM.
- **DFT+U**: other shells, several k-points, RKS, OT, stress and CUDA.
- **Response**: MP filling with spin or finite q, analytic CPKS and Hessian.
- **CUDA analysis**: bands, DOS, phonons, Berry polarization and MLWF.
- **AIMD**: reuse of the density and orbitals between geometries.
- **Larger extensions**: PAW, USPP, GAPW, noncollinear spin, spin–orbit
  coupling and several GPUs.

## Molecular campaign

Campaign `9d6af9a65069414b83d739d432387d79`; profile `linux-x86_64-cpu1-acceptance`; tier `acceptance`.


| Capability ID | Capability | CPU | CUDA | Evidence |
| --- | --- | :---: | :---: | --- |
| `dft.rks.energy` | RKS molecular energy | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `dft.rks.gradient` | RKS molecular gradient | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `dft.uks.energy` | UKS molecular energy | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `dft.uks.gradient` | UKS molecular gradient | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |

## 1. Molecular Kohn–Sham

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| RKS / UKS | ✓ | ◐ | [scf/rks][scf-rks], [scf/uks][scf-uks]. Water LSDA/STO-3G covers total energy, grid electron count and XC energy against PySCF 2.15.1. CUDA RKS supports this energy path with H, C, N, O and F. CUDA UKS, other functionals and gradients remain open. |
| ROKS | ✓ | ○ | [scf/roks][scf-roks]: energy + analytic gradient. Python ROKS.calc_energy: triplet O₂ LSDA energy and determinant spin against PySCF [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/roks) |
| RKS / UKS analytic gradient | ✓ | ○ | Campaign `2026-10-26-dft-wave2`: full forces of LSDA, PBE, PBE0, the PBE family and standard CAM; spherical def2-SVP for PBE/PBE0/CAM, including non-symmetric water and empty-spin H₂⁺. The archived external-provider pins cover scaled Slater only. Spherical def2-SVP PBEsol, revPBE and RPBE moving-grid forces agree with PySCF 2.15.1 on water, asymmetric water, H₂⁺ and triplet O₂. [scf/gga-family-def2svp](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/gga-family-def2svp/REFERENCE.md) PBEsol also matches all 69 components for the seven-water chain with terminal OH. |
| UKS ΔKS frozen IMOM | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks/delta-ks) Alpha and beta promotions in neutral and ionized water. LSDA/STO-3G energies, projections and final occupations agree with PySCF 2.15.1. [evidence](../../python/tests/test_uks_beta_imom.py) |
| External CPU XC provider | ✓ | ○ | [Independent installed project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/xc/README.md); batched rho/sigma contract on existing RKS/UKS, energy + first derivatives; the cited force pins exercise rho-only exchange. No injected PW/GPW, ROKS, meta-GGA, hybrid or response kernel support for callbacks. Python RKS and UKS energies and analytic forces cover both density and gradient-product callbacks against PySCF 2.15.1. [evidence](../../python/tests/test_ks_provider.py) |
| ROKS analytic gradient | ✓ | ○ | [scf/roks][scf-roks], `roks-grad-o2-sto3g`: PySCF full gradient. Python ROKS.calc_forces: triplet O₂ LSDA against PySCF with full grid response [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/roks) |
| RKS / UKS Hessian | ✓ | ○ | [scf/rks][scf-rks], [scf/uks][scf-uks]: `Hessian<Method>::run`, FD of analytic forces, PySCF FD-gradient pins (not full CPKS). Python `scf.Hessian(ks).run(frame)` supports both references. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rks) [evidence](../../python/tests/test_uks_lsda_hessian.py) Pure Cartesian all-electron UKS LSDA now uses analytic coupled spin response and moving-grid second derivatives. Other supported UKS and RKS cases use force differences. [evidence](../../tests/cpu/scf/test_response.cpp) |
| RKS / UKS exact exchange override | ✓ | ○ | [evidence](../../python/tests/test_scf.py) |
| Molecular DFT+U / ΔSCF-DFT / GKS | ◐ | ○ | UKS ΔKS with frozen IMOM. Molecular DFT+U and GKS are open; periodic DFT+U is GPW (§4). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks/delta-ks) GKS update superseding the open status above. CPU noncollinear molecular LSDA covers SCF and fixed-density energies, XC and effective potentials against PySCF 2.15.1. Other GKS functionals and gradients remain open. [evidence](../../python/tests/test_gks.py) CPU GKS also supports multi-collinear PBE for SCF and fixed-density energies, XC and effective potentials against PySCF 2.15.1 with mcfun 0.3.0. Molecular DFT+U and GKS gradients remain open. [evidence](../../python/tests/test_gks_multicollinear_pbe.py) |
| Molecular D3(BJ) and D3(0) three-body ATM | ✓ | ○ | [evidence](../../python/tests/test_d3_molecular_atm.py) |
| Molecular PBE RKS Tkatchenko–Scheffler energy | ✓ | ○ | Isolated neutral H/C/O, STO-3G and Fine grid, post-SCF energy only. [evidence](../../python/tests/test_molecular_ts_rks.py) The energy-only restriction is lifted for gapped singlets. Relaxed forces include the moving grid and PBE density response. [evidence](../../python/tests/test_ts_rks_forces.py) |
| Molecular MBD@rsSCS | ✓ | ○ | Isolated neutral closed-shell RHF/STO-3G molecules containing H, C and O support analytic forces with moving-grid and density response of the Hirshfeld volumes. Fixed ratios give energy and screened polarizabilities only. [Python](../../python/tests/test_mbd.py) and [screening derivatives](../../tests/cpu/gpw/internal/test_mbd_dispersion.cpp). [evidence](../../tests/cpu/scf/test_mbd.cpp) |
| Molecular XDM H/O free atoms | ✓ | ○ | [evidence](../../python/tests/test_xdm.py) |
| Python access to molecular TS volumes and forces with retained RHF | ✓ | ○ | [evidence](../../python/tests/test_tkatchenko_scheffler.py) |
| Molecular PBE RKS and UKS with D4 energy and analytic forces | ✓ | ○ | [evidence](../../python/tests/test_scf.py) |
| Molecular D3(BJ) through Python Evaluate | ✓ | ○ | [evidence](../../python/tests/test_d3bj.py) |

## 2. Functionals (molecular + shared)

Hand-coded; libxc is an optional test oracle only (`ATV_BUILD_XC_ORACLE`).

| Rung / functional | CPU | CUDA | Notes |
| ----------------- | :-: | :--: | ----- |
| LSDA (Slater+VWN5) | ✓ | ✓ | CPU molecular: [scf/roks][scf-roks]; CUDA PW LDA/spin: [pw/rks][pw-rks], [pw/collinear-spin][pw-spin]; PW LDA has a broad ABINIT-class energy band |
| PZ81 (Slater + Perdew–Zunger) | ◐ | ◐ | CPU and CUDA resident FD `PW` Γ energy, full forces and six analytic stress components against QE 7.6 for skew Al₂ RKS and magnetic H₃ UKS with FD occupations and paired VWN5 controls. Both also cover fixed fully polarized H₂. See [`pw/pz81/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pz81/REFERENCE.md). |
| PW92 correlation base | ✓ | ◐ | Molecular RKS and UKS with standalone PW92 correlation and analytic forces on CPU. CUDA uses PW92 inside PBE. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/pw92) |
| PW Slater exchange with PW92 correlation | ✓ | ○ | `PW(xc="PW92")` energy, forces and stress, restricted and collinear. The point values agree with LibXC 7.2.2. [evidence](../../tests/cpu/xc/test_xc_functional.cpp) |
| LibXC 7.2.2 analytic spin PBE endpoints | ✓ | ✓ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/xc_spin_domain) |
| Molecular PW86PBE | ✓ | ○ | RKS and UKS energies and analytic forces against PySCF 2.15.1 with full grid response. [scf/pw86pbe](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/pw86pbe/REFERENCE.md) |
| M06-2X molecular energy and gradient | ✓ | ○ | Molecular RKS and UKS with 54% exact exchange. Energies and analytic forces with full grid response for water, OH and H against PySCF 2.15.1, spherical def2-SVP. [evidence](../../python/tests/test_m06_2x.py) C++ checks each stationary OH orientation separately and includes the water cation. [evidence](../../tests/cpu/scf/test_mean_field_method.cpp) Full gradient at the same orbitals [evidence](../../tests/cpu/scf/internal/test_gradient.cpp) |
| Molecular ωB97X | ✓ | ○ | Original ωB97X RKS and UKS energies and analytic moving-grid forces agree with PySCF 2.15.1 for water, OH and H. The six spin-point channels agree with LibXC 7.2.2 to 1e-12 scaled by the larger of one and the reference magnitude. [evidence](../../python/tests/test_wb97x.py) |
| PBE | ✓ | ✓ | CPU molecular energy: [scf/tddft][scf-td]; GPW: [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA PW: [pw/rks][pw-rks], [pw/collinear-spin][pw-spin]; see PW limits below |
| BLYP | ✓ | ○ | [scf/rks][scf-rks], `blyp-water-sto3g`; GPW reachable, not separately pinned |
| PBEsol / revPBE / RPBE | ◐ | ◐ | Campaign `2026-10-26-dft-wave2`: CPU molecular RKS/UKS energies and full forces against PySCF. Periodic actual-QE/CP2K pins: [pw/pbe-family](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pbe-family/REFERENCE.md), [gpw/pbe-family](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family/REFERENCE.md). PW fixed/FD RKS/UKS and GPW RKS energies, full forces and supported stresses agree between CPU and CUDA. Independent PW pins cover CPU FD eight-k RKS/UKS and CUDA Γ fixed RKS with six stresses. Broader periodic ranges and molecular CUDA KS are open. Molecular RKS and UKS with spherical def2-SVP agree with PySCF 2.15.1 for 21 energies and 12 full force arrays. [scf/gga-family-def2svp](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/gga-family-def2svp/REFERENCE.md) — CPU Python PW at Γ matches QE 7.6 for energy, full forces and six stresses on explicit FFT grids. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/pbe-family/qe-periodic-python.jsonl) The spherical PBEsol UKS doublet on seven waters and OH matches PySCF for energy and all 69 force components. CPU PBEsol RKS matches PySCF 2.15.1 on chains of 12 and 16 waters with spherical def2-SVP. |
| optB88 | ✓ | ○ | GPW (with vdW-DF); no end-to-end pin (cases removed) Molecular RKS and UKS with original PW92, energies and analytic forces [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/optb88-molecular) |
| BP86 / other GGA catalog | ○ | ○ | |
| Meta-GGA (TPSS, r2SCAN, …) | ◐ | ○ | Molecular CPU grid engine carries the τ channel (ωB97M below); no other meta-GGA is wired apart from molecular M06-2X. TPSS and r2SCAN remain open. [evidence](../../python/tests/test_m06_2x.py) M06-2X spin and kinetic density derivatives [evidence](../../tests/cpu/xc/test_xc_functional.cpp) |
| ωB97M-V / ωB97M (no VV10) | ◐ | ○ | CPU Gaussian RKS/UKS `XCType::WB97M` (range-separated meta-GGA hybrid, erf ERIs, def2-TZVPPD + def2-ECP): energy and analytic forces without VV10 against offline PySCF 2.15.1 pins. `set_vv10(true)` adds the self-consistent VV10 term to RKS/UKS energies: total and nonlocal energy of water and its cation against PySCF 2.15.1 (`python/tests/test_vv10.py`). Python RKS/UKS accept `xc="WB97M"`. Forces, response and CUDA of VV10 are open. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/wb97m) CPU Python `atv.xc.evaluate_xc` evaluates semilocal WB97M points and grids with both spin kinetic energy densities. Energy per volume and all seven partials match PySCF 2.15.1 / LibXC 7.2.2. [evidence](../../python/tests/test_xc.py) |
| B3LYP | ✓ | ○ | Gaussian only; [scf/rks][scf-rks], `b3lyp-fused-jk-h2o`: energy |
| PBE0 | ✓ | ○ | Public RKS and UKS energies and full moving-grid forces on the eight STO-3G and spherical def2-SVP campaign rows, with PySCF exchange-disabled controls. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/pbe0) |
| CAM-B3LYP | ◐ | ◐ | Short-range ITYH-B88 and VWN5; RKS/UKS energy/full-force pins include spherical def2-SVP. CPU and CUDA pass all 108 six-channel points and 30 standalone ITYH triples at 1e-12. Worst scaled CAM errors against LibXC are 9.49e-15 and 1.12e-14 respectively. CUDA also matches CPU on 302 switch and vacuum probes in all three precision modes. Periodic and device molecular CAM remain open |
| Other RSH / screened hybrids | ○ | ○ | |
| B2PLYP | ✓ | ○ | [scf/rks][scf-rks], `b2plyp-h2o`: hybrid KS + scaled RMP2 energy via `RKS.b2plyp(frame)`. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rks) |
| Other double hybrids | ○ | ○ | |
| HF-3c / PBEh-3c / … | ◐ | ○ | [HF-3c molecular energies](../../python/tests/test_hf3c.py) with MINIX, D3(BJ), gCP and SRB on S22-4 and S22-8. [Standalone molecular gCP](../../python/tests/test_gcp.py) supplies energies and analytic forces for both fits. [Spherical def2-mSVP](../../python/tests/test_scf.py) includes automatic def2-ECP. Full PBEh-3c and the other composites remain open. |

## 3. Dispersion and nonlocal correlation

| Method | Molecular | GPW | CUDA | Notes |
| ------ | :-------: | :-: | :--: | ----- |
| D3 zero | ✓ | ✓ | ◐ | Molecular E/F via CPU and CUDA `Evaluate` and `scf::D3Zero`: isolated PBE with [two-body defaults][d3-zero] (simple-dftd3 1.7.0). CPU also supports [molecular ATM](#1-molecular-kohnsham) with positive `s9`. CUDA supports only the two-body molecular term. [gpw/d3][gpw-d3]: E, stress and ATM pins; force/ATM sections still include private headers. GPW ATM stress uses the complete energy strain derivative; the standalone internal D3 virial lacks the direct ATM term |
| D3-BJ | ✓ | ✓ | ◐ | Isolated two-body E/F via CPU and CUDA `Evaluate` and `scf::D3BJ` with [PBE and ωB97M pins][d3-bj] (simple-dftd3 v1.7.0 reference set, Z = 1..103; composed beside RKS/UKS, no `d3bj` flag), dual-oracle pins in [`tools/pyscf_oracle/wb97m_d3bj_cpu.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/pyscf_oracle/wb97m_d3bj_cpu.md), [scf/dispersion][scf-disp]; GPW E: [gpw/d3][gpw-d3]; GPW force/stress sections still include private headers |
| PW D3 zero / BJ (+ATM) | — | — | ✓ | CPU and CUDA PW E/F/σ: [pw/periodic-dispersion][pw-d3], QE 7.6 pins for H and O; other elements are rejected |
| GPW D2 | — | ◐ | ◐ | Standalone CPU and CUDA GpwDft energy, full forces and diagonal stress for periodic Γ RKS PBEsol H₂ and a water dimer with explicit parameters. [CP2K 2026.2 pins][gpw-d2] |
| PW D2 | — | — | ✓ | CPU and CUDA PW E/F/σ: [pw/d2-dispersion][pw-d2], QE 7.6 pins for skew H₂O and displaced SiC; Grimme 2006 table for Z = 1..86, any functional (s6 is explicit) |
| PW TS | — | — | ✓ | CPU and CUDA restricted Γ PBE with Fermi–Dirac occupations and UPF atomic densities. [QE 7.6 Si₃ pins][pw-ts] cover self-consistent energy, site volumes, forces and stress. CUDA requires CUDA 12.4 or later. All ten Si₃ decks meet the 1e−9 componentwise CPU parity bound. Other species lack public reference coverage. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/ts-dispersion) |
| D4 | ✓ | ✓ | ◐ | CPU and CUDA isolated PBE-D4 E/F with EEQ and ATM off/on (dftd4 4.3.1): [scf/dispersion][scf-disp]. CPU GPW E/F/σ + ATM: [gpw/d4][gpw-d4], dftd4 pins · CPU Python replay of all six molecular pins. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/d4-molecular.py) |
| TS | ◐ | ✓ | ◐ | [Molecular TS][mol-ts] on CPU and CUDA for isolated RHF/STO-3G H, C, O densities with moving-grid Hirshfeld and relaxed CPHF forces, tested against PySCF, HORTON and libMBD. [gpw/tkatchenko-scheffler][gpw-ts], [gpw/hirshfeld][gpw-hirshfeld]; free-atom periodic E pinned to libMBD; force/stress public-consumer coverage incomplete. |
| MBD@rsSCS | ✓ | ✓ | ○ | Molecular CPU supports relaxed forces including Hirshfeld volume response for isolated neutral closed-shell H/C/O at RHF/STO-3G. Fixed ratios give energy and screened polarizabilities only. GPW [MBD][gpw-mbd] and [Hirshfeld][gpw-hirshfeld] have libMBD energy checks. GPW force and stress coverage through the public API remains incomplete. [evidence](../../tests/cpu/scf/test_mbd.cpp) |
| XDM | ◐ | ◐ | ◐ | CPU and CUDA molecular `scf::XDM` on matched neutral restricted H/O STO-3G determinants with supplied atom splines, two-body BJ energy and fixed-parameter forces ([postg pins and componentwise CPU/CUDA replay][mol-xdm]). No density response. [gpw/xdm][gpw-xdm]: free-atom path; numerical pins are independent Python reimplementations, not an accepted external oracle; private-header leaks also remain |
| vdW-DF / rVV10 | ○ | ✓ | ○ | [gpw/vdw-df][gpw-vdw]: SC nonlocal potential + F/σ in the recorded envelope |
| vdW-DF2 / optB88-vdW | ○ | ◐ | ○ | Same kernel path; no end-to-end pin (cases removed) |
| VV10 (stock) | ○ | ✓ | ○ | CPU GPW supports self-consistent original VV10 with [periodic PySCF 2.15.1 energy and potential pins](../../tests/cpu/gpw/internal/test_vv10.cpp) and the [`gpw-vv10` force regression](../../regressions/catalog.py). CP2K 2026.2 offers only revised VV10 in its nonlocal dispersion options. Molecular RKS and UKS include VV10 in ωB97M-V. |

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
| Γ / k-point UKS | ✓ | ◐ | CPU: [pw/collinear-spin][pw-spin], [gpw/uks][gpw-uks]; CUDA PW collinear subset. CUDA GPW covers Γ H₃ and single-grid two-k-point H₃, not multi-k multigrid UKS. For Γ H₃ with four PBE variants, the CPU Python GPW benchmark compares energy and forces with CP2K and checks that the signed Mulliken populations sum to the prescribed electron-count difference, Nα − Nβ = 1. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family) |
| Periodic LDA / GGA | ✓ | ✓ | Cases above; no periodic hybrid / meta-GGA |
| Periodic DFT+U | ◐ | ○ | [gpw/dft-plus-u][gpw-u]: CPU Γ UKS H₃ PBE net Mulliken matches CP2K 2026.2 for energy, EU, forces and printed occupations. Multi-k and stress remain gross only for SCF calculations. Frozen Γ UKS net and gross potentials give spin-resolved bands along Γ–X. [evidence](../../python/tests/test_gpw.py) |
| Periodic dispersion | ◐ | ◐ | See §3: method-dependent E/F/σ evidence; PW D3 and D2 run on CPU and CUDA; GPW D2 covers standalone CPU and CUDA Γ solves; GPW XDM has no external oracle. Python CPU PW accepts D2 and reproduces nine QE 7.6 decks. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/d2-dispersion) CPU PW TS uses total valence density for fixed and Fermi–Dirac occupations on restricted and collinear k meshes. QE 7.6 Si₃ comparisons use matching finite-support atomic profiles. CUDA TS remains restricted Γ with Fermi–Dirac occupations. [evidence](../../python/tests/test_pw_ts_ensembles.py) |
| Periodic RI-MP2 / SCS-MP2 (Γ) | ✓ | ○ | [gpw/periodic-mp2][gpw-mp2]: CP2K correlation-energy pins; declared CPU sections rechecked with PySCF 2.15.1 for PBE H₄ spin components and scaled totals at Γ. [evidence](../../python/tests/test_gpw.py) |
| PW signed MP1 forces from an empty minority seed | ✓ | ○ | PBE and PBEsol H at Γ and 2×2×2, plus PBE H₂ on the mesh. Ten polarized QE 7.6 pins, including signed .002 Ry tails. Stress remains numerical. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) |
| PW post-force collinear minority eigenvalues and occupations | ✓ | ○ | PBE spin levels after forces against QE 7.6 for H and H₂ with signed MP1 and H with a zero Gaussian minority (rounded_pw92=True). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) |
| GPW explicit Gaussian basis and GTH potential | ✓ | ○ | [evidence](../../python/tests/test_gpw.py) |
| PW PBE fixed empty-spin mesh energy and forces | ✓ | ○ | The 4.20 Å triplet H₂ mesh passes against a fully polarized QE 7.6 start on CPU. The original cold start misses both limits. No stress qualification. |
| PW same-element species | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/same-element-species) |
| PW independent half-step mesh offsets | ✓ | ○ | QE 7.6, displaced Si₂ with PBE and Fermi–Dirac smearing. Folded 2×2×3 grids with 000 and 101 offsets agree in free energy, forces and stress. [Full and folded points and weights](../../tests/cpu/electronic/test_k_points.cpp). [evidence](../../tests/cpu/planewave/test_pw.cpp) |
| Frozen GAPW one-center Hartree correction | ✓ | ○ | Projected Γ densities, [local energy and populations](../tutorial/ch09-gpw.md#frozen-gapw-one-center-electrostatics). [evidence](../../python/tests/test_gapw_augmentation.py) |
| Frozen GAPW one-center PBE XC correction | ✓ | ○ | Restricted Γ projections, [local energies and primitive potentials](../tutorial/ch09-gpw.md#frozen-one-center-pbe-exchange-and-correlation). [evidence](../../python/tests/test_gapw_xc.py) |
| Self-consistent GAPW Γ RKS PBE energy | ✓ | ○ | Neutral H, C and O, DZVP-ALL, [periodic energies and occupied levels](../tutorial/ch09-gpw.md#self-consistent-all-electron-gapw). [evidence](../../python/tests/test_gapw_rks.py) |
| PW BLYP RKS and UKS Fermi–Dirac stress | ✓ | ○ | Γ Si₂, magnetic skew H₃ and Si₃₂ against QE 7.6, including free energy, forces and all six analytic stress components. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/blyp) |
| PW BLYP RKS and UKS fixed, Gaussian and MP1 stress | ✓ | ○ | Analytic stress at Γ on skew Si₂ and H₃ cells against Quantum ESPRESSO 7.6, including a fully polarized MP1 seed. [evidence](../../python/tests/test_pw.py) [evidence](../../tests/cpu/planewave/internal/test_frozen_functional_virial.cpp) |
| Periodic UMP2 / multi-k MP2 | ✓ | ○ | GPW PBE doubles at Γ and on a full three-point mesh agree with PySCF 2.15.1 within 1e-5 Ha per cell for H₃ (2α, 1β) and H₄. The unrestricted mesh reference uses the equivalent folded determinant. [evidence](../../python/tests/test_gpw.py) |
| Periodic dRPA / URPA | ◐ | ○ | Restricted Γ PBE H₂, H₄ and water pinned to CP2K 2026.2 RI-RPA. URPA, multi-k and finite-q validation remains open. [evidence](../../python/tests/test_gpw.py) |
| Periodic G0W0 / UGW | ◐ | ○ | Γ, multi-k, finite-q reachable; no external pin, self-pinned cases removed in earlier revisions. Restricted finite-q shifts and the indirect gap now match PySCF 2.15.1 with periodic exchange. Unrestricted validation remains open. [evidence](../../python/tests/test_gpw_g0w0.py) |
| Charged periodic GPW cells | ✓ | ○ | [evidence](../../python/tests/test_gpw.py) [evidence](../../tests/cpu/gpw/test_gpw.cpp) |
| Periodic GPW Python energy and forces | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family) Python energy and forces for H₂ and displaced Si₄, including full and folded ordinary and Γ-centered meshes against CP2K 2026.2. One Γ RKS solver also reproduces independently pinned translated and displaced PBEsol H₂ energies, forces and diagonal stresses before restoration. Shear is unsupported. |
| Isolated GPW XDM energy from restricted PBE H/O orbitals | ✓ | ○ | Neutral H/O at Γ with integer occupations and supplied references. Two-body BJ energy only. [evidence](../../tests/cpu/gpw/internal/test_xdm_moments.cpp) |
| GAPW / PAW / USPP | ◐ | ○ | NC-UPF or GTH only for derivatives. Restricted scalar PBE PAW energies accept resolved UPF v2 augmentation and fixed or Fermi–Dirac occupations. No PAW spin polarization, GAPW or generic USPP. [evidence](../../python/tests/test_pw_paw.py) This restriction concerns the plane-wave evaluator. For all-electron GAPW energies see the separate Γ RKS row. |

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
| DFPT phonons | ◐ | [response/dfpt][dfpt] compares restricted Γ Gaussian and MP orders 1–3 for Si₂ against QE 7.6. MP excludes spin, finite q and orders above 3. |

### Plane-wave depth (CUDA)

| Capability | Status | Notes |
| ---------- | :----: | ----- |
| LSDA + PBE energy | ✓ | Shared CPU/device padded XC quadrature; builtin GTH Si₂ PBE/Γ/FD-smearing Mermin energy pinned to actual QE 7.5. Broader LSDA/PBE evidence is the comparison with the CPU and the symmetry checks |
| Analytic forces + cell stress (closed-shell) | ◐ | Γ fixed/FD LSDA/PBE-family: device force/tensor assembly with matched QE full-force/six-stress pins, five of them for FD. Broader spin/smear/k settings have their own rows |
| Collinear spin forces / cell stress | ✓ | [pw/collinear-spin][pw-spin]; includes spin-PBE CPU twins; Γ H₃ FD with PBE and PW86PBE passes analytic stress against QE 7.6. Other spin domains retain their separate qualification limits |
| Closed-form analytic cell stress | ◐ | Γ RKS fixed/FD LSDA/PBE-family and fixed nonempty UKS pass their matched-QE/public/native scopes. The UKS owner shares independent spin band sums and one publication with the current joint mixer; finite unsupported XC fields retain numerical epilogues. Γ H₃ UKS FD passes PBE and PW86PBE with a shared chemical potential. Broader UKS FD, Gaussian/MP, multiple k points and empty endpoints remain open |
| Metallic smear energy + F/σ | ◐ | Current Γ RKS FD LSDA/PBE-family has matched actual-QE E/full-F/six-stress pins and closed-form tensors. Γ H₃ UKS FD passes PBE and PW86PBE. Gaussian and MP retain their separate qualification limits |
| Host Ritz + SCF control | — | Hot path (H·ψ, FFT, Poisson, V_eff) on device |

### GPW depth (CPU)

RKS/UKS, Γ/Monkhorst–Pack and DIIS/OT paths exist. The registered sections
validate specific combinations; they do not establish every Cartesian product
of minimizer, functional, spin, grid, dispersion and k-mesh.

| Area | Status | Notes |
| ---- | :----: | ----- |
| Functionals | ✓ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]: PADE/LSD, PBE; other reachable functionals lack GPW pins (§2) |
| DFT+U | ◐ | [gpw/dft-plus-u][gpw-u], [gpw/orbital-transformation][gpw-ot]: net Mulliken validated for Γ UKS H₃ SZV and DZV. OT uses gross Mulliken |
| Smearing / multigrid / OT | ✓ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks], [gpw/orbital-transformation][gpw-ot]; only the recorded combinations |
| Analytic forces + fixed-P strain-FD stress | ◐ | Public stress is an orthorhombic diagonal strain difference with zero shear; it is not a closed-form tensor. [gpw/rks][gpw-rks], [gpw/uks][gpw-uks] have their own pins; broader k/spin/metallic depth remains open |
| Dispersion / vdW | ◐ | §3: energy pins for several methods; XDM oracle and public force/stress coverage remain open |
| Bands / DOS / Berry / MLWF | ✓ | [gpw/bands-dos][gpw-bands], [gpw/berry-phase][gpw-berry], [gpw/wannier][gpw-wannier]; recorded spin/metallic sections |
| BOMD / CPMD / SGCP / XL-BOMD | ✓ | [dynamics/bomd][bomd], [dynamics/car-parrinello][cpmd], [dynamics/second-gen-cpmd][sgcp], [dynamics/xl-bomd][xlbomd]; see [MD § AIMD](molecular-dynamics.md#5-ab-initio-md) |
| Periodic correlated | ◐ | RI-MP2 and UMP2 are validated at Γ and on a full three-point mesh. SCS-MP2 and restricted dRPA are validated at Γ. External validation remains open for URPA, multi-k and finite-q RPA, and G₀W₀ / UGW (§4 table). |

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
analytic extrapolation coefficient ¼. On GH200, `70d568fd9`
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

`GpwDft` takes the kinds, cutoff and XC functional in its constructor and has
`calc_energy`, `calc_forces` and `calc_stress`. For Born–Oppenheimer work,
mount it directly; forces and stress follow the parent's requests and use the
converged state. `GPWEvaluator` wraps it for the electronic propagators.

### CUDA GPW

| Capability | Status | Notes |
| ---------- | :----: | ----- |
| Γ RKS energy, forces and diagonal stress | ◐ | Compared periodic H₂ PBEsol, revPBE and RPBE with CP2K. The PBEsol cases also covered automatic, explicit and commensurate grid levels. The [single-grid CPU and CUDA replay](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family/REFERENCE.md#single-grid-γ-rks-derivative-check) passed CP2K 2026.2. The three H₂ cases and the PBEsol water dimer passed 1e−9 relative for energy, each force component and all three diagonal stresses. CUDA contracts forces on device. Strain runs on the host after retrieval. Shear is unsupported. [GPW RKS](../tutorial/methods/gpw-rks.md) |
| Γ UKS energy, forces and diagonal stress | ◐ | Single-grid H₃ PBE, PBEsol, revPBE and RPBE passed against CP2K and the same-node CPU for these quantities. Both backends match CP2K 2026.2 for the signed α HOMO, β HOMO and β LUMO within 1e−5 Ha. All eight empty-β H₂ spin levels agree between backends within 1e−9 relative at default screening. CUDA controls both spins through one SCF gate. UKS force assembly uses the host after retrieval. [GPW UKS](../tutorial/methods/gpw-uks.md) |
| Two-k-point RKS energy, forces and diagonal stress | ◐ | Displaced periodic Si₄ PBE passed with one and three grid levels. [Three-grid Si₄ input](https://github.com/MolCrafts/Atomiverse/blob/63bd02471e72aca6a759e73520454c557889338b/benchmarks/periodic/fixtures/si4-rks-kpoints-multigrid-pbe.inp) |
| Two-k-point UKS energy, forces and diagonal stress | ◐ | Single-grid H₃ PBE passed against CP2K and the same-node CPU. Three-grid H₃ remains open on CUDA. [Single-grid H₃ input](https://github.com/MolCrafts/Atomiverse/blob/63bd02471e72aca6a759e73520454c557889338b/benchmarks/periodic/fixtures/h3-uks-kpoints-pbe.inp) |
| Full method parity with CPU | ○ | Table stays ◐ until production depth + external pins |

## 5. Periodic response and analysis

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Periodic analytic forces | ✓ | ◐ | [pw/rks][pw-rks], [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA PW frozen analytic forces at Γ (fixed/FD RKS, fixed-spin UKS) and on multi-k restricted Fermi–Dirac meshes ([pw/nc-upf-v1](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-upf-v1/REFERENCE.md) 2³); quantity limits in §4 Python GPW weighted Fermi–Dirac forces and free energies match CP2K 2026.2 on displaced Al4, Al8 and Al32. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/rks) |
| Harmonic crystal free energy and heat capacity | ✓ | ○ | [evidence](../../python/tests/test_phonon_thermodynamics.py) |
| Translational acoustic sum rule for supercell IFCs | ✓ | ○ | [evidence](../../python/tests/test_phonon_asr.py) |
| Directional Γ LO–TO splitting from supplied Born tensors | ✓ | ○ | [evidence](../../python/tests/test_phonon_polar.py) |
| Periodic cell stress | ◐ | ◐ | PW has scoped closed-form CPU semilocal fixed/FD/Gaussian and CUDA Γ fixed/FD LSDA/PBE-family tensors plus CUDA multi-k restricted Fermi–Dirac LSDA/PBE-family tensors (§4); other PW domains retain numerical paths. GPW public stress remains fixed-P orthorhombic diagonal strain FD; CUDA GPW uses host assembly |
| DFPT | ✓ | ○ | [response/dfpt][dfpt] [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/dfpt) Python fixed Si₂ at Γ, folded (½,0,0) and direct ±(0.13,0.21,0) against QE 7.6. Restricted Γ Gaussian and MP1 on Si₂ and Al₂, MP2 and MP3 on Si₂. Metallic finite q, MP spin and orders above 3 remain open. [evidence](../../python/tests/test_pw.py) The direct finite-q pins use LSDA. GGA requires primitive or supercell Γ. |
| FD phonons / ω(q) | ✓ | ○ | [response/phonons][phonons]: classical SW supercell/dispersion pins; isolated GPW Si₂ energy/full forces, stationary geometry and stretch pinned to actual CP2K 2026.2 outputs, with five unprojected near-zero modes [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/phonons) Python SW Si force constants and phonons at Γ and zone boundaries. [evidence](../../python/tests/test_phonon_sw.py) Supplied Cartesian force constants checked against signed chain and tied-image Bloch roots. [evidence](../../python/tests/test_phonon_supplied.py) Periodic PW forces and finite-displacement silicon phonons in Python. [evidence](../../python/tests/test_phonon_pw.py) |
| Berry polarization | ✓ | ○ | [pw/berry-phase][pw-berry], [gpw/berry-phase][gpw-berry]; spin PW Python restricted and collinear phases against QE 7.6 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/berry-phase) GPW spin phases and periodic moments against CP2K 2026.2 on frozen occupied orbitals [evidence](../../tests/cpu/gpw/test_berry_polarization.cpp) GPW Python interface and branch crossing [evidence](../../python/tests/test_gpw_berry.py) |
| Phonon dynamical matrices and complex polarizations | ✓ | ○ | [evidence](../../python/tests/test_phonon.py) |
| MLWF | ✓ | ○ | [pw/wannier][pw-wannier], [gpw/wannier][gpw-wannier]; spin Restricted Python replay against QE 7.6 and Wannier90 3.1.0 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/wannier) GPW centers and spreads for frozen RKS and singlet UKS orbitals on a full mesh from CP2K 2026.2 Hamiltonians, PySCF 2.15.1 Fourier overlaps and Wannier90 3.1.0. [evidence](../../tests/cpu/gpw/test_periodic_wannier.cpp) |

## 6. Periodic infrastructure

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Monkhorst–Pack k-mesh | ✓ | ✓ | [pw/rks][pw-rks], [gpw/rks][gpw-rks] |
| Block Davidson | ✓ | ✓ | [pw/rks][pw-rks]; exercised inside the method, no standalone product claim. CPU and CUDA certify the final band residual against `R = 0.1 × tol` Ha. Restricted fixed-occupation SCF uses up to three guard digits to limit orbital error in derivatives. Its working threshold is `G = min(R, max(1e-13 Ha, R/1000))`. Final post-SCF solves target `min(R/2, G)` for restricted fixed occupations and `R/2` otherwise. Restricted smeared SCF starts at 1e-3 Ha and tightens to 0.1× the best SCF residual, bounded below by `R` (QE `ethr` schedule). Restricted smeared CPU SCF also predicts non-accepting sweeps with PBE on the smaller LDA quadrature grid, applies V·ψ on a compact alias-free band grid, uses real BLAS at time-reversal-invariant k and reuses seeds/Ritz vectors; CUDA batches band FFTs and caches rotated KB columns (64 MiB) |
| NC-UPF (KB) | ✓ | ✓ | XML UPF (v2) and positional UPF v1 (QE 7.6 `read_upf_v1` record layout: sparse upper-triangle D, compact projector prefixes) read into one scalar NC operator, projectors through l = 3 ([f projectors][pw-nc-f]: displaced skew Si₂, Γ and 2³, f and f-free control vs QE 7.6 E/full F/six σ on CPU and A100); V_loc (over QE's 10 Bohr `msh` prefix), β, atomic-orbital and ρ_atom transforms (and the V_loc/β slopes for stress) are tabulated on QE's dq = 0.01 Bohr⁻¹ grid with its four-point Lagrange interpolation (CPU and the host setup of CUDA). [Displaced Si₂](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-upf-kb-force/REFERENCE.md): restricted Γ PBE/FD on CPU and A100 vs QE 7.6 on its explicit 60³ grid: free energy, all six total forces (KB components ≥0.0092 Ha/Bohr) and six stresses. [Skew Si₂, UPF v1](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nc-upf-v1/REFERENCE.md): off-diagonal same-l D (coupled and diagonal control), Γ and 2³ PBE/FD on CPU and A100 vs QE 7.6 E/full F/six σ. CPU contracts KB moments with one GEMM per projector panel; CUDA forms one weighted band adjoint per k and takes force and virial from it in one pass |
| NLCC (NC core correction) | ✓ | ◐ | XML UPF `PP_NLCC` on CPU; CUDA forces in the closed-form frozen-functional slice only (stress elsewhere by strain FD). [Displaced Si₂][pw-nlcc]: Γ PBE, RKS FD and fixed UKS, core on/off vs QE 7.6 E/−TS/full F/six σ. No positional UPF v1 core, no DFPT support. Public Python PW verifies both spin pairs. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/nlcc/replay.py) |
| PW charge density cutoff (ecutrho) | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/density-cutoff) |
| GTH PP | ✓ | ◐ | CPU PW uses the public NC protocol and canonical radial operators; [external Si₂ project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/nc/README.md) pins E/full F and stress. CUDA builtin Si₂ has a matched QE PBE/Γ/smearing E/full-F pin. CPU GPW uses Gaussian projectors; CUDA GPW is partial |
| Explicit PW FFT grid | ✓ | ✓ | `PW::set_grid` (C++ CPU/CUDA and Python) fixes the dense grid like QE `nr1/nr2/nr3`; XC is then evaluated on that grid instead of the padded 3/2 (LDA) / 3× (GGA) quadrature. Without the call the grid is automatic [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/fft-grid) |
| FFT Poisson | ✓ | ✓ | [pw/rks][pw-rks], [gpw/rks][gpw-rks] |
| Martyna–Tuckerman Poisson | ✓ | ○ | [gpw/rks][gpw-rks], `gpw-water-pbe-mt` and [isolated product clipping with optional CP2K tail wrapping][gpw-rks] |
| OT minimizer | ✓ | ○ | [gpw/orbital-transformation][gpw-ot]; CPU DIIS and OT share the typed Driver, with the lifecycle/MPI checks above. No CUDA OT |
| Multigrid collocation | ✓ | ◐ | [gpw/rks][gpw-rks], [gpw/uks][gpw-uks]; CUDA MG energy CPU-twin slice exists |
| Metallic smearing | ✓ | ◐ | [pw/smearing][pw-smear], [gpw/rks][gpw-rks]; CUDA PW Γ fixed/FD restricted/collinear E/F/strain-FD stress passes; broader CUDA settings and CUDA GPW smearing are open. CPU PW LSDA MP1 with an empty minority seed passes QE 7.6 energy, forces, stress and both strain checks at .025 and .04 Ry on Γ and 2×2×2. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin) CPU collinear PW MP1 with an empty spin seed matches QE 7.6 for PBE, PBEsol, RevPBE and RPBE on H at Γ (.04 Ry) and 2×2×2 (.025 and .04 Ry), plus PBE H₂ on 2×2×2 (.04 Ry). Stress remains numerical. At .002 Ry on 2×2×2 meshes, both direct SCF and final-band calculations reproduce the negative MP1 minority populations reported by QE 7.6 for PBE H, PBEsol H and PBE H₂. The signed MP1 force checks also pass on those three meshes. |
| Bands / DOS post-process | ✓ | ○ | [PW Si₂ paths and meshes][pw-bands] (QE 7.6, fixed and FD, restricted and collinear), [gpw/bands-dos][gpw-bands] |
| GPW bands / DOS | ✓ | ○ | Si and smeared Na₂ spectra match CP2K 2026.2. Na₂ paths and meshes use analytic local GTH at 150 and 600 Ry with EPS_DEFAULT 1e-7. Grid sampling misses the Na₂ spectral gates and is checked separately for 150 Ry energy stability. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/bands-dos) Frozen DFT+U paths match CP2K 2026.2 for Γ UKS H₃, net and single-s gross Mulliken. [evidence](../../python/tests/test_gpw.py) SiO₂ shell projections match CP2K 2026.2 within 1e-5 per element and angular momentum over each degenerate block. [evidence](../../tests/cpu/gpw/internal/test_shell_projection.cpp) |
| PW projected bands and Löwdin populations | ✓ | ○ | [evidence](../../python/tests/test_pw_projected_bands.py) [evidence](../../tests/cpu/planewave/test_projected_bands.cpp) |
| PW bare Coulomb ions | ✓ | ○ | [evidence](../../tests/cpu/planewave/internal/test_pw_radial_derivatives.cpp) |

## 7. Validation gaps

The entries distinguish observed numerical failures from qualification and
coverage gaps.

| State | Scope | Evidence / remaining check |
| ----- | ----- | -------------------------- |
| Pending broader qualification | Molecular functional/basis/system range; GPW functional variants | The molecular campaign covers specific RKS/UKS energy/full-force combinations, including PBE0 and spherical def2-SVP. Other systems, functionals, providers and GPW variants do not inherit those passes. |
| Partial matched-model qualification | DFT+U | [H₃ Γ UKS][gpw-u] covers printed s diagonals and traces. CP2K omits DZV off-diagonals. Net stress, multi-k and CUDA remain open. |
| Pending oracle replacement | XDM | Literature supplies formulas; the numerical pins are Python reimplementations. Obtain numbers printed by an independent established engine for the same free-atom model. |
| Partial algorithm coverage | Closed-form PW cell stress, CPU and CUDA | Scoped waves qualify CPU Γ/supported general-k semilocal fixed/FD/Gaussian RKS/populated UKS, Γ/full 2×2×2 LSDA empty-seed fixed/FD/Gaussian/MP1 and LSDA/PBE-family MP1 RKS/populated UKS with signed occupations and spin densities; CUDA Γ RKS fixed/FD and fixed nonempty UKS LSDA/PBE-family have their own native evidence. CUDA Γ H₃ UKS FD additionally passes PBE and PW86PBE. Higher MP orders, PW86PBE MP1, CPU empty-seed PBE-family MP1 and wider LSDA tails and broader CUDA UKS FD/Gaussian/MP/k remain open; numerical NSCF strain gates do not qualify closed-form implementations. |
| Partial response coverage | Methfessel–Paxton DFPT | QE 7.6 provides independent Si₂ phonon references for restricted Γ MP orders 1–3. Spin, finite q and orders above 3 still need independent references. |
| Backend-specific treatment | LSDA × MP signed density near zero | CPU collinear PW LSDA MP1 uses QE's clipped polarization for empty and populated spin channels. CUDA retains the linear continuation with exact partials. CUDA MP stress uses strain-FD. |
| Pending public-consumer coverage | GPW dispersion forces/stress | The energy pins of D3, TS, MBD, Hirshfeld and XDM do not certify their forces and stress. |
| Partial device product | CUDA GPW; broader CUDA PW metallic/spin settings | Some state transfers and the force and stress assembly still run on the host. CPU-twin sections do not qualify every physical combination. |
| Blocked by missing engine work | Periodic hybrids, meta-GGA, spin-polarized GAPW/PAW and GAPW derivatives | For periodic all-electron energies see [Self-consistent GAPW Γ RKS PBE energy](../tutorial/ch09-gpw.md#self-consistent-all-electron-gapw). Meta-GGA still lacks a τ channel. Stock VV10 has no CP2K `TYPE VV10` twin. |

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
