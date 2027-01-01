# Examples

Each example shows one concept of the public API and runs as a normal user
program. Examples demonstrate usage only, with the one exception below. Timing lives in
[`benchmarks/`](../benchmarks/README.md), and checks against physical principles live in [`regressions/`](../regressions/README.md).

| Directory | Audience | How it runs |
|-----------|----------|-------------|
| [`cpp/`](cpp/) | C++ API, numbered in reading order | `-DATV_BUILD_EXAMPLES=ON`, binaries in `<build>/examples/` |
| [`python/`](python/) | Python API (`import atomiverse`) | `python examples/python/<script>.py` |
| [`cli/`](cli/) | `atomiverse -in` input decks | `atomiverse -in examples/cli/in.lj` |
| [`extensions/`](extensions/) | Out-of-tree projects against an installed Atomiverse | their own CMake project (`find_package(Atomiverse)`) |
| [Hydrogen and diazene](literature/hf-hydrogen-diazene/README.md) | Reconstruct published RHF scans with the public C++ API | HF and examples enabled, target `hf_hydrogen_diazene` |

## C++ (`cpp/`)

| # | Example | Concept | Needs (`ATV_BUILD_*`) |
|---|---------|---------|------------------------|
| 01 | [`01_rhf.cpp`](cpp/01_rhf.cpp) | A method object and the Frame: RHF single point on H₂ | HF |
| 02 | [`02_open_shell.cpp`](cpp/02_open_shell.cpp) | α/β electron counts: UHF and UKS-LSDA on the H atom | HF |
| 03 | [`03_ionization.cpp`](cpp/03_ionization.cpp) | Koopmans vs ΔSCF ionization energy of water | HF |
| 04 | [`04_correlation.cpp`](cpp/04_correlation.cpp) | Post-HF wrappers: `MP2<RHF>` and `FCI<RHF>` on H₂ | HF |
| 05 | [`05_density_cube.cpp`](cpp/05_density_cube.cpp) | Result handles and recorders: density/orbital cube files | HF, EVALUATE |
| 06 | [`06_geometry_optimization.cpp`](cpp/06_geometry_optimization.cpp) | `Minimize` + L-BFGS + a convergence criterion (aspirin, RHF) | HF, MINIMIZER |
| 07 | [`07_aimd.cpp`](cpp/07_aimd.cpp) | Born–Oppenheimer MD: `MD` with an SCF force provider | HF, MD |
| 08 | [`08_md_lj.cpp`](cpp/08_md_lj.cpp) | Classical MD: neighbor list + pair potential, NVE argon | MD, POTENTIALS, NEIGHBOR |
| 09 | [`09_pw.cpp`](cpp/09_pw.cpp) | Plane-wave DFT for a periodic crystal (silicon) | PW, EVALUATE |
| 10 | [`10_gpw.cpp`](cpp/10_gpw.cpp) | Gaussian-and-plane-waves DFT (water) | GPW, EVALUATE |
| 11 | [`11_am1.cpp`](cpp/11_am1.cpp) | Semiempirical AM1: energy, ΔHf, forces, minimization | SEMIEMPIRICAL, MINIMIZER, EVALUATE |
| 12 | [`12_continuum_1d.cpp`](cpp/12_continuum_1d.cpp) | `ContinuumTie` and `ElasticSolid`: a chain of atoms tied to an elastic bar, against the exact motion | MD, POTENTIALS, FEM |
| 13 | [`13_continuum_3d.cpp`](cpp/13_continuum_3d.cpp) | The same in 3D: a crystal on a block whose mesh does not match its atoms | MD, POTENTIALS, FEM |

`cpp/molecules.h` builds the small molecules the examples share. Build one
example with `cmake --build build --target 01_rhf` and run
`./build/examples/01_rhf`.

## Python (`python/`)

| Script | Concept |
|--------|---------|
| [`md_lj_argon.py`](python/md_lj_argon.py) | Classical MD from Python (same system as `cli/in.lj`) |
| [`minimize_lj_dimer.py`](python/minimize_lj_dimer.py) | Geometry minimization from Python |
| [`cantilever.py`](python/cantilever.py) | Static finite elements: a cantilever against beam theory |
| [`am1_ch4.py`](python/am1_ch4.py) | AM1 single point and Mulliken charges |
| [`gaff_parameterize.py`](python/gaff_parameterize.py) | GAFF2 typing with molpy + AM1-BCC charges from Atomiverse |

## Extensions (`extensions/`)

- [`xc/`](extensions/xc/README.md): a user-defined exchange-correlation
  functional plugged into RKS/UKS.
- [`nc/`](extensions/nc/README.md): a user-defined norm-conserving
  pseudopotential plugged into plane-wave DFT.
- [`continuum_coupling/`](extensions/continuum_coupling/README.md): atoms tied
  to a solid that another program solves.
- [`embedded_copper/`](extensions/embedded_copper/README.md): advance a copper
  cluster on a thermoplastic solid and resume from a joint checkpoint.
- [`projected_slab/`](extensions/projected_slab/README.md) compares wave
  propagation through a periodic overlap with full molecular dynamics.

Copy one outside the checkout and build it against an installed Atomiverse.
`.github/check.py cpp` builds all of them against an installation of the checked
tree, so a new directory here needs no other registration.

## Adding an example

1. One concept per file; take the next number in reading order.
2. Gate the target in `cpp/CMakeLists.txt` on every module the source uses.
3. No comparisons against other engines and no recorded results here.
4. Add a row to the table above and link it from the tutorial chapter that
   explains the concept.

The reviewed hydrogen and diazene literature example is the sole exception.
It has its own HF-gated directory and may include the cited inputs, a compact
independent reference table, checks, a plot recipe and a reviewed comparison.
Keep raw runs, reference drivers and timing logs outside the repository.
