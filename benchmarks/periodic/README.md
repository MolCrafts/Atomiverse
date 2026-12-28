# Periodic DFT acceptance

`pw` and `gpw` are methods in the scientific benchmark framework. Their
required participants are Atomiverse CPU and a live independent executable.
Both methods define a CUDA participant, required with `--require-cuda`.
The smoke tier runs the two restricted PBEsol cases. Acceptance adds the
remaining PBE-family cases, mixed PW H₂O, two GPW H₂ geometry cases, GPW H₂
multigrid, GPW Si₄ and H₃ k-point cases, and [isolated MT water](#isolated-gpw-water). Each
participant runs one fresh cold calculation and at least one fresh warm
calculation per case.

The H₃ systems `h3-uks-full-four-kpoints` and `h3-uks-inversion-kpoints`
use the same Γ-centered 1 × 1 × 4 mesh. The native participant generates the
mesh with `k_time_reversal` disabled or enabled. Both its forces and stress
calls must report the fractional coordinates and weights printed by CP2K
for that setting.

| Method | Scope | Energy | Every force component | Stress |
| --- | --- | ---: | ---: | ---: |
| PW / QE 7.6 | Ten Γ Si₂ RKS and skew H₃ UKS cases (including PW86PBE and PBE controls) plus [displaced NC-UPF Si₂](../../regressions/pw/nc-upf-kb-force/REFERENCE.md), 0.02 Ry Fermi–Dirac, plus skew Γ H₂O at fixed PBE occupations | 1e-5 Ha, including −TS for smeared cases | 1e-4 Ha/Bohr | 2e-3 eV/Å³, six Voigt components |
| GPW / CP2K 2026.2 | Nine Γ single-grid cases, Γ multigrid H₂ with explicit and default progression, two-k-point Si₄ RKS single-grid and multigrid, and single-grid H₃ UKS with two k points or with the full and inversion-reduced four-point meshes. Two-k-point H₃ UKS multigrid runs on CPU. All use integer occupations. | 5e-6 Ha | 5e-5 Ha/Bohr | 5e-5 Ha/Bohr³, xx/yy/zz |

The standalone [MP1 matrix](../../regressions/pw/mp1-stress/REFERENCE.md)
uses the same PW limits. Run `python3 benchmarks/periodic/mp1_stress.py CPU_DIR
--pins PINS.jsonl` for the CPU gate. With `--cuda-logs CUDA_DIR`, each CUDA
measurement is checked against both QE and the CPU combined result, using
the signed components before taking absolute differences. The two directories
must be distinct. This option does not run either solver.

For each implemented PW or GPW CUDA case, every cold and warm sample is compared
with the CPU result for the same geometry, controls, phase and repeat, as well
as with QE or CP2K, respectively. Both comparisons use the tolerances above. The matrix labels
each error with its reference.

The original QE decks, GTH files and CP2K decks are under the
[PW reference](../../regressions/pw/pbe-family/REFERENCE.md) and
[GPW reference](../../regressions/gpw/pbe-family/REFERENCE.md). Both
participants use the geometry in those decks. CP2K reads the release's
basis data (`BASIS_SET` or `BASIS_MOLOPT`) and `GTH_POTENTIALS`. The adapter rewrites only their paths
for an isolated scratch directory. CP2K independently converges its numerical
strain calculations. The public GPW method supplies three diagonal stresses.
PW supplies xx, yy, zz, xy, xz and yz, with compression positive on both sides.
The [H₂O QE deck](fixtures/h2o-rks-pbe.in) lists O before H while the
coordinates are ordered H–O–H. QE reads the original O ONCV-PBE NC-UPF
and the archived H GTH-PBE-q1 file. Atomiverse uses the same UPF and
its published H GTH-PBE-q1 parameters. The row checks all nine force
components and all six stresses with the original PW tolerances.

The GPW periodic-image H₂ case reuses the archived 12 × 11 × 10 Bohr H₂
PBEsol deck. The native participant also evaluates the same system after
moving the first H by the lattice vector −a−b−c into a neighboring image.
The adapter compares the two native observations directly, then checks
both against the live CP2K reference at the standard GPW tolerances.
The geometry-reuse case starts with the first H displaced by −0.4 Bohr in
x. It then restores the reference coordinates on the same method and cell,
requires a change in each observable, and compares the restored geometry
with the live CP2K reference.
The [H₂ input with an empty MGRID section](fixtures/h2-rks-implicit-multigrid-pbesol.inp)
uses the CP2K 2026.2 defaults of 280 Ry, four levels, a progression factor of
three and a relative cutoff of 40 Ry. This row constructs the Atomiverse
method as `GpwDft{kinds, xc}` and leaves all four grid controls at their defaults.

The two automatic multigrid H₂ inputs share the PBEsol geometry, 384 Ry cutoff, three
levels and 96 Ry relative cutoff. One specifies a progression factor of 2,
giving 384, 192 and 96 Ry. The other uses the CP2K default of 3, giving
384, 128 and 42⅔ Ry. The manual H₂ input specifies 384, 144 and 72 Ry
with `MULTIGRID_SET`. Its `CUTOFF 500` selects the highest available level,
384 Ry. The adapter checks the cutoff printed by CP2K for each explicit level.
The native participant reads the cutoff and level controls from the same
deck. The CP2K adapter checks the printed relative cutoff, every reported
level cutoff and occupancy of multiple levels before comparing total energy,
every force component and the three diagonal stresses.
The [commensurate H₂ input](fixtures/h2-rks-commensurate-multigrid-pbesol.inp)
uses a 9.4 Bohr third cell edge. CP2K reports 60, 30 and 15 points on that
axis. The adapter also checks that each dimension halves from one level to
the next before applying the GPW energy, force and stress tolerances.

The Si₄ cases displace one atom of the diamond BCT cell and use PBE with
DZVP-MOLOPT-GTH and GTH-PBE-q4. Atomiverse and CP2K use the full
Monkhorst–Pack 1 × 1 × 2 mesh. CP2K reports analytical stress for both cases.
The Si₄ multigrid case requires multiple populated CP2K grid levels.
The ordinary two-point H₃ UKS inputs use the same full mesh. All H₃ UKS
inputs have two α and one β occupied orbital at each k point. The
single-grid two-point input sets `PROGRESSION_FACTOR 1`. Its sole cutoff stays
at 384 Ry. This row compares CPU and CUDA against
the same live CP2K reference for energy, every force component and xx/yy/zz
stress.

## Run locally

Configure a CPU Release build with HF, PW, GPW and benchmarks enabled, using
the project's usual molpy source and FFTW dependencies. Build the public C++
participant:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_CUDA=OFF \
  -DATV_BUILD_HF=ON -DATV_BUILD_PW=ON -DATV_BUILD_GPW=ON \
  -DATV_BUILD_BENCHMARKS=ON
cmake --build build --target atv_periodic_dft --parallel 4
```

Use Python 3.12+ with NumPy and Pydantic, QE 7.6, and CP2K 2026.2 built with
LibXC. GPW acceptance also requires molpy and the Atomiverse Python extension
built with GPW enabled for the isolated water cases. Set the executable locations if the programs are outside `PATH`.
The default native participant is `build/bin/atv_periodic_dft`. Override it
for another build directory.
`CP2K_DATA_DIR` defaults to `share/cp2k/data` in the executable's prefix.

```sh
export ATV_BENCH_PERIODIC="$PWD/build/bin/atv_periodic_dft"
export ATV_BENCH_PW_X=/path/to/qe-7.6/bin/pw.x
export ATV_BENCH_CP2K=/path/to/cp2k-2026.2/bin/cp2k.psmp
export CP2K_DATA_DIR=/path/to/cp2k-2026.2/share/cp2k/data

python -m benchmarks run --method pw --method gpw --tier acceptance \
  --threads 1 --warmup 0 --repeats 1 --timeout 600 --no-snapshot \
  --out build/periodic-acceptance
python -m benchmarks validate --input build/periodic-acceptance/results.json
```

To qualify GPW on a CUDA host, build the same target with
`ATV_BUILD_CUDA=ON` and `ATV_BUILD_GPW=ON`. Point both native participants
to the CUDA-enabled executable and require CUDA in the campaign:

```sh
export ATV_BENCH_PERIODIC="$PWD/build/bin/atv_periodic_dft"
export ATV_BENCH_PERIODIC_CUDA="$ATV_BENCH_PERIODIC"
python -m benchmarks run --method gpw --tier acceptance --require-cuda \
  --threads 4 --warmup 0 --repeats 1 --timeout 600 --no-snapshot \
  --out build/periodic-gpw-cuda
```

Use a fresh output directory for another run. Each worker writes complete engine
output lines to its log under `artifacts/` as they arrive. If a sample times out,
the log retains the lines already received. The campaign directory also holds
observations, component comparisons and the report.
The observations record executable and input hashes, and hashes for the
pseudopotential and basis data. Missing executables, failed SCFs and incomplete
outputs fail required cells. Raw timing is reported without speedup ratios
because the engines perform different derivative work.

## Public Python PW against QE

From the repository root, use an environment containing the PW extension,
molpy and the benchmark dependencies, with QE 7.6 `pw.x` on PATH.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m benchmarks.periodic.pw_python
python -m benchmarks.periodic.pw_python --bulk
python -m benchmarks.periodic.pw_python --bulk 32
```

The first command runs every row in the
[`dft.pw.periodic` manifest](../roadmap/dft.pw.periodic.toml) in order,
including the PBE and PW86PBE controls for Si₂ and H₃ and the displaced
NC-UPF Si₂ case. The second measures a separate 16-atom displaced diamond cell with 40 bands.
The third repeats that cell along y with 80 bands. The client passes
`rounded_pw92=True` to `PW` to match QE 7.6's rounding of the PW92 correlation
coefficients. The default uses native LibXC-compatible values except for
spin-polarized first-order Methfessel–Paxton (MP1) with PBE, PBEsol,
RevPBE or RPBE, which uses QE rounding regardless of `rounded_pw92`.
The client stops before timing if the independent energy check fails.
All three commands use the explicit QE grids. For collinear spin calculations, QE uses
two channels (`nspin=2`). The initial electron imbalance sets the PW
multiplicity (imbalance plus one) and QE starting magnetization (imbalance
divided by the electron count). The native campaign retains its own grid
policy. An independent `PW.run` checks energy before five alternating pairs
of fresh Python and QE processes. Each Python process for derivatives calls
`forces` then `stress` on the same object. JSON Lines on stdout report
seconds including startup, iterations, load and maximum component errors.
Compare the minimum of each time column within a case. The thresholds
measure different residuals, so these are timings at matched observable
accuracy, not identical stopping tests. See the
[deck settings and convergence protocol](../../regressions/pw/pbe-family/REFERENCE.md#public-python-pw).

For the separate [BLYP comparison](../../regressions/pw/blyp/REFERENCE.md)
use the same environment and run

```bash
python -m benchmarks.periodic.pw_python --blyp
python -m benchmarks.periodic.pw_python --blyp --bulk 32
```

The first command alternates Si₂ and magnetic H₃ BLYP cases with their
PBE controls. Only the controls use `rounded_pw92=True`. The second command
uses displaced Si₃₂ with 80 bands. Both compare every component with the
archived and live QE results.

## Isolated GPW water

With the GPW Python extension and molpy installed, set `ATV_BENCH_CP2K` to
CP2K 2026.2 and `CP2K_DATA_DIR` to its data directory. From the repository root run

```sh
python -m benchmarks run --method gpw --tier acceptance --system gpw-mt-product-boundary --out mt-water --no-snapshot --threads 8
```

This selection compares public CPU `GpwDft.forces` and its converged energy
with live CP2K for centered, lower-face, upper-face, corner and padded water
and a 12-atom tetramer. The isolated Martyna–Tuckerman decks request energy
and forces only. The [water gates](../../regressions/gpw/rks/REFERENCE.md#isolated-gaussian-product-boundaries)
allow 1e-3 Ha in energy and 1e-3 Ha/Bohr per force component. The net force
must lie within 5e-4 Ha/Bohr of the archived CP2K vector. Its norm must also
stay below that limit for centered water, padded water and the tetramer.
Centered water retains the original −17.21233714458516 Ha pin within 1e-3 Ha.

## Periodic GPW water after a geometry change

Install the GPW Python extension and molpy, set `ATV_BENCH_CP2K` to the
CP2K 2026.2 executable and `CP2K_DATA_DIR` to its data directory, then run

```sh
python -m benchmarks.periodic.bench_gpw --system water --tier performance --threads 8 --out periodic-water --no-snapshot
```

Each sample builds one Γ RKS method for eight waters in a 24 × 22 × 10 Bohr
cell with the first oxygen at x = 2 Bohr. It moves that oxygen by −0.05 Bohr
and one negative lattice vector to x = −22.05 Bohr before calling
`run`, `forces` and `stress` on the same Frame. CP2K reads the final geometry
directly from [the input deck](fixtures/water-pbesol.inp). Both calculations
use PBEsol, DZVP-MOLOPT-SR-GTH, GTH-PBE, one 80 Ry grid and an SCF threshold
of 1e−10. The absolute limits are 5e−6 Ha for energy, 5e−5 Ha/Bohr for each
force component and 5e−5 Ha/Bohr³ for each diagonal stress. The independent
[H₂ replay](../../regressions/gpw/pbe-family/REFERENCE.md) checks translation
and displacement separately and verifies restoration.
