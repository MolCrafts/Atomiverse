# Molecular electronic-structure benchmarks

These declarations compare public Atomiverse SCF methods with a live independent
PySCF calculation using the same molecular input and Hamiltonian. They are manual
scientific benchmarks, not CTest regressions. Each method exports `SPEC`; the
shared framework owns processes, timing, numerical comparisons and reports.
Campaign output goes under `build/` or outside the source tree, never into git.
The native C++ HF diagnostic (the `atv_perf` case `scf.hf-cpu` and
`profile_hf_cpu.py`) lives in
[`../perf/scf/`](../perf/README.md#scf).

## Environment and native backends

Run from the repository root with Python 3.12 or later, NumPy, SciPy, PySCF,
threadpoolctl, Pydantic and the Atomiverse native extension. Frame exchange needs
the **published `molcrafts-molpy` 0.20.0 wheel** (`import molpy`) to reproduce
the benchmark snapshot. Build the extension with `ATV_MOLPY_PATH` pointing to
the same molpy checkout that produced the wheel.
An older extension missing the public controls is reported as a binding gap.

CPU participants use `atomiverse.scf.RHF`, `UHF`, `ROHF` and `GHF` with the public
`max_memory_mb`, `init_guess`, damping, gradient convergence and DIIS controls.
CPU exact HF has one automatic J/K engine: it caches eightfold-symmetric
integrals within the memory budget and streams screened shell quartets otherwise.
The former public `integral_mode` switch and separate direct/stored participants
have been removed.
OpenMP uses the runtime default unless `OMP_NUM_THREADS` or `set_threads(n)`
sets a count. MPI is off by default; build with `-DATV_USE_MPI=ON` to enable
MPI functionality. `method.mpi = true` enables collective CPU HF J/K on an
initialized `MPI_COMM_WORLD`; every rank supplies the same full Frame. The
cache is replicated and J/K contraction is distributed. CUDA HF remains local
to its device.
The binding also exposes actual `backend_info()` and GHF
`spin_density_block("alpha", "beta")`. CUDA builds additionally expose
`CudaRHF`, `CudaUHF`, `cuda_backend_info()` and `cuda_synchronize()`.
`run(frame)` is energy-only; `forces(frame)` is a separate complete solve with
analytic forces. CUDA participants reject reported CPU SCF/force fallback.

Snapshot output requires the updated **molcrafts-ci / `molci` observation API**:
`Manifest(record="benchmark", observation_id=...)`, plus `Snapshot`, `Source`
and `Tracking`. An older installation without `observation_id` is incompatible;
a package version string alone does not certify that API. Check the installed
interfaces before starting a long campaign:

```python
import importlib.metadata as metadata
import molci
from atomiverse import scf

assert metadata.version("molcrafts-molpy") == "0.20.0"
assert "observation_id" in molci.Manifest.model_fields
print(scf.backend_info())
```

`gpu4pyscf` and a compatible CuPy/CUDA installation are optional. Missing optional
engines remain visible in the matrix. They do not become zero-error results or
CPU fallbacks. CUDA compilation and execution follow the repository's approved
GH200 workflow; a CPU preflight does not validate those binaries.

## Coverage and explicit gaps

HF has four method declarations (`bench_rhf`, `bench_uhf`, `bench_rohf`,
`bench_ghf`); `python -m benchmarks list` prints their row IDs. Energy and
nonzero analytic-force tasks have separate rows. Inputs live in
[`../systems/hf.json`](../systems/hf.json).

| Method | Current scientific scope | Native ERI strategies |
| --- | --- | --- |
| RHF | H2/water; STO-3G, Cartesian 6-31G*, spherical def2-SVP; 16-water STO-3G chain | CPU automatic exact J/K; optional CUDA energy, STO-3G forces |
| UHF | H2+ doublet and O2 triplet; distinct Hcore/MINAO starts; STO-3G and def2-SVP | CPU automatic exact J/K; optional CUDA STO-3G MINAO energy/forces |
| ROHF | H2+ and O2 triplet, STO-3G and def2-SVP energy/forces | CPU automatic exact J/K; CUDA not implemented |
| GHF | H2 collapse in STO-3G/def2-SVP; STO-3G forces on stretched H2 and noncollinear H3, with H3 energy and spin-mixing checks | Required native CPU automatic exact J/K; CUDA is an explicit gap |

GHF uses the same J/K engine for nonsymmetric spin-off-diagonal exchange.
H3 uses the declared localized 120-degree Neel seed, constructed during each
solve, and requires a noncollinear converged density as well as agreement with
live PySCF.

PySCF 2.15.1 supplies the native analytic gradient through
`GHF.nuc_grad_method().kernel()`. The force rows compare its negative with
`GHF.forces(frame)` in Ha/Bohr and check the energy from the same solve.
Run `python -m tools.pyscf_oracle.pin_ghf` to print the independent values.
Other HF capabilities, including periodic/spinor methods, response and integral/solver
infrastructure, also remain explicit gaps in [`../roadmap/`](../roadmap/).
Ordinary molecular rows do not silently certify those broader capabilities.

The O2/def2-SVP CPU rows are deliberately retained. Their open-shell
higher-angular-momentum coverage can be expensive, particularly at one thread;
a time budget should accommodate that cost rather than drop a slow case after
seeing its result.

## Commands and tiers

Use a fresh output directory for each campaign. Examples below do not submit
jobs or provision hardware.

`--method rmp2` compares complete RHF-to-canonical-MP2 calls on Cartesian
STO-3G water and an eight-water chain. The performance tier also runs
eleven waters in Cartesian 6-31G* with one frozen occupied orbital per water
(`rmp2.631gs.frozen.energy`). The smoke tier covers one water. Each
engine computes its own RHF reference and MP2 correlation, and the benchmark
compares the reference, total, correlation and two spin-channel energies.

For large CPU RMP2 runs on Linux with glibc 2.35 or newer and transparent
huge pages enabled in `madvise` mode, request huge pages for large allocations.
This can reduce page faults when the cached integral transform first writes
its temporary arrays. Set the tunable before starting Python so both
Atomiverse and PySCF workers inherit it. The kernel decides whether to grant
the request. Repeat without the setting to check the effect on your host.

```bash
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 python -m benchmarks run \
  --method rmp2 --tier performance --system water_chain11 \
  --threads 8 --repeats 5 --warmup 1 --out build/rmp2-huge-pages
```

`--method rccsd` compares fresh RHF plus all-electron CCSD in Cartesian
STO-3G with PySCF for He, H₂, water and the 16-water chain. Jacobi and
DIIS each check reference, correlation and total energies to 1e-6 Ha.
The empty virtual space gives zero correlation analytically. Both solvers
use an amplitude tolerance of 1e-10. Atomiverse checks the largest unmixed
change, while PySCF checks the packed norm and a 1e-10 Ha energy change.

`--method ri_mp2` compares fresh RI-JK RHF and RI-MP2 calls for water and
eight waters in spherical def2-SVP. Both programs use def2-universal-jkfit
throughout. Each of the five energies above must agree with PySCF DFRMP2
within 1e-8 Ha. The [water pins](../../regressions/scf/ri-mp2/REFERENCE.md)
also cover frozen core, exact exchange and def2-TZVP.

`--method fci` compares fresh closed-shell RHF and full CI for He, H₂,
water and the water dication in Cartesian STO-3G. Each RHF, total and
correlation energy must agree with PySCF within 1e-8 Ha. The largest
case has seven spatial orbitals and 1,225 determinants.

`--method rmp3` uses the same Cartesian STO-3G systems and times fresh RHF and
all-electron canonical MP3. It compares the RHF, total, correlation, second-order
and third-order energies against PySCF RHF and MO integrals with the NumPy
[spatial MP3 diagram sum](../../tools/pyscf_oracle/mp3.py).

`--method cc2` runs fresh RHF and restricted CC2 with DIIS and Jacobi
updates on H₂, water and chains of eight and sixteen waters. It checks the
RHF, correlation and total energies against PySCF `rccsd.RCCSD` with
`cc2=True` to 1e-6 Ha. Both methods use Cartesian STO-3G and a 100-cycle
amplitude cap. Atomiverse tests the maximum amplitude change at 1e-12.
PySCF tests the packed increment norm and energy change at 1e-12.

`--method selected-ci` compares fresh RHF and one adaptive CI root with
PySCF. Acceptance covers the six [selection and pruning pairs](../../tools/pyscf_oracle/inputs/selected_ci.json)
on H₂, H₆ and H₈. The energy tolerance is 1e-8 Ha and both ordered mask
lists must match exactly. Smoke uses H₂. Performance uses H₈ and an
extended asymmetric H₁₄ chain with the default cutoffs. The
[replay](../../regressions/scf/selected-ci/REFERENCE.md) checks orbital
phases and signed amplitudes outside the timed calculation.

To run only this specification from the repository root, use the campaign API.

```python
from pathlib import Path
from benchmarks.framework.execution import run_campaign
from benchmarks.scf.bench_selected_ci import SPEC

bundle = run_campaign([SPEC], tier="acceptance", threads=1, repeats=1,
                      warmup=0, timeout=300, root=Path.cwd(),
                      out=Path("build/selected-ci"))
print(bundle.summary)
```

```bash
python -m benchmarks list
python -m benchmarks catalog

# All small STO-3G smoke workloads; one cold and one warm call, no warmup.
python -m benchmarks run --tier smoke --threads 1 --repeats 1 --warmup 0 \
  --out build/hf-smoke

# Full declared acceptance inputs, including O2/def2-SVP.
python -m benchmarks run --tier acceptance --threads 1 --repeats 1 --warmup 0 \
  --timeout 300 --out build/hf-acceptance

# On an approved GPU allocation: a targeted, explicitly partial performance run.
python -m benchmarks run --method rhf --tier performance --system water_chain16 \
  --threads 1 --repeats 5 --warmup 1 --require-cuda --timeout 300 \
  --out build/hf-water16-performance

# Standalone method entry point uses the same framework and exit status.
python -m benchmarks.scf.bench_rhf --tier smoke --threads 1 --repeats 1 --warmup 0 \
  --out build/rhf-smoke
```

`smoke` contains seven small STO-3G method/task workloads. `acceptance` contains
25 workloads and excludes the large chain. `performance` includes all acceptance
systems plus the 16-water chain, so an unrestricted performance campaign is not
a small workload. `--system` makes selection explicit and marks coverage partial;
it cannot promote the entire HF roadmap to complete coverage.

The chain contains exactly 48 atoms and 112 STO-3G AOs. Water coordinates are
O `(4w, 0, 0.1173)`, H `(4w, 0.7572, -0.4692)`, H
`(4w, -0.7572, -0.4692)` Angstrom for `w=0..15`, matching the native
`perf/scf/hf_cpu.cpp` (`scf.hf-cpu`) water geometry. Ordinary small/high-basis energy tolerances are 1e-8 Ha,
analytic-force component gates are 1e-6 Ha/Bohr, and the chain energy gate is
1e-6 Ha. These tolerances are not loosened for an unavailable engine or timeout.

## Timing, metadata and interpretation

Every timed call creates a fresh Frame/molecule and solver, builds the initial
density, runs the full public calculation, reads the necessary outputs and
cleans up. CUDA work is synchronized before returning. Imports, runtime setup
and binary fingerprints are prepared by the adapter factory; scientific
integrals, densities and orbitals are not. Warmup also uses fresh state; no
converged molecular solution is reused in a measured sample.

The framework records complete-call time separately from process time, which
also includes imports and startup. It retains every cold/warm sample, failures,
raw logs and observables. Performance ratios require the framework's sample,
numerical, source/build and resource gates. Acceptance with one warm sample
provides no qualifying performance ratio.

These are **matched-accuracy** comparisons. Native CPU, CUDA and PySCF do not
have identical stopping criteria. Resolved metadata records actual public
controls; CUDA uses its native density/energy tolerance and orbital threshold,
while unavailable getters/final residuals are marked `not_exposed`. Requested
CPU-only controls are not presented as applied CUDA settings.

ATV observations include the loaded binary path/SHA256, actual package and molpy
versions, compiler/backend information, thread pools and resolved settings.
PySCF reports its actual thread configuration. For example, a wheel without
OpenMP may still report one PySCF thread after a request for eight;
`resource_mismatch=True` prevents a ratio. File/build identity is not inferred
from a repository commit or a clean-looking source tree.

Device free-memory checkpoints are not allocation peaks. A numerical CUDA result
or a public on-device flag alone is not complete CUDA-only residency evidence;
trace qualification must cover the relevant scientific windows. Missing oracle
results cannot pass comparisons. Reports retain unsupported strategy/backend
columns and catalog gaps.

## Molecular density-functional theory

`rks` and `uks` use the public Python KS methods and a live PySCF reference.
Inputs live in [the DFT fixtures](../systems/dft.json) and [shared HF fixtures](../systems/hf.json).
Run the complete declared acceptance matrix on a CPU compute allocation:

```sh
python -m benchmarks run --method rks --method uks --tier acceptance \
  --threads 1 --repeats 1 --warmup 0 --timeout 300 --no-snapshot \
  --out dft-acceptance
```

The PBE0/def2-SVP energy row also exercises the 16-water chain in
[`hf.json`](../systems/hf.json). Run it with both Python packages installed
and a fresh output directory.

```sh
python -m benchmarks run --method rks --tier performance --system water_chain16 \
  --threads 8 --repeats 1 --warmup 0 --timeout 300 --no-snapshot \
  --out build/rks-chain16
```

This case calls `RKS.run(frame)` on 48 atoms (384 spherical AOs). It checks
the Frame energy against the method total within 1e-10 Ha and compares the
total with live PySCF within 1e-8 Ha. Both solvers must converge within 200
cycles with energy and gradient tolerances of 1e-12 Ha and 1e-8.
See the [reference record](../../regressions/scf/rks/REFERENCE.md) for the
grid and direct J/K settings.

The water row `rks.lsda.sto3g.energy` also compares `grid_electrons` and
`grid_xc_hartree` with PySCF at the converged density. Absolute tolerances
are 1e-8 electrons and 1e-8 Ha respectively.

The rows name their XC ingredients explicitly: LSDA uses VWN5; B3LYP uses
VWN-RPA; PBE0 includes 25% exact exchange. Standard CAM-B3LYP uses libxc
functional 433 on the reference side, including short-range ITYH-B88 and
VWN5. PBEsol, revPBE and RPBE use their explicit exchange/correlation pairs.
The `optb88vdw.sto3g` energy and force rows use `GGA_X_OPTB88_VDW,LDA_C_PW`
for water (asymmetric for forces), H₂⁺ and triplet O₂. This semilocal pair
excludes nonlocal correlation, dispersion corrections and exact exchange.
See the [point and molecular pins](../../regressions/scf/optb88-molecular/REFERENCE.md).
Both engines use the declared
MatchPySCF/level-3 quadrature. Native `RKS.grid` and `UKS.grid` accept `SG0`,
`SG1` and `MatchPySCF`; this benchmark explicitly selects `MatchPySCF` rather
than relying on their different defaults. PySCF forces include moving-grid
response, and every force component is compared at 1e-6 Ha/Bohr, alongside
the 1e-8 Ha energy gate. Spherical def2-SVP PBE/PBE0/CAM rows cover the Cartesian
XC-density transformation needed by analytic gradients.

For CPU RKS and UKS, each SCF energy uses the density that generated the
Coulomb and exchange-correlation terms. The orbital update supplies the next
density. Both the energy change and the orbital residual must pass their
thresholds before the solver reports convergence. In direct SCF, the
density-weighted Schwarz cutoff is divided by the Cartesian basis size
to limit energy drift from screening incremental Coulomb and exchange
updates.

PBEsol, revPBE and RPBE cover both STO-3G and spherical def2-SVP.
The def2-SVP cases use `solver.init_guess = "minao"` in both programs.
The starting density comes from neutral atoms projected onto the spherical
basis. To investigate distinct stationary solutions, request `"hcore"`
explicitly in both programs for a separate comparison.
For each functional, def2-SVP adds RKS energies on water and forces on water
and distorted water. UKS energies and forces cover doublet H₂⁺ (empty minority
spin) and triplet O₂ (both spins populated). Each force calculation also
checks the energy. PBEsol also includes `water7_oh`, a neutral doublet
with 40 α and 39 β electrons. Use the same MINAO start for both calls.
The UKS adapters report ⟨S²⟩ in `metadata["resolved_settings"]["spin_square"]`.
The PySCF records also give occupations and frontier energies in α, β order.
A missing frontier level (for example the β HOMO of H₂⁺) is null.

For a larger closed-shell convergence check, select the performance tier of
`rks.pbesol.def2svp.energy` or `rks.pbesol.def2svp.forces`. The 12-water system uses the first 36 atoms of
`water_chain16`. Both systems use the same spherical basis and level-3 grid
as the water monomer. PySCF reports the main iteration count, energy change
and orbital gradient norm separately from the extra-cycle gradient norm.

To compare these 27 def2-SVP calculations with the
[archived PySCF results](../../regressions/scf/gga-family-def2svp/REFERENCE.md),
run the following from the repository root with the HF-enabled Python package
and benchmark dependencies installed.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python - <<'PY'
import json
from pathlib import Path

from benchmarks.framework.comparison import compare_values
from benchmarks.scf.bench_rks import SPEC as rks
from benchmarks.scf.bench_uks import SPEC as uks
from benchmarks.scf.dft import atv_adapter

rows = {r.id: r for r in rks.rows + uks.rows}
pins = Path("regressions/scf/gga-family-def2svp/pyscf.jsonl")
for line in pins.read_text().splitlines():
    pin = json.loads(line)
    row = rows[pin["row"]]
    system = next(s for s in row.systems if s.id == pin["system"]["id"])
    cpu = next(p for p in row.participants if p.id == "atv.cpu")
    values = atv_adapter(row, system, cpu, threads=8)()["observables"]
    for check in row.checks:
        key = check.observable
        result = compare_values(values[key], pin[key], check.atol, check.rtol)
        assert result["pass"], (row.id, system.id, key, result)
PY
```

Each observation constructs and releases a fresh solver, molecule and grid.
Consult the [DFT roadmap](../../docs/roadmap/dft.md) for backend coverage.
PW and GPW use different representations and require their own validation. The full acceptance command
records numerical acceptance and diagnostic timings; it does not qualify a
performance ratio or replace the remaining DFT roadmap gaps.

### Molecular PBE0

Select `xc="PBE0"` on `atomiverse.scf.RKS` or `UKS`. The following example
runs the eight [archived PBE0 rows](../../regressions/scf/pbe0/REFERENCE.md)
from a clean checkout with a configured HF and Python build. Set `BUILD`
to its CMake directory and put the matching Python package and extension
on the import path. For this source replay, build the `molcrafts-molpy` wheel
from the checkout selected by `ATV_MOLPY_PATH`. CI pins that checkout in
`.github/ci.toml`. Use a fresh output directory for each run.

```sh
python -m benchmarks attest-build --build-dir "$BUILD" --out build/pbe0-receipt.json
python - <<'PY'
from pathlib import Path
from benchmarks.framework.execution import run_campaign
from benchmarks.scf.bench_rks import SPEC as rks
from benchmarks.scf.bench_uks import SPEC as uks

methods = [m.model_copy(update={"rows": [r for r in m.rows if r.model["xc"] == "PBE0"]})
           for m in (rks, uks)]
result = run_campaign(methods, tier="acceptance", repeats=1, warmup=0,
                      threads=1, timeout=300, root=Path.cwd(), out=Path("build/pbe0"),
                      build_receipt=Path("build/pbe0-receipt.json"))
native = [c for c in result.cells if c.participant_id == "atv.cpu"]
assert len(native) == 14 and all(c.numerical == "pass" for c in native)
PY
```

Each energy observation calls `run(frame)`. Each force observation calls
`forces(frame)` on a fresh solver and converts eV/Å to Ha/Bohr. These
checks cover the two declared bases and geometries only.

## RHF CIS

The smoke tier runs only methane. Acceptance and performance also run
formaldehyde and the eight- and sixteen-water chains.

Select `--method rhf-cis --tier performance --threads 1 --repeats 5 --timeout 3600` in the benchmark command above
with the HF extension and PySCF. Each call converges a fresh Cartesian RHF
reference, then reuses it for both spin channels. Methane
and formaldehyde use the [archived inputs](../../regressions/scf/tddft/cis/REFERENCE.md).
The eight-water chain has 56 STO-3G functions and 640 occupied–virtual pairs.
The methane, formaldehyde and water rows request complete spectra (20, 208
and 640 states per channel). The `water8-low` and `water16-low` rows request
eight roots each to exercise Davidson on clustered states in spaces of
640 and 2560 pairs. Both engines use an energy
threshold of 1e-12 Ha and an orbital gradient threshold of 1e-8, with a
1e-9 residual threshold for iterative TDA. Neither applies a separate density
threshold. For each group with adjacent gaps at most 1e-6 eV, compare the
sum of strengths and the dipole product MᵀM. These quantities are unchanged
by signs or orthogonal mixing within the group. The archived replay also
checks the individual aligned vectors.

## RKS Tamm–Dancoff spectra

With the HF extension and PySCF on the Python path, run

```bash
python -m benchmarks.scf.bench_rks_tda --tier performance --threads 8 --repeats 5 --out /tmp/rks-tda
```

Each sample solves LSDA/STO-3G on the eight-water chain with level-3
quadrature, then requests eight singlets and eight triplets from that
reference. Both engines use SCF thresholds of 1e-10 Ha in energy and
1e-5 in orbital gradient, with no separate density threshold. The TDA
residual threshold is 1e-9 Ha. Each excitation must agree within 1e-4 eV.

## UKS full-response TDDFT

Run `python -m benchmarks.scf.bench_uks_tddft` to compare five triplet
oxygen roots with PySCF. The command prints the temporary report path.
The report takes backend availability, chapter and scope from the
[UKS TDDFT catalog entry](../roadmap/excited-states.uks-tddft.toml).
For the 11-atom system with three waters, run
`python -m benchmarks.scf.bench_uks_tddft --tier performance --out build/uks-tddft`.
Both participants start with a fresh LSDA/STO-3G solve and compute all
366 roots in this case. The benchmark compares the ground energy within
1e-8 Ha and each ordered excitation within 1e-4 eV.

## Clean molecular HF campaign

Use a clean Git checkout and a configured Release build with
`ATV_BUILD_HF=ON`, `ATV_BUILD_PYTHON=ON` and `ATV_BUILD_CUDA=OFF`.
Use the dependencies above and PySCF 2.15.1. From the checkout root, set
`B` to the absolute CMake build directory. Keep the receipt and results
outside the checkout. For example, in Bash:

```bash
E=$(mktemp -d)
python -m benchmarks attest-build --build-dir "$B" --jobs 8 --out "$E/receipt.json"
cp -R python "$E/python"
cp "$B"/_atomiverse*.so "$E/python/src/atomiverse/"
PYTHONPATH="$E/python/src:${PYTHONPATH:-}" python -m benchmarks.scf.hf_clean \
  --build-receipt "$E/receipt.json" --out "$E/results"
```

The campaign validates the four molecular HF catalogue entries, their
roadmap chapters and the full set of CPU rows. Catalogue gaps in other
domains do not affect this scoped run. It checks the native commit, clean flag and binary digest, then
requires live PySCF comparisons for all 23 energy and force workloads across
17 RHF and UHF rows. Acceptance-only zinc cases join the performance run
without changing the catalogue. Spin-square and other guess extensions
are separate. Each participant runs one cold sample and five warm samples
on eight threads, with one untimed call per warm worker. Each call constructs
fresh state. The report in `$E/results` uses median warm times.
See the [reference](../../regressions/scf/hf-clean/REFERENCE.md) for inputs,
convergence limits and tolerances.

To publish the four CPU qualifications, regenerate the molecular HF block
and check it against the same bundle. The GH200 evidence and other HF
entries sit outside the generated block.

```bash
python -m benchmarks roadmap --input "$E/results/results.json" --chapter hartree-fock.md --write
python -m benchmarks roadmap --input "$E/results/results.json" --chapter hartree-fock.md --check
```

## Open-shell MP2

Time UMP2 and diagonal-denominator ROMP2 on a doublet ethyl radical beside
seven waters (28 atoms, spherical def2-SVP). Each call starts from MINAO
and includes the reference SCF. The comparison checks the HF, total,
correlation, opposite-spin and same-spin energies against PySCF.

```bash
python -m benchmarks run --method open_shell_mp2 --tier performance --system ethyl_water7 \
  --threads 8 --repeats 5 --warmup 1 --timeout 300 --out build/mp2-chain
```
