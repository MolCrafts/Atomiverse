# Benchmarks

Benchmarks measure accuracy, speed and resources outside the unit suite. None
of them is registered with CTest. The tree has one axis per directory:

```text
benchmarks/
  README.md  __init__.py  __main__.py  framework/
  roadmap/      <capability id>.toml, one file per capability
  systems/      hf.json dft.json gaff.json
  scf/          bench_{rhf,uhf,rohf,ghf,rks,uks,rmp2,rmp3,fci,selected_ci}.py  hf.py  dft.py
  periodic/     bench_{pw,gpw}.py
  forcefield/   bench_gaff.py
  perf/         CMakeLists.txt  harness/  md/  minimize/  scf/  pw/  periodic/
                semiempirical/{nddo_energy,nddo_forces}/
  compare/      lj-lammps/  gaff-liquid/  gaff-peo-openmm/  gaff-peo-lammps/  am1-sqm/
                nacl-ewald-lammps/
```

- **Framework spine** (`__main__.py`, `framework/`, `roadmap/`): the
  `python -m benchmarks` CLI. It discovers methods, runs isolated workers,
  compares observables, and writes reports and roadmap evidence.
- **`systems/`**: canonical inputs that the Atomiverse and reference
  participants share. Methods read these files and do not embed their own copies.
- **`scf/`, `periodic/`, `forcefield/`**: framework methods. Each `bench_*.py` compares
  public Atomiverse calls with a live independent engine. See
  [scf/README.md](scf/README.md), [periodic/README.md](periodic/README.md) and
  [forcefield/README.md](forcefield/README.md).
- **`perf/`**: native C++/CUDA timing: the `atv_perf` executable (every
  timing case, each checked against a CPU twin, an oracle or an invariant)
  and four non-timing executables, built by CMake into `<build>/bin` and
  driven by `python -m benchmarks perf|profile`. See [perf/README.md](perf/README.md).
- **`compare/`**: scripts that drive Atomiverse and an external engine
  (LAMMPS, OpenMM, AmberTools SQM) on the same input. Each subdirectory has
  its own README.

## Rules

1. A framework method is `benchmarks/<domain>/bench_*.py`, exactly one level
   deep. `__main__.py` globs `*/bench_*.py`, and each match must export a
   `Method` named `SPEC`. A file that matches without a `SPEC` is an error.
   Shared helpers use other names (`hf.py`, `dft.py`).
2. Native timing lives only under `perf/<domain>/`, built only with
   `-DATV_BUILD_BENCHMARKS=ON`. A new native benchmark is an `ATV_PERF_CASE`
   in a source listed by one `atv_perf_cases()` line of `perf/cases.cmake`, linked
   into `atv_perf`; it is not a new executable. Only harnesses that cannot
   share a process (`count_allocations`, the MPI harnesses) stay standalone.
3. `compare/` holds only scripts against external engines. They may call
   binaries from `perf/`, but they don't declare framework methods.
4. Inputs shared by several participants belong in `systems/`.
5. **Results are never committed.** `.gitignore` ignores `benchmarks/**/results/`.
   Campaigns write under `build/` or outside the source tree. A document may
   quote a measured number together with its hardware, but it must not link
   to a result bundle.

## Framework CLI

The canonical HF campaign is `tools/check.py benchmark-hf`. It builds the native
extension and MolPy runtime from the same pinned source and uses the existing
build receipt and independent comparison inventory. Python dependencies come
from `python/pyproject.toml`; no second benchmark dependency list is maintained.
Optional GPU oracles count as available only if they actually import and run.

```bash
python3 tools/check.py benchmark-hf
uv run --project python --no-sync python -m benchmarks list
uv run --project python --no-sync python -m benchmarks catalog
```

`run` selects coverage with `--tier {smoke,acceptance,performance}`,
`--method` (repeatable) and `--system` (explicit IDs, marked partial). Its
other options are `--threads`, `--repeats`, `--warmup`, `--timeout` and
`--require-cuda`. Each method can also run as a module, for example
`python -m benchmarks.scf.bench_rhf --tier smoke --out build/rhf-smoke`.

A campaign writes:

- the authoritative `results.json`;
- every cold and warm observation and log;
- a detailed CSV, `matrix.md` and `matrix.html`;
- roadmap evidence, JUnit and `snapshots/benchmark.json`.

The matrix's last column identifies the actual hardware and environment. A
controlled speedup requires all of these:

- five samples;
- passing observables;
- consistent native binary fingerprints;
- a matched resource policy.

Without them, the report shows raw times and no ratio.

`--no-snapshot` writes the scientific results, tables and raw evidence without
the optional molci CI envelope. The result protocol records this choice. By
default, the coordinated molcrafts-ci 0.3 API is required, and an older
envelope schema is never substituted.

- `validate --input <results.json>` checks the strict result contract.
  `molci validate-snapshot <snapshot.json>` checks the storage envelope.
- `report --input <results.json> --out <dir>` regenerates the views from the
  stored observations.
- `source --out <manifest.json>` captures source hashes for moving a frozen
  source snapshot. `run --source-manifest` checks every declared source before
  and after execution. It doesn't infer that an installed library was compiled
  from that source.
- `roadmap --input <results.json> --chapter hartree-fock.md --write` updates
  only the chapter's generated evidence block. `--check` detects drift. A
  local dirty build, missing coverage or an unqualified CUDA window cannot
  promote a ✓ or ⚡ mark. Performance qualification also needs the
  capability's acceptance coverage.
- `attest-build` gives a source-qualified build. Configure CMake first; this
  command then runs the build and records the unchanged source, the compiler
  settings and the native library hash. Install that exact library and pass
  the receipt to `run`:

```bash
python -m benchmarks attest-build --build-dir build/hf-native --jobs 2 \
  --out build/hf-build-receipt.json
python -m benchmarks run --tier acceptance --build-receipt build/hf-build-receipt.json \
  --out build/hf-acceptance
```

Every Atomiverse worker checks its loaded binary against the receipt. A
receipt doesn't make a dirty tree a clean release, and it doesn't qualify
CUDA-only residency. Keep receipts and logs under `build/` or outside the tree.

The manual CI workflow includes an HF benchmark job. CUDA and HPC campaigns
run through molq on their declared hardware and emit the same result schema.
Historical regression gates, multi-shard merging and automated profiling are
not implemented. They are future work, and nothing falls back to them.

## Direct RPA on eight water molecules

Use a Python environment with the HF-enabled Atomiverse package, molpy,
the benchmark dependencies and PySCF. From the repository root run

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  python -m benchmarks.compare.direct_rpa --system water_chain8 --repeat 5
```

Each pair runs PySCF then Atomiverse with fresh RHF solvers on the same
Cartesian STO-3G geometry. Both use a core guess, energy tolerance 1e-12 Ha
and gradient tolerance 1e-9. Each time includes RHF and the full response.
The reference diagonalizes the symmetric Casida matrix from PySCF's
`dRPA.get_ab()` for all 640 singlets. Run zero checks accuracy and warms
both engines. The final JSON line gives the best measured seconds for
Atomiverse (`t_s`) and PySCF (`t_oracle_s`). Every pair must agree within
1e-6 Ha on each ordered pole, trace, correlation and total energy and satisfy
the plasmon and total energy identities within 1e-12 Ha.
