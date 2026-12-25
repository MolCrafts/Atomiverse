# Private CPU core derivatives

The CPU owner is `cpu::scf::internal::CoreDerivatives`. Shell and nuclear
centers are independent indexed rows. The owner deep-copies their geometry
and coefficients, retains normalized spherical transforms, evaluates angular
class batches with reserved worker scratch, and contracts a real symmetric
spin-summed fixed density. It does not scatter centers to atoms or construct
atom-by-AO derivative tensors. Optional caller-owned publication includes every
required value and derivative block; `inspect` returns one bounded ordered
pair. Calls on the same owner are sequential. `reset_geometry` replaces the
snapshot transactionally; a rejected input preserves the previous state.

The algorithm is transplanted from libcint **v6.2.0**, `src/g1e.c`
(`CINTg1e_ovlp`, `CINTg1e_nuc`, `CINTnabla1i_1e`, `CINTnabla1j_1e`),
`src/cint1e.c` (`CINT1e_loop`), `src/g2e.c` (`CINTnabla1i_2e`) and
`src/autocode/{grad1,intor1}.c` (`ipkin`, `ipnuc`, `iprinv`, `kin`).
Copyright (C) 2013- Qiming Sun, Apache-2.0. Source derivative operators are
composed lazily over shared Cartesian recurrences. Kinetic energy carries its
factor of 1/2 once; ipkin's `{1,2,0,0,3,1,1,3}` ceilings extend through 4/5
and combined order 9 for f/f. Coulomb derivatives require up to four roots;
libcint's `u/(1+u)` root mapping is preserved. Existing native Rys roots are
reused, with no runtime oracle dependency.

Signs and nuclear assembly come from PySCF **2.15.1**,
`pyscf/grad/rhf.py:get_hcore,hcore_generator,grad_nuc`, Copyright PySCF
Developers, Apache-2.0. Basis derivatives are `-int1e_ipkin` and
`-int1e_ipnuc`; the operator derivative is
`-Z*(int1e_iprinv + int1e_iprinv.T)`. The operator expression is evaluated
per primitive/root; no translation projection is applied. Iodine's effective
ionic charge is 25. Ghosts retain basis derivatives and have zero nuclear
charge. ECP U/dU is outside the Coulomb core term.

## Offline pins

Run from the item worktree with the independent installed oracle:

```sh
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 /root/work/.x86_64/bin/python -B tools/pyscf_oracle/pin_gaussian_core_derivatives.py --threads 16 --spice-hdf5 /root/data/spice/SPICE-2.0.1.hdf5 --spice-group 103147721 --spice-conformer 0 --output tools/pyscf_oracle/pins/core_derivatives.bin --spice-output tools/pyscf_oracle/pins/core_derivatives_spice.bin
```

The `ATVCOR01` little-endian binary format is read by
`core_derivatives_fixture.h`. Each record contains its name, shell/nuclear/AO
counts, Cartesian or spherical flag, explicit shell-center rows and ownership,
primitive exponents/normalized native coefficients, ionic charges/coordinates,
spin-summed density, complete packed block outputs and separate contracted
responses. Layout is documented in the owner header and provenance sidecars.
The sidecars fingerprint the generator, scientific sources, linked oracle
binaries and binary output, and retain AO order, basis, geometry and units.
Tests read checked-in binaries only.

Small fixtures cover all ordered s/p/d/f classes in Cartesian/spherical bases,
tight/diffuse primitives, nonzero f, B/Br/I, water/cation, signed/zero/shared P,
permutations, distinct coincident ghost shell centers, independent basis and
operator motion, and rigid translation. The complete SPICE 103147721/0 fixture
contains 27 atoms, 243 shells, 639 spherical/711 Cartesian AOs, all 29,646
canonical pairs and every nucleus. It qualifies frozen core terms only,
not full SCF observables or comparison of those observables with the HDF5.

## Scoped validation and subsequent timing

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ctest --test-dir /root/data/dft-loop/build/gaussian-core-derivatives --output-on-failure -R '^GaussianCoreDerivatives\.(CartesianThroughF|SphericalThroughF|FrozenCoreContraction|DistinctShellAndNuclearCenters|ReuseAndReset|RejectsInvalidInputs)$'
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 /root/data/dft-loop/build/gaussian-core-derivatives/tests/atv_tests --gtest_filter='GaussianCoreDerivatives.CartesianThroughF:GaussianCoreDerivatives.SphericalThroughF:GaussianCoreDerivatives.FrozenCoreContraction:GaussianCoreDerivatives.DistinctShellAndNuclearCenters:GaussianCoreDerivatives.ReuseAndReset:GaussianCoreDerivatives.RejectsInvalidInputs'
```

Use direct GTest for the 16-thread pass: CTest's registered environment sets
the thread count to one.

Every value and each of the three contracted energies must agree within
1e-8 Ha; every separate derivative component,
contracted leg and combined response within 3e-6 Ha/Bohr. Raw summed-center
translation must remain within 1e-10, without projection. Unit tests contain
no timing or SCF solve.

The separate benchmark publishes all block outputs, contracts the fixed P,
validates every component outside timing and reports cold/three warm samples,
setup/evaluation/publication/release, work counts, observed C++ allocation lifetimes,
complete release and process peak RSS. Each sample repeats complete calls until
at least 0.5 seconds of measured work, published as `sample_s` in addition to
the mean complete-call `total_s`. Both qualifiers reject nonfinite/nonpositive
durations and incomplete aggregate samples. Its allocation monitor excludes direct
library mallocs and allocator reservations; RSS is process-wide. Timing is
outside CTest and includes input snapshots, spherical transforms and final
owner/output deallocation. Fixture
I/O and component validation are excluded on both sides.

```sh
/root/data/dft-loop/build/gaussian-core-derivatives/bin/bench_gaussian_core_derivatives_cpu --fixture tools/pyscf_oracle/pins/core_derivatives_spice.bin --complete --repeat 3
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 /root/work/.x86_64/bin/python -B benchmarks/perf/scf/bench_gaussian_core_derivatives.py --atv /root/data/dft-loop/build/gaussian-core-derivatives/bin/bench_gaussian_core_derivatives_cpu --threads 16 --repeat 3 --cpu-speed-stops 0 --output /root/data/dft-loop/core-derivatives-timing-16.json
```

The driver runs PySCF with the same inputs/threads, verifies replay and applies
the CPU speed gate (1.0x, or 1.5x after two recorded item speed stops).
[Fresh CPU continuation](../../benchmarks/perf/scf/gaussian-core-derivatives-cpu.md)
passes this gate at 0.194089669x with cpu_speed_stops=0. Both pin binaries are
unchanged; sidecar basis keys are now canonical across Python hash seeds.
The subsequent [CUDA continuation](../../benchmarks/perf/scf/gaussian-core-derivatives-cuda.md#execution-continuation-2026-11-23-qualified)
passes all six units, complete 14-record accuracy, 1.619904345x CPU/CUDA speed
and nine clean CUPTI ranges on A100 sm_80. Full SCF forces/moments and native
SPICE observable acceptance remain pending.
