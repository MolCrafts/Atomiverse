# CPU SCF zero-origin dipole and raw quadrupole

`spice-multipoles-cpu`, branched from `loop/dft` at
`7989c39360c909d85611da03d48358c13da69df1`. CPU implementation and qualification
only; CUDA publication and production SPICE replay are separate stages.

## Algorithm and public fields

The private kernel transplants libcint v6.2.0 `src/g1e.c` (`CINTg1e_ovlp`,
`CINTx1j_1e`), `src/g1e.h` (`G1E_RCJ`) and `src/autocode/intor1.c`
(`CINTgout1e_int1e_r`, `CINTgout1e_int1e_rr`). Source notices name Qiming Sun
and Apache-2.0. The fixed bra-base overlap table uses the same vertical and
horizontal recurrences, through orbital f plus two ket orders for rr. One
primitive-pair setup produces S, three r and six independent rr operators.
Canonical shell pairs are contracted in one OpenMP region, without retaining
full operator matrices. The existing normalized density dual
`Pcart = c2s * P * c2s^T` is evaluated once using the shared private BLAS
primitive, with the row-major c2s storage interpreted as its column-major
transpose. No transform copies or generic cubic xtensor products are needed.

PySCF 2.15.1 `scf/hf.py::dip_moment/quad_moment` supplies the contractions:
`mu = sum(Zeff R) - Tr(P r)` and `Qraw = sum(Zeff R R) - Tr(P rr)`.
Retain `nuc_q-elec_q` before PySCF's division by two and traceless transform.
RKS's accepted density already includes both spins; UKS adds its two accepted
spin densities. Nuclei and geometry come from method-owned `ints_atoms_`, not
Frame atomic numbers or elemental atoms. Iodine contributes 25 under def2-ECP;
ghost nuclei contribute zero in the frozen-density kernel. The public KS grid
admission guard for ghosts is unchanged.

Mutable RKS/UKS `run`, `forces` and nested mounts overwrite `kScfDipole`
(x,y,z, e Angstrom) and `kScfQuadrupoleRaw` (row-major nine, e Angstrom^2),
both about (0,0,0). The two keys insert/overwrite independently. Existing
observer keys retain their semantics. Const run writes no Frame fields.
Publication occurs once after the final successful `drive_scf_` attempt,
including requested force completion. The old unconditional result-ready flag
in `drive_scf_core_` is repaired: failed/nonconverged calls invalidate it.
Prior moment values remain untouched on failure, so consumers check convergence
and successful completion before reading them.

## Offline oracle

`pin_spice_moment_controls.py` preserves its existing controls and retained
failed-attempt history. An output named `spice_multipoles.json` selects the
new separate fixture and writes its companion `.h`:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/pin_spice_moment_controls.py \
  --output tools/pyscf_oracle/pins/spice_multipoles.json
```

The fixture contains independently converged original/translated water RKS,
original/translated water-cation UKS, and off-axis CH3I RKS with explicit iodine
ECP. All use spherical def2-TZVPPD, wb97m-v, NLC and dispersion disabled,
level-3 aligned unsorted grids, energy tolerance 1e-12 Ha and orbital-gradient
tolerance 1e-8. CH3I starts from the retained independent ECP oracle density;
water controls converge independently from MINAO, including translated cation.
Public native replays use the offline spin densities as identical seeds. This
qualifies moments and lifecycle, not arbitrary-start SCF convergence.

Pins include spin/total and Cartesian dual densities, overlap/r/all nine rr
on selected complete Cartesian/spherical shell pairs covering s through f,
basis/ECP parameters, AO normalization/order, effective charges, raw moments,
and source/library SHA256 hashes. The header keeps the six independent rr
lanes; the JSON retains all nine. Original water translation residuals are
6.44e-12 e Bohr / 3.42e-11 e Bohr^2; cation residuals are below 1.4e-13.
These are bounded level-3 controls, distinct from final production replay.

## Build and units

C++20 is the repository setting. Exact configuration and touched targets:

```bash
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S /mdata/lijichen/dft-loop/wt/spice-multipoles-cpu \
  -B /root/data/dft-loop/build/spice-multipoles-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_BENCHMARKS=ON \
  -DATV_BUILD_HF=ON -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF \
  -DATV_BUILD_GPW=OFF -DBLA_VENDOR=OpenBLAS
cmake --build /root/data/dft-loop/build/spice-multipoles-cpu \
  --target atomiverse atv_tests bench_spice_multipoles -j 12
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
ctest --test-dir /root/data/dft-loop/build/spice-multipoles-cpu \
  --output-on-failure \
  -R '^(ScfMoments.ContractedCartesianAndSphericalShellBlocksVsLibcint|ScfMoments.FrozenTotalDensityRawMomentsAndEffectiveCharges|ScfMoments.TranslationLawAndGhostNucleus|ScfMoments.IndependentFrameKeysInsertOverwriteAndUnits|ScfMoments.InvalidDimensionsAndOrbitalOrderReject)$'
```

After forward-merging `loop/dft` at `e07897812` (merge `d95cf2fa1`), the fresh
Release build of all three touched targets and all five scoped units pass
(1.66 s total). Integral bounds are 1e-9; frozen
moment bounds are 1e-9 e Bohr / 1e-8 e Bohr^2. Units include raw nonzero trace,
symmetry/order, both density representations, effective ECP charges, zero ghost
charge, translation, independent key presence, overwrite and unit conversion.
There are no SCF solves, timing or external program calls in these units.

The new offline harness input/CLI checks also pass (five checks, 1.342 s):

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/test_spice_moment_benchmark.py \
  --native /root/data/dft-loop/build/spice-multipoles-cpu/bin/bench_spice_multipoles
```

These call no PySCF and run outside CTest. They cover exact name mapping,
empty/unknown/duplicate selection, invalid settings/basis/ECP/density/spin/
charge, backend/repeat validation, and a changed-geometry **zero-density ion**
whose moments must be purely nuclear. That last check proves the native
harness consumes the supplied density and geometry rather than manufacturing
a probe or silently using compiled-in controls. A benchmark-only nlohmann/json
v3.12.0 dependency (MIT, SHA256-locked archive) supplies runtime JSON parsing.

## Public acceptance and timing

Both activities are outside CTest:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
/root/work/.x86_64/bin/python -B benchmarks/perf/scf/bench_spice_multipoles.py \
  /root/data/dft-loop/build/spice-multipoles-cpu/bin/bench_spice_multipoles \
  --backend cpu --fixture tools/pyscf_oracle/pins/spice_multipoles.json \
  --threads 8 --public
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
/root/work/.x86_64/bin/python -B benchmarks/perf/scf/bench_spice_multipoles.py \
  /root/data/dft-loop/build/spice-multipoles-cpu/bin/bench_spice_multipoles \
  --backend cpu --fixture tools/pyscf_oracle/pins/spice_multipoles.json \
  --systems water,translated-water,water-cation,iodomethane --repeat 3 --threads 8
```

The native public driver exercises all three RKS/UKS entries on the five
controls, const purity with missing/existing keys, mutable force publication,
nonconvergence/exception/retry, same-method and same-parent geometry refresh,
repeated nested KS+D3, and a forced one-cycle ASPC corrector/full-SCF fallback.
A stage witness checks one build/destroy per ordinary call and one Fock stage
per iteration. The fallback has two solves and exactly one additional Fock
stage; moment work adds no solve. A converged RI-J solve whose unsupported
analytic-force epilogue throws must leave both keys unchanged and readiness
false. The public component gates remain 1e-5 e Bohr and 1e-4 e Bohr^2.

The refreshed-fixture public replay passes all 33 publication checks after the
forward merge and harness repair. Maximum errors across all entries, repeats
and translated geometry refreshes are 1.4924040226e-8 e Bohr and 3.9210984682e-8 e Bohr^2. Force-call
iteration counts are 7 for all four water controls and 6 for CH3I. The ASPC
fallback reports exactly two solves / three Fock stages. The deliberate
post-convergence force failure reports `converged=true`, `ready=false` and
unchanged prior moments, confirming that convergence alone cannot establish
successful publication. Full logs are retained at
`/root/data/dft-loop/spice-multipoles-public-refreshed.log`.

The initial nested acceptance attempt failed because the harness omitted
`Evaluate::build()`; the sentinels and witness exposed that no nested method
ran. The corrected driver builds its parent and reattaches its diagnostic
witness after private stage teardown. No production kernel change was needed
for that harness failure. Raw diagnostic logs remain outside git under
`/root/data/dft-loop/spice-multipoles-*`.

Complete-term timing boundaries and measured results are recorded in
[the performance note](../../benchmarks/perf/scf/spice-multipoles.md).
At eight matched threads the required fixture-driven water, translated-water,
water-cation and iodomethane calls pass the <=10x gate without exemption:
best-warm native/PySCF ratios 0.101212x / 0.099291x / 0.102131x / 0.235305x.
Maximum frozen-call dipole/raw-Q errors are 3.12639e-13 / 3.97904e-13 a.u.
Translated-cation and the separate 27-atom SPICE probe also pass, at 0.087300x
and 0.203570x. The performance note reports every cold and three warm samples,
component errors, allocation counts/bytes, tracemalloc peaks and process RSS.
Setup/SCF are excluded; integral generation, the native two-BLAS density dual,
contraction, nuclear terms, units and publication are included. The shared BLAS
repair is unchanged. Historical 35.99x CPU failure and its old 0.630131x repair
remain recorded separately; neither is used as the four-system qualification.

The offline generator command above was rerun on PySCF 2.15.1. It refreshes
all five converged controls and their unit header, and now pins the actual
27-atom probe matrix and moments plus basis/ECP/charge/spin/electron metadata.
Both timing drivers load this same fixture at runtime. Explicit CLI name
mapping is documented in the performance note; translated-cation remains a
converged public control and the 27-atom probe remains a separate frozen case.
No timed call runs an SCF.

Direct HDF5 diagnostic: the SPICE-2.0.1 MD5 check passes, and all four stored
arrays on all 14 panel records exactly equal their checked-in extracts.
Existing level-3/exact-JK PySCF-minus-HDF5 maxima are 1.333455423946e-4 Ha,
2.200909623824e-4 Ha/Bohr, 1.696830051401e-4 e Bohr and
1.431637844291e-3 e Bohr². These are **diagnostic differences, not gates or
Atomiverse errors**. No Psi4 runner or new production SCF replay was used.
Raw numeric report and checksum log are outside git at
`/root/data/dft-loop/spice-multipoles-hdf5-diagnostic.json` and
`/root/data/dft-loop/spice-multipoles-spice-checksum.log`.

Ledger: **1 historical CLI/timing-harness stop, now resolved; 1 separate
historical CPU speed failure, already resolved; 0 active stops; 0 new blocked
stops**. One resumed successful implementation/qualification attempt. No CUDA
calls. CPU stage is qualified on its item branch; integration and production
SPICE energy/gradient/multipole acceptance remain pending their later stages.
The created `/root/data/dft-loop/build/spice-multipoles-cpu` tree is removed
at the end of this step; raw logs remain outside git.

## CPU simplification verification (2026-11-20)

Removed the benchmark's duplicate retained total density, repeated spin-density
loading, one-use timer wrapper, redundant string copies, debug dump and unused
includes/binding. Lifecycle witness validation now resets its own counters;
the independent-key unit prepares its unchanged physical fixture once.
Found/fixed: a NaN dipole could disappear in a `std::max` error reduction;
public and timed outputs now explicitly reject nonfinite values. The moment
kernel, public Frame entries and oracle pins are unchanged.

Both requested configurations and the Release three-target build pass, as do
exactly five scoped `ScfMoments` units (1.62 s), five offline harness checks
(1.389 s), both required timing commands and all 33 public publication checks.
Maximum public dipole/raw-Q errors are 1.4924040226e-8 / 3.9210961589e-8 a.u.
The [performance recheck](../../benchmarks/perf/scf/spice-multipoles.md#simplification-recheck-2026-11-20)
retains the complete-call gate. SPICE MD5 and exact extraction of all 14
records pass; the diagnostic PySCF/HDF5 maxima above are unchanged.

Fresh evidence uses `/root/data/dft-loop/verify-spice-multipoles-cpu-` with
suffixes `build.log`, `ctest.log`, `harness-tests.log`, `native-timing.log`,
`matched-timing.log`, `public.log`, `hdf5.json` and `sha256.txt`. The requested
guarded build-tree deletion succeeded. Historical resolved stops remain
CLI/harness 1 and CPU speed 1; active/new stops 0. No CUDA calls. Integration,
resident CUDA moments and production SPICE acceptance remain pending.
