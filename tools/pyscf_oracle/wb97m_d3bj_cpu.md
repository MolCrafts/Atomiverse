# Molecular two-body D3(BJ), CPU

CPU implementation of the dispersion term for omegaB97M-D3BJ. This is the
geometry-only correction, with s6=1, s8=0.3908, a1=0.5660, a2=3.1280 Bohr,
s9=0 and ATM=false. It does not qualify full SPICE total observables or CUDA.
The existing ES unification spec defines this as a single-pass Potential,
not another SCF loop.

## Implementation and source

`cpu::scf::D3BJ{1, .3908, .5660, 3.1280}` owns reusable workspace behind a
private implementation. Its default constructor still selects PBE damping;
all parameters, including independent CN/pair cutoffs (40/60 Bohr), are
constructor arguments. `run(const Frame&)` reads geometry without writing
Frame; `run(Frame&)` overwrites energy in eV; `forces(Frame&)` overwrites
energy and negative-gradient forces in eV/Angstrom. The physical result
object contains Hartree and Hartree/Bohr. Mounted `launch` accumulates one
correction, honoring both parent force-request flags. It allocates no
workspace during launch. Identity/population edits refresh workspace in
setup, and every evaluation reads elemental atomic numbers, including I=53
when the electronic method uses an ECP. The Frame box is ignored.

The molecular kernel fills the public result's preallocated force storage
directly, without a second result buffer or force copy. Only the internal GPW
entry assembles its isolated-system virial. The shared D4 force-addition helper
serves both mean-field and post-HF gradients; one-use energy/force forwarding
helpers and the duplicate gradient loop/logging are removed.

The PBE-default `MeanFieldMethod::d3bj` fold-in has been removed. Mount D3BJ
beside RKS/UKS on the parent force/evaluate phase. D4 retains its existing
independent path. Both RKS/UKS run overloads and forces retain their shapes.
The earlier gradient performance/acceptance driver is migrated to the new
constructor/result interface.

The shared `cpu/gpw/internal/dftd3.cpp` owns the molecular algorithm; the
existing `dftd3_pbe_bj` entry delegates isolated two-body molecular work to
that same workspace. GPW's explicit CP2K CN counting, threshold, damping,
ATM and conversion constants stay distinct. Complete C6 and r0 tables are
shared; molecular covalent/r4r2 constants follow the oracle. The old GPW-only
six-element coverage unit is replaced by an HF-closure complete-table unit.
The old and transplanted 5,356 r0 entries were compared: every raw value is
identical, before the retained CP2K unit conversion. All 78 formerly supported
C6 reference records also match exactly; generated tables reproduce byte for
byte from the cached sources.

Direct source transplants:

- simple-dftd3 v1.7.0, commit
  `84cb7cddd8d6669c4ecd59b06d53e0d373656239`, LGPL-3.0-or-later:
  `src/dftd3/model.f90` (`weight_references`, `get_atomic_c6`),
  `ncoord.f90`, `damping/rational.f90`, `disp.f90`, `reference.f90`,
  `param.f90`, `cutoff.f90`, `data/r4r2.f90`, `data/vdwrad.f90`.
- mctc-lib v0.7.0, Apache-2.0: `src/mctc/data/covrad.f90`,
  `io/convert.f90`, `io/constants.f90`, `io/codata2018.f90`.
  The CODATA expression gives Bohr=0.5291772109044924 Angstrom.

The generated header preserves the upstream 103-element/7-reference layout,
including explicit zero coefficients and reference metadata for heavy
actinides; these are source data, not missing element pairs. Pair completeness
is validated, and absent pairs never silently contribute zero. Molecular CN
contributions below 1e-6 survive, normalized reference weights use upstream's
log-sum-exp shift, and analytic forces include the full CN derivative chain.
No ATM term or smooth cutoff is enabled.

Mechanical table reproduction, with already cached sources:

```bash
python3 tools/pyscf_oracle/transplant_d3_tables.py \
  --source /root/data/dft-loop/oracle-src/simple-dftd3-v1.7.0 \
  --mctc /root/data/dft-loop/oracle-src/mctc-lib-v0.7.0 \
  --output include/atomiverse/cpu/gpw/basis_data/dftd3_reference.h
```

## Independent pins

The oracle generator calls PySCF's installed `DFTD3Dispersion` and the original
Grimme executable independently, never the native implementation. It read
PySCF's dispersion, SCF parsing and gradient wrapper sources. The geometry-only
Mole supplies elemental species directly, without a basis or an SCF solve.
All raw PySCF outputs and original wrapper stdout/parsed records stay separate.
Pins record source/binary/generator/manifest hashes, parameters, units and
cutoffs. Original D3 uses its native Bohr conversion 0.52917726 Angstrom,
40 Bohr CN and sqrt(9000) Bohr pair cutoff; PySCF uses 40/60 Bohr. Original
energies have eight digits after the decimal in Hartree; gradients retain full
precision. These differences are preserved, without adjusting either oracle.

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /root/work/.x86_64/bin/python \
  tools/pyscf_oracle/pin_wb97m_d3bj.py \
  --manifest tools/pyscf_oracle/inputs/wb97m_d3bj.json --method wb97m --atm false \
  --original /root/data/dft-loop/bin/dftd3-original \
  --output tools/pyscf_oracle/pins/wb97m_d3bj.json \
  --header tests/cpu/scf/pins/wb97m_d3bj.h
```

The 404 cases contain three conformers each of water, bromomethane and
iodomethane; all 120 unordered pairs over SPICE's 15 elements at 2.7, 6 and
12 Bohr; 30 CN-sensitive environments; four cutoff controls; and one checked-in
27-atom SPICE geometry reused from the accepted ERI fixture. This last record
qualifies only its D3 correction, not SPICE's stored total energy/gradient.

All checked-in energy/gradient lanes pass both original gates: 1e-8 Ha and
1e-7 Ha/Bohr. Maximum native-minus-PySCF errors are 1.39e-17 Ha and
1.83e-17 Ha/Bohr. Maximum native-minus-original errors are 9.8531e-9 Ha and
3.7932e-9 Ha/Bohr. Tests read compiled in-tree pins only; they never call an
oracle or read external files.

## Scoped validation

Release configuration:

```bash
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S . -B /root/data/dft-loop/build/wb97m-d3bj-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF -DATV_BUILD_GPW=OFF \
  -DBLA_VENDOR=OpenBLAS -DATV_BUILD_BENCHMARKS=ON
cmake --build /root/data/dft-loop/build/wb97m-d3bj-cpu \
  --target atomiverse atv_tests bench_wb97m_d3bj bench_wb97m_gradient -j 16
ctest --test-dir /root/data/dft-loop/build/wb97m-d3bj-cpu --output-on-failure \
  -R '^(Wb97mD3BJ\.(DualOracleConformers|DualOracleAllSpicePairs|DualOracleEnvironmentsAndCutoffs|CompleteReferenceTablesAndConventions|SmallCoordinationTailsAndNormalizedDerivatives|FrameOverwriteAndConstPurity|LaunchAccumulatesOnceAndHonorsForceRequest|ValidationAndPopulationReuse)|Wb97mGradient\.(RestrictedFullGridResponse|UnrestrictedFullGridResponse)|EcpGradient\.RhfEcpRunsSiblingsThrowSingleAtomZeroForce|SphericalGradient\.RhfSphericalRunsSiblingsStillThrow)$'
```

Twelve scoped units pass in 4.77 seconds: eight new D3 units and four existing
primitive tests whose private gradient-constructor calls changed. Complete
SCF and workflow checks remain outside CTest. Table/source generation and
pinning are offline operations. The initial generator import error, a build
racing pin output, test Span/meta type errors, and rejection of upstream's
explicit zero actinide coefficients were corrected; initial failed logs remain
in `/root/data/dft-loop/d3-*.log`. No numerical gate was weakened.

The branch first merged current loop/dft as `ba858f7b9`, preserving both sides'
ledger history. That merge's Release atomiverse/atv_tests build passed; the
old item branch had only documentation and no item test cases. The one
historical licensing stop remains resolved by the operator's internal-project
decision; zero active stops and zero new blocked-item stops.

See [complete-call timings and composition](../../benchmarks/perf/scf/wb97m-d3bj.md).
No CUDA jobs were requested. CUDA implementation/performance gates and full
SPICE total-observable qualification are later items.

## CPU simplification verification

The fresh Release build of exactly `atomiverse atv_tests bench_wb97m_d3bj`
passes with `-j 16` and the configuration above. The exact twelve-case filter
above passes in 4.57 seconds with `--no-tests=error`, both affinity variables
unset, and OMP/OpenBLAS threads set to eight. Fresh GTest XML contains exactly
twelve cases and no failures. The modified reuse unit also verifies that the
caller-owned force storage is retained and cleared beyond the pair cutoff.
Both repeated-parent RKS/UKS composition modes and the cold/three-warm timing
driver pass under the same thread settings. No tests call PySCF.

Maximum D3 errors from the fresh XML are 1.3877787807814457e-17 Ha and
1.8214596497756474e-17 Ha/Bohr against PySCF, and 9.853001199655598e-9 Ha
and 3.793188845489792e-9 Ha/Bohr against original D3. The full SPICE HDF5
passes `md5sum -c`. Generator/manifest and all recorded oracle source/binary
SHA256 checks pass, as do ATM/parameter assertions and exact, unique C++ rows
for all 404 JSON records. Oracle inputs, generator and pins are unchanged.

Fresh build/CTest/composition/timing logs, binary SHA256 sums, twelve XML
records and maximum-error JSON are under
`/root/data/dft-loop/verify-wb97m-d3bj-cpu-*`. Previous verification artifacts
are preserved in a `verify-wb97m-d3bj-cpu-before-simplify-*` directory. The
build tree is removed after verification. Zero new blocked-item stops and
zero CUDA calls; full SPICE total observables and CUDA remain separate items.
