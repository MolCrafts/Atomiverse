# SPICE reference numerical settings (CPU offline stage)

The active production path is [the fixed 14-record replay](spice_production_replay.md).
The earlier uncertainty requirement below is retired by the operator policy
of 2026-11-20; these sections preserve historical evidence only.

The archived study/control pins retain their original source hashes, available
at commit `907093bb0`. The historical commands below describe that revision.
The later simplifications share fitting, response, observable and atomic JSON
publication helpers with the historical generators and analyzers; newly
generated studies record the new hashes. Analyzers continue to reject mixing
archived results with changed generators. The archived results and their
source identities are not relabelled.

The first sections retain the earlier 196-solve study and its historical
results. The historical-controls continuation below adds separate evidence
and supersedes the earlier experiment/stop status without changing its pins.

The stored SPICE observables remain the reference. No ATV output is used in
this study. All fourteen records, ordering, export units, raw zero-origin
quadrupoles and effective ECP charges are inherited unchanged from the
checksum-locked subset. Output nearest-rounding half-ULP bounds remain separate
componentwise arrays in `spice_reference_qualification.json`.

`spice_reference_sensitivity.py` independently solves the recovered archive
geometry and the export-rounded geometry with identical settings in each
panel. It records signed responses for energy, every gradient component,
dipole and raw quadrupole. Panels vary SCF energy/orbital-gradient thresholds
and exact-JK screening separately from quadrature. The quadrature series is
unpruned 75/302, 99/590 and 150/974; the original pruned level-3 panel is kept.
DF-JK uses the explicit recovered auxiliary name, with both grid response and
analytic auxiliary-basis response enabled. No density-fitting default is used.
Nonconvergence is retained explicitly and cannot produce a response/envelope.
The solver calls the inspected PySCF implementations, including range-separated
DF exchange; it does not independently reconstruct their algorithms.

The generator's `df-refined` panel label is **not** a basis refinement:
installed PySCF maps def2-QZVPP-JKFIT to exactly the same basis data as
DEF2-UNIVERSAL-JKFIT for all twelve retained elements. Its numbers are an alias
control (`gto/basis/__init__.py` maps both names to
`def2-universal-jkfit.dat`). The summarizer explicitly leaves auxiliary refinement pending. No zero
alias difference can certify a complete-auxiliary-basis error.

`summarize_spice_reference_sensitivity.py` reports both geometry-specific
observable differences and changes in the geometry response between panels.
Its lane-wise finite-sample envelope is only a measurement over those solves;
it is not a certified infinite-grid/SCF/DF uncertainty bound. Missing or
nonconverged required panels remain pending. Measured PySCF–SPICE residuals
are never inputs to these envelopes. SPICE acceptance bounds remain null.
Matched PySCF reproducibility gates remain 1e-6 Ha energy, 3e-6 Ha/Bohr gradient,
and 1e-5 a.u. dipole/raw quadrupole.

## Source audit

Inspected installed PySCF 2.15.1 `dft/rks.py:get_veff`,
`grad/rks.py:get_vxc_full_response,grids_response_cc,grids_response_becke`,
`df/df_jk.py:density_fit`, `df/grad/rks.py:get_veff,Gradients`,
`dft/radi.py:treutler_ahlrichs,treutler_atomic_radii_adjust`,
`scf/hf.py:dip_moment,quad_moment`, `dispersion/dftd3.py`, and
`lib/deps/include/xc_funcs.h` (functional 531). The sensitivity artifact
records the installed Python source hashes and actual PySCF/libxc versions.

Retained stdout establishes DEF2-UNIVERSAL-JKFIT, Schwarz cutoff 1e-12,
fitting condition 1e-10, weights tolerance 1e-15, XC density threshold 1e-13,
and libxc 5.1.5 or 6.2.2 per record. The current oracle uses libxc 7.1.2.
These values are recovered in the qualifier, not guessed from defaults.
Iodine stdout explicitly says its ECP gradient terms were computed numerically;
the numerical displacement/error is not established by that statement.

Fetched Psi4 v1.4.1 `psi4/src/psi4/libfock/cubature.cc` through the proxy to
`/root/data/dft-loop/oracle-src/psi4-v1.4.1/cubature.cc`:
SHA256 `e28cc7ea2693c0d3d043e6a4970630977be06af82d48c6944a2989a1e73c8d4a`.
`RadialGrid::build_treutler` uses the same element-specific eta table and
Treutler mapping as PySCF's radial function, with alpha=1 in retained stdout.
`NuclearWeightMgr` uses true atomic numbers, square-root Bragg-Slater radius
ratios, clipped size adjustment, and the Becke polynomial. Its radius table
is printed to three decimals in Bohr; PySCF BRAGG_RADII is converted from its
Angstrom table. A common scheme name and point count alone therefore do not
establish identical partitions, weight thresholds, blocking or derivatives.
No engine-equivalence bound follows from this source inspection.

Remaining independent qualification: actual auxiliary refinement, finite-grid
tails, historical radial/partition and screening equivalence, historical
libxc/dispersion/basis/ECP version differences and the numerical ECP-gradient
error. These are not substituted by output quantization or a measured
cross-engine residual. A Psi4 runner is neither used nor required to compare
the immutable HDF5 observables.

## Reproduce outside CTest

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_reference_subset.py \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --manifest tools/pyscf_oracle/inputs/spice_reference_subset.json \
  --output /root/data/dft-loop/spice-reference-settings-candidate.json
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/qualify_spice_reference_subset.py --historical-level3 \
  --candidate /root/data/dft-loop/spice-reference-settings-candidate.json \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --output /root/data/dft-loop/spice-reference-settings-baseline-qualification.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/spice_reference_sensitivity.py \
  --output /root/data/dft-loop/spice-reference-sensitivity-replay.json
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/summarize_spice_reference_sensitivity.py \
  --input /root/data/dft-loop/spice-reference-sensitivity-replay.json \
  --output /root/data/dft-loop/spice-reference-sensitivity-replay.json
```

The summarizer checks the executed generator SHA256 and terminal completion of every requested panel. Study results are
checkpointed separately; an interrupted solve cannot masquerade as a complete
fourteen-record artifact. No sensitivity solve or external engine is registered
with CTest. CUDA scope is none for this harness.

## CPU validation

The requested Release configuration (`ATV_BUILD_HF=ON`, CUDA/PW/GPW off,
OpenBLAS, local MolPy) built `atomiverse atv_tests` successfully. The build
directory `/root/data/dft-loop/build/spice-reference-settings` was deleted
afterward. No C++ implementation or CUDA code changed.

Scoped helper commands (no PySCF imports):

```bash
cd tools/pyscf_oracle
OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B -m unittest \
  test_spice_reference_subset.SpiceReferenceSubset.test_recovered_numerical_settings_and_separate_rounding_lanes \
  test_spice_reference_subset.SpiceReferenceSubset.test_qualification_rejects_changed_source_provenance_and_scf \
  test_spice_reference_sensitivity.SpiceReferenceSensitivity.test_component_response_preserves_sign_shape_and_small_lanes \
  test_spice_reference_sensitivity.SpiceReferenceSensitivity.test_envelope_is_componentwise_and_rejects_empty_or_changed_shapes \
  test_spice_reference_sensitivity.SpiceReferenceSensitivity.test_completion_rejects_interrupted_last_record \
  test_spice_reference_sensitivity.SpiceReferenceSensitivity.test_panel_comparisons_keep_missing_and_nonconverged_explicit
```

Fresh candidate replay passes all fourteen records with maximum differences
2.956e-12 Ha, 2.274e-13 Ha/Bohr, 2.203e-12 e Bohr and 9.437e-12 e Bohr².
The complete HDF5 MD5 check and exact re-extraction pass. Retained source pins
are byte-unchanged; the qualification report identifies the fresh candidate.

## Completed finite sensitivity study

All fourteen records completed seven paired panels: 98 converged panel pairs,
196 converged SCF/analytic-gradient/moment calculations. Every retained
orbital basis/ECP map, electron count, AO count and PySCF version matches the
original pins. Baseline replay again passes the original matched-PySCF gates.
All six scoped pure-helper units pass. The executed generator and separate
analysis source hashes are retained in `pins/spice_reference_sensitivity.json`.

Largest measured absolute lane changes over all records and both geometries
(**measurements only; these are not acceptance bounds**):

| Variation | Energy (Ha) | Gradient (Ha/Bohr) | Dipole (e Bohr) | Raw Q (e Bohr²) |
| --- | ---: | ---: | ---: | ---: |
| SCF/screening tightness | 9.0949e-12 | 1.7290e-08 | 1.9202e-07 | 5.4285e-07 |
| Unpruned 75/302 → 99/590 | 1.6882e-05 | 1.3129e-04 | 2.3621e-05 | 7.3428e-05 |
| Unpruned 99/590 → 150/974 | 3.6519e-06 | 1.2667e-05 | 1.8042e-06 | 6.8097e-06 |
| Exact → universal DF-JK (99/590) | 2.6825e-05 | 2.5835e-05 | 1.6190e-04 | 6.5590e-04 |

The 99/590-to-150/974 gradient change still reaches 1.27e-5 Ha/Bohr.
Finite-grid tails, genuine auxiliary refinement and historical engine/model
contributions are not independently bounded by these observations. No SPICE
bounds are frozen. At that earlier checkpoint the ledger recorded one uncertainty-qualification
stop and zero execution-failure stops, plus a different next research algorithm using
nested auxiliary augmentation and historical partition/version panels.
The CPU harness/build/helper stage passes; full uncertainty qualification
remains pending. CUDA scope is none.

## Historical controls and nested augmentation (CPU continuation)

The separate `pin_spice_reference_settings.py` preserves the 196 earlier
solves and their source hashes. Its new artifact is
`pins/spice_reference_settings.json`. This is an offline harness stage, with
`cuda_scope=none`; it changes no native C++/CUDA code and needs no timing
harness. All computations use the independent installed PySCF oracle. No
Psi4 runner is required or invoked.

The source-matched controls copy Psi4 v1.4.1/v1.8.1 `cubature.cc`'s literal
Bragg-Slater and Treutler-eta tables and `RadialGrid::build_treutler(alpha=1)`
into `spice_historical_controls.py`, with LGPL-3.0 attribution. The table
values are checked against both tagged source files. `historical_partition`
retains `NuclearWeightMgr`'s radius-ratio adjustment and three Becke
polynomials. PySCF's recognized Treutler adjustment uses the same literal
radii in energy quadrature and its analytic moving-grid derivatives. The
strict `abs(weight)>cutoff` mask is applied consistently to energy and
moving-grid response; the cutoff-crossing remainder remains pending.

Historical-control settings are DF-JK/universal JKFIT, unpruned 75/302,
SCF energy/orbital-gradient 1e-11/1e-7 and screening 1e-12. The retained
stdout's fitting condition 1e-10, weights tolerance 1e-15, XC density
threshold 1e-13 and actual per-record libxc version stay in each record.
They are evidence of historical settings, not claims that identically named
thresholds have identical meanings in PySCF.

Sixteen independent paired panels separate exact J/K, PySCF versus
historical radial/partition controls, radial 75→150 at fixed angular 302,
angular 302→974 at fixed radial 75, joint 150/974, radial 200/974, SCF,
screening, weight filtering, libxc versions, metric decomposition and nested
auxiliary augmentation. Signed geometry–setting and radial–angular
interaction arrays are retained. A finite last increment is never a
certified tail bound.

The auxiliary series is a literal union of universal JKFIT with
PySCF-generated even-tempered shells at beta=3, followed by a union with
beta=sqrt(3). Every prior shell, including contracted shells, is retained;
requested and parsed hashes, full shell contents/counts and auxiliary AO
counts are recorded. This is a real nested span, unlike the old QZVPP name
alias. Every DF solve audits full and erf(0.3) metric spectra, numerical ranks
and actual retained factor rows. The explicit eigenvalue cutoffs are
absolute 1e-7 and 1e-10; the default-style Cholesky path may fall back to
1e-7 eigendecomposition. Neither is asserted equivalent to Psi4's printed
conditioning threshold. Gradients include PySCF's analytic auxiliary
response with the same selected decomposition/cutoff. Truncated-projector
response and fitting remainders remain pending. At each accepted density,
full J/K and erf K are compared with independent exact PySCF operators.

Historical libxc 5.1.5 and 6.2.2 are built directly from their tagged source,
using the public `xc_mgga_exc_vxc` API for functional 531; no polynomial is
re-derived. The same adapter calls installed 7.1.2 and is independently
checked against PySCF's C bridge at absolute 1e-12. Libraries are loaded with
local/deep binding to prevent cross-version symbol interposition. Only the
semilocal energy/first derivatives are used; PySCF supplies exact exchange,
with the actual library's CAM coefficients, and NLC stays disabled.

Both tagged Psi4 orbital and universal-JKFIT basis files are parsed and
compared to installed PySCF data for all twelve elements. Psi4's ECP parser
is adapted only for data representation; iodine's local/radial channels,
coefficients and 28-electron core are compared without refitting. Historical
`driver/procrouting/proc.py:run_scf_gradient` uses a five-point ECP gradient
stencil at delta=1e-4 Bohr. Displaced ECP matrices at three step sizes are
compared with PySCF's analytic `ECPscalar_ipnuc`/`ECPscalar_iprinv` assembly.
The engine and finite-difference remainder remain separate pending terms.

D3(BJ) energy and every gradient component are separately pinned from both
PySCF dispersion/simple-dftd3 and `dftd3-original` on both geometries for
every record. Gates remain 1e-8 Ha and 1e-7 Ha/Bohr, with explicit omegaB97M
parameters and ATM=false. SCF moments remain spin-summed, use effective ECP
charges and raw Cartesian Q at origin zero, without a half or traceless
conversion. Existing independent UKS translation controls are unchanged.

The componentwise budget certifies only the existing export half-ULP bound.
Geometry responses, grid/SCF, fitting, historical models and unmeasured
interactions retain null remainders and null total bounds. Historical
angular-grid orientation and its derivative, blocking/screening semantics,
infinite-grid tails and cross-engine implementation terms are still open.
Direct SPICE-minus-oracle values are recorded solely as observations outside
that budget. No native ATV errors enter this study.

A separate zero-SCF `pin_spice_historical_grid.py` audit checks every
75/302 parent grid against the literal historical partition and checks sampled
moving-weight derivatives at two displacements. Its checked-in artifact is
`pins/spice_historical_grid.json`; it measures implementation consistency and
does not certify an infinite-grid or historical angular-orientation bound.

Further historical DF source inspection identifies a concrete model gap.
Psi4 v1.4.1 `FittingMetric::form_eig_inverse` / `Matrix::power` uses a
**relative** eigenvalue cutoff, scaled by the largest absolute eigenvalue.
All fourteen stdout records identify `MemDFJK`; it delegates to
`DFHelper::prepare_AO_wK_core/compute_wK`, forming a full-Coulomb-metric
inverse/full three-center factor and an erf three-center factor, followed by
Hermitian symmetrization in `MemDFJK`. `DiskDFJK::initialize_wK_core` uses
the same factor pairing. Stock PySCF's `range_coulomb` uses an erf metric
and erf three-center factors. The new PySCF panels therefore isolate its
own fitting convergence; they do not claim to reproduce historical DF-wK.
The final artifact includes these source hashes and keeps this historical
model contribution null. Correcting a library version or matching a printed
threshold alone cannot close that gap.

The nested unions prove containment of the raw contracted-function spaces.
The effective eigentruncated metric subspaces are audited by rank and are
not assumed nested or variationally monotone. Their projector/conditioning
remainder stays pending even if the raw basis grows.

### Reproduce the continuation

Fetch the named tagged sources through the proxy into the oracle-source
cache before running; scripts do not fetch sources or build libraries. Build
historical libxc under the item's allowed build directory (the current CMake
needs the compatibility-policy flag for these older releases):

```bash
for version in 5.1.5 6.2.2; do
  cmake -S /root/data/dft-loop/oracle-src/libxc-$version \
    -B /root/data/dft-loop/build/spice-reference-settings/oracle-libxc-$version \
    -G Ninja -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DENABLE_FORTRAN=OFF -DDISABLE_FXC=ON \
    -DDISABLE_KXC=ON -DDISABLE_LXC=ON -DBUILD_TESTING=OFF
  cmake --build /root/data/dft-loop/build/spice-reference-settings/oracle-libxc-$version \
    --target xc -j 8
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_historical_grid.py \
  --output tools/pyscf_oracle/pins/spice_historical_grid.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_reference_settings.py \
  --pins tools/pyscf_oracle/pins/spice_reference_subset.json \
  --provenance tools/pyscf_oracle/pins/spice_reference_provenance.json \
  --output tools/pyscf_oracle/pins/spice_reference_settings.json --workers 4
OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/summarize_spice_reference_settings.py \
  --input tools/pyscf_oracle/pins/spice_reference_settings.json \
  --output tools/pyscf_oracle/pins/spice_reference_settings.json \
  --candidate /root/data/dft-loop/spice-reference-settings-candidate.json
```

The baseline candidate is regenerated with the original extractor command
above, using the complete checksum-qualified HDF5, and independently checked
with `qualify_spice_reference_subset.py --spice`. The retained subset,
provenance, qualification, sensitivity and UKS-control artifacts stay
byte-unchanged. Only a complete 14-record, 16-panel-pair study is published;
atomic per-record checkpoints support `--resume` with identical input,
generator, controls, installed-source and library hashes. Processes isolate
the scoped moving-weight mask. The final analyzer rejects interrupted solves,
changed geometries, lost auxiliary shells, changed metric controls and
unsupported certification. It records a separate analysis hash.

Nine exact new helper selections, without PySCF imports or solves:

```bash
PYTHONPATH=tools/pyscf_oracle OPENBLAS_NUM_THREADS=1 \
  /root/work/.x86_64/bin/python -B -m unittest \
  test_spice_reference_settings.SpiceReferenceSettings.test_historical_radial_integrates_known_moments \
  test_spice_reference_settings.SpiceReferenceSettings.test_historical_partition_size_permutation_and_translation \
  test_spice_reference_settings.SpiceReferenceSettings.test_nested_auxiliary_union_keeps_contractions_and_rejects_aliases \
  test_spice_reference_settings.SpiceReferenceSettings.test_historical_ecp_parser_preserves_local_and_radial_channels \
  test_spice_reference_settings.SpiceReferenceSettings.test_metric_audit_distinguishes_rank_from_cholesky_and_relative_condition \
  test_spice_reference_settings.SpiceReferenceSettings.test_weight_mask_keeps_signed_lanes_and_strict_cutoff \
  test_spice_reference_settings.SpiceReferenceSettings.test_signed_interactions_cannot_be_promoted_to_bounds \
  test_spice_reference_settings.SpiceReferenceSettings.test_pair_validation_rejects_partial_changed_geometry_and_unconverged_data \
  test_spice_reference_settings.SpiceReferenceSettings.test_inputs_reject_reordered_records_and_changed_observables
```

The six retained helper selections under CPU validation above are also
rerun after merging current integration. No new native test is warranted for
this Python-only harness; no full solve, timing or external engine is added
to CTest.


The continuation uses the requested CPU Release build (only the requested
`atomiverse` and `atv_tests` targets):

```bash
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S /mdata/lijichen/dft-loop/wt/spice-reference-settings \
  -B /root/data/dft-loop/build/spice-reference-settings -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF -DATV_BUILD_GPW=OFF \
  -DBLA_VENDOR=OpenBLAS
cmake --build /root/data/dft-loop/build/spice-reference-settings \
  --target atomiverse atv_tests -j 8
```

### Continuation validation and qualification status

The fresh independent baseline passes all fourteen original matched-PySCF
replay gates. Maximum absolute differences are 4.093e-12 Ha energy,
2.229e-13 Ha/Bohr gradient, 3.261e-12 e Bohr dipole and
1.603e-11 e Bohr² raw Q. The complete HDF5 MD5 and exact re-extraction of
all identities, geometries and four original observables pass. The retained
subset/provenance/qualification/sensitivity and independent UKS controls
remain byte-unchanged.

All 28 paired-geometry D3 comparisons pass both original gates: largest
energy disagreement is 4.275e-9 Ha (the original program prints to 1e-8 Ha),
and largest gradient disagreement is 1.140e-10 Ha/Bohr. The iodine ECP audit
at the historical 1e-4 Bohr step measures a maximum matrix-derivative
disagreement of 6.211e-11 for the five-point stencil and 4.190e-9 for the
three-point stencil. These compare displaced PySCF matrices with PySCF's
analytic derivatives; they do not certify a historical cross-engine error
or a total-gradient uncertainty bound.

The independent qualification still stops on unsupported componentwise
geometry/grid tails, conditioning/projector response, historical DF/angular
orientation/model terms and their interactions. This continuation records
qualification stop **3 = 2 prior + 1 here**, with **0 execution-failure
stops**, separately from the passing CPU harness stage. The ledger moves
this remaining gap behind other open gaps in the trailing three-stop tier.
A retry requires a different algorithm: historical mixed full/erf MemDFJK
fitting and analytic response with relative metric conditioning, plus
historical angular orientation and moving-orientation response. The expected
gain is actual historical-model alignment and isolation of projector/
orientation effects. Unsupported remainders and total bounds remain null;
no observed SPICE-minus-oracle or native error sets a tolerance.


All 14 records completed 16 paired panels: **448 converged SCF/gradient/moment
solves**, separate from the retained 196-solve study. The final analyzer
passed completeness, immutable record/geometry, auxiliary nesting, metric
controls, signed responses/budgets, baseline replay and dual-D3 checks.
Executed installed-source and library hashes also match the current oracle.
All historical orbital/auxiliary basis and iodine ECP parsed-data comparisons
pass for both source tags. The literal historical partition audit measures
2.8422e-14 maximum weight difference and 2.9005e-12 maximum sampled moving-weight
finite-difference difference; its remainder remains null.

Largest absolute **measured** lane changes across both geometries and all
records (these are neither uncertainty bounds nor native acceptance gates):

| Control comparison | Energy (Ha) | Gradient (Ha/Bohr) | Dipole (e Bohr) | Raw Q (e Bohr²) |
| --- | ---: | ---: | ---: | ---: |
| Historical versus installed radial/partition | 1.38914e-09 | 4.20379e-08 | 1.97261e-08 | 7.88676e-08 |
| 75→150 radial, angular 302 | 1.30365e-05 | 1.30919e-05 | 4.34620e-06 | 1.39348e-05 |
| 302→974 angular, radial 75 | 3.55887e-06 | 1.26390e-04 | 2.34776e-05 | 7.26948e-05 |
| 150→200 radial, angular 974 | 2.00772e-07 | 4.54519e-07 | 1.88399e-07 | 5.79297e-07 |
| Tighter SCF | 6.36646e-12 | 1.11803e-07 | 1.91182e-07 | 5.27623e-07 |
| libxc 6.2.2 versus 7.1.2 | 3.63798e-12 | 1.51555e-07 | 9.96927e-08 | 3.61645e-07 |
| Absolute metric cutoff 1e-7→1e-10 | 6.37974e-08 | 6.76495e-05 | 1.19874e-07 | 2.94112e-07 |
| Universal DF versus exact J/K | 2.68250e-05 | 2.58358e-05 | 1.61911e-04 | 6.55879e-04 |
| Universal+ETB3 versus exact J/K | 3.04412e-06 | 2.70770e-06 | 1.64098e-05 | 7.28544e-05 |
| Further ETB sqrt(3) union versus exact J/K | 3.09296e-06 | 4.05992e-06 | 1.36443e-05 | 5.83723e-05 |

The final radial increment is smaller, but has no independent infinite-grid
tail justification. Nested raw spaces improve many fitting measurements,
while the eigentruncated results are non-monotone. The metric-cutoff gradient
change reaches 6.77e-5 Ha/Bohr; standard auxiliary response alone does not
certify the moving truncated projector. These observations reinforce the
pending componentwise remainders rather than define a fitted tolerance.

Release targets `atomiverse atv_tests` and all **15 exact helper units** pass.
The item build tree is removed after the library/source hash audit; source
caches and independent run logs stay outside the worktree. No C++ or CUDA
implementation, registered native unit, benchmark or speed gate changed.
The CPU harness stage passes; SPICE uncertainty qualification remains pending.
