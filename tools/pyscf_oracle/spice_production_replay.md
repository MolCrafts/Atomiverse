# Fixed SPICE production replay (CPU harness stage)

The active reference is `pins/spice_production_replay.json`, bound to
`inputs/spice_production_replay.json`. It freezes all 14 original HDF5 records
in their original order, with unchanged float32-export geometry, atom order,
source observables and units. It uses PySCF 2.15.1/libxc 7.1.2 and no native
Atomiverse values. The retained level-3 pins, recovered-geometry studies and
448-solve historical-controls study remain separate historical evidence.

The operator's 2026-11-20 policy replaces the earlier uncertainty-qualification
requirement. Production requires fourteen solves per generator invocation and
componentwise numerical reporting; it requires no sensitivity sweep, uncertainty
bound or Psi4 runner. The four earlier uncertainty-qualification stops are
historical, resolved by that policy change; there are zero execution-failure
stops and zero new blocked stops in this stage.

The manifest contains literal spherical def2-TZVPPD orbital, iodine ECP and
explicit def2-universal-JKFIT auxiliary contents (J **and** K); historical
Treutler alpha=1 radial tables and Becke/Treutler partition radii; all 302
angular rows in their actual PySCF order; unpruned 75/302 quadrature;
`abs(w)>1e-15` for energy and analytic weight response; XC density threshold
1e-13; resolved AO/product screening (1e-15/1e-13), occupation threshold and
block dimensions; SCF energy/orbital-gradient thresholds 1e-11/1e-7, screening
1e-12, 200 cycles, fresh MINAO guess, CDIIS and all damping/history controls.
Grid and auxiliary-basis response are analytic and enabled. Full and erf
metric policies and actual ranks are frozen per record: full uses Cholesky;
erf uses the PySCF eigenvalue fallback at absolute cutoff 1e-7. This does not
claim equality to historical Psi4's relative fitting condition. Recovered
historical Psi4 controls are stored separately from the executed PySCF settings.

Sources are read and called directly: PySCF `dft/rks.py:get_veff`,
`grad/rks.py:get_vxc_full_response,grids_response_becke`,
`df/incore.py:cholesky_eri`, `df/df.py:DF.range_coulomb`,
`df/grad/rhf.py:get_jk,_gen_metric_solver`,
`df/grad/rks.py:get_veff,Gradients.extra_force`, `scf/hf.py` moments,
`dispersion/dftd3.py:DFTD3Dispersion.get_dispersion`, and libxc's public MGGA
interface (`lib/dft/libxc_itrf.c`, installed `xc.h`, `xc_funcs.h`). Historical
radial/radii provenance and source transplants are in
`spice_historical_controls.py`; their source hashes are retained through the
manifest's historical-study hash. Installed Python sources, shared libraries,
local numerical helpers and both original-D3 wrapper/binary are hash-locked.
No downloads occur during generation or validation.

NLC is disabled for `wb97m-v`. The omegaB97M D3(BJ) correction is added exactly
once to energy and gradient, with s6=1, s8=.3908, a1=.5660, a2=3.1280,
ATM=false. Each record retains PySCF and independent original-Grimme energies
and full gradients and passes 1e-8 Ha / 1e-7 Ha/Bohr dual-oracle gates.
Moments use the converged spin-summed SCF density and effective ionic ECP
charges at origin (0,0,0). Raw Q is saved before PySCF's half/traceless map:
`Q_PySCF_diagnostic=(3*Q_raw-I*trace(Q_raw))/2`. Psi4 v1.8.1
`psi4/src/psi4/libmints/oeprop.cc` uses the same default zero origin and raw
moments before its traceless print diagnostics.

Generate and replay offline (each command makes exactly fourteen SCF solves):

```bash
cd /mdata/lijichen/dft-loop/wt/spice-reference-settings
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_production_replay.py \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --manifest tools/pyscf_oracle/inputs/spice_production_replay.json \
  --output tools/pyscf_oracle/pins/spice_production_replay.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_production_replay.py \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --manifest tools/pyscf_oracle/inputs/spice_production_replay.json \
  --output /root/data/dft-loop/spice-production-replay-check.json
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/qualify_spice_reference_subset.py \
  --replay /root/data/dft-loop/spice-production-replay-check.json \
  --output tools/pyscf_oracle/pins/spice_production_report.json
```

The generator checks the full HDF5 MD5 and exact extraction of all fourteen
records before solving. Only finite, converged, complete validated results are
published atomically. A separate `.partial.json` always says `incomplete`;
there is no partial-run reuse. `--freeze-manifest` is an explicit setup-only
maintenance operation that records source versions/data and the retained
metric-rank observations; it does not solve or publish reference pins. A
changed manifest requires a reviewed regeneration and independent replay.

The qualifier's default CLI now runs this production reporter. Old level-3
commands require `--historical-level3`; its unchanged historical reproducibility
limits and pending historical budgets are never production acceptance criteria.
The reporter imports no PySCF and runs no external programs. Unit checks do
not solve, call PySCF, use network or read external files. No CMake targets,
native build, benchmark or CUDA job are needed for this Python-only harness.

## Native consumer format and gates

`report_spice_production_replay.py --native results.json --output report.json`
consumes this envelope (all fourteen records required):

```json
{
  "kind": "spice_native_results",
  "backend": "cpu",
  "status": "complete",
  "manifest_sha256": "canonical content hash of the frozen manifest",
  "settings_sha256": "canonical content hash of manifest.settings",
  "units": {
    "geometry": "angstrom", "energy": "eV", "force": "eV/angstrom",
    "dipole": "elementary_charge*angstrom",
    "raw_quadrupole": "elementary_charge*angstrom^2"
  },
  "moments": {
    "origin_bohr": [0.0, 0.0, 0.0],
    "quadrupole": "raw Cartesian, no half factor",
    "charges": "effective ECP ionic charges", "density": "spin summed"
  },
  "records": [{
    "source_group": "/c#n", "conformer_index": 0,
    "atomic_numbers": [6, 7, 1], "charge": 0, "spin": 0,
    "geometry": [[0,0,0], [0,0,1], [0,0,2]],
    "converged": true, "total_energy": -1,
    "forces": [[0,0,0], [0,0,0], [0,0,0]],
    "scf_dipole": [0,0,0],
    "scf_quadrupole_raw": [[0,0,0], [0,0,0], [0,0,0]]
  }]
}
```

The example shows shape only, with placeholder geometry/numbers; it is not an
acceptance record. `backend` also accepts `cuda`. Each unit can independently
use the corresponding atomic unit listed in the manifest. Factors are pinned
from Atomiverse `core/units.h`: 1 Angstrom=1.8897261245650618 Bohr,
1 Ha=27.211386245988 eV. Geometry is checked after normalization within 2e-14
Bohr to permit public-unit round trips. Native forces are compared with
**negative** PySCF gradients. Therefore a signed force residual is the negative
of the corresponding signed nuclear-gradient residual.

Every record must pass absolute energy <=1e-6 Ha, maximum force component
<=1e-5 Ha/Bohr, dipole components <=1e-5 e Bohr and raw quadrupole components
<=1e-4 e Bohr². Equality passes; the immediately larger representable value
fails. Signed arrays and maximum component errors are reported separately for
native-minus-PySCF, PySCF-minus-HDF5 and native-minus-HDF5. HDF5 residuals
are measurements and have no acceptance gate. Missing native results produce
`native_acceptance: incomplete`, even when independent oracle replay passes.
Missing/reordered/duplicate identities, geometry/settings changes, malformed
shapes/units, nonfinite numbers and nonconvergence are rejected.

## Executed CPU validation (2026-11-20)

The earlier runs below retain their original measurements. The final
simplification recheck at the end of this file describes the current pins.

Forward-merged `loop/dft` at `4bb487566` into the retained branch, committing
the merge as `72db64f0c`; preserved both landed behavior and historical evidence.
The fifteen retained helper checks passed after conflict resolution. No native
source, build target or CTest registration changed.

Both fresh production invocations completed all fourteen converged solves
(28 total), with complete HDF5 checksums and exact re-extraction passing in
each invocation. Independent replay maximum component errors:

| Quantity | Replay minus reference, max absolute | Gate |
| --- | ---: | ---: |
| Energy (Ha) | 3.6379788e-12 | 1e-6 |
| Force / gradient (Ha/Bohr) | 6.7972625e-8 | 1e-5 |
| Dipole (e Bohr) | 8.3666407e-13 | 1e-5 |
| Raw Q (e Bohr²) | 2.9558578e-12 | 1e-4 |

The checked-in `pins/spice_production_report.json` contains every signed
component and the numerical maxima. Its independent PySCF-minus-HDF5 maxima
are 1.60568849e-4 Ha, 2.28813711e-4 Ha/Bohr, 1.91127740e-4 e Bohr and
1.62065127e-3 e Bohr². These are cross-engine residuals, not native errors or
gates. Dual-D3 maximum energy/gradient disagreements in the reference are
4.27418e-9 Ha / 1.14042e-10 Ha/Bohr; both independent D3 gates pass.
Full/erf actual ranks in record order are (170/107, 170/107, 280/144,
280/149, 280/144, 280/144, 333/161, 333/163, 282/146, 282/146,
418/161, 418/161, 372/170, 372/172).

Exactly nine production helper units and sixteen retained units pass (25 total):

```bash
cd /mdata/lijichen/dft-loop/wt/spice-reference-settings/tools/pyscf_oracle
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B -m unittest -v \
  test_spice_production.SpiceProduction \
  test_spice_reference_settings.SpiceReferenceSettings \
  test_spice_reference_sensitivity.SpiceReferenceSensitivity \
  test_spice_reference_subset.SpiceReferenceSubset.test_recovered_numerical_settings_and_separate_rounding_lanes \
  test_spice_reference_subset.SpiceReferenceSubset.test_qualification_rejects_changed_source_provenance_and_scf \
  test_spice_reference_subset.SpiceReferenceSubset.test_raw_quadrupole_spin_translation_and_effective_charges
```

Checks cover all four inclusive thresholds and their immediately-above
neighbors, force sign, public-unit round trips, raw moments/origin, record
order/count/uniqueness, changed geometry/settings/basis/grid, malformed shapes
and units, nonfinite numbers, convergence, metric methods/ranks, double
addition of dispersion, independent D3 rejection and atomic publication.
Preliminary helper command errors in working-directory/class selection were
corrected; the final scopes above pass. Neither oracle invocation failed.

The default production and explicit historical qualifier CLIs also pass;
repeating the numerical report on the same inputs reproduces it byte for
byte. Original fixtures/studies/control pins remain byte-unchanged. No native
build tree was created or needs cleanup. Zero CUDA calls. This completes the
CPU **harness** stage; missing native results remain `incomplete`. Native
CPU/CUDA production acceptance belongs to the later acceptance item.

The simplification recheck shares the energy-grid filter, analytic
grid/auxiliary gradient and SCF-observable assembly between the historical
study and production replay. Fitting and dual-D3 helpers now live with the
shared numerical controls, removing the production generator's dependency
on the historical study driver. Unused source-root plumbing, repeated shape
validation and the temporary erf-metric key rename are removed. Both public
reporting CLIs and CPU/CUDA consumer formats are preserved.

Only local source fingerprints change in the manifest; all numerical settings,
basis data, source records and gates are identical. The production reference
and independent replay are freshly regenerated (28 converged solves), rather
than relabelling earlier outputs. The table above reports this recheck.
Maximum changes from the pre-simplification reference are 5.003e-12 Ha,
5.124e-8 Ha/Bohr, 1.715e-12 e Bohr and 5.742e-12 e Bohr², within the same
gates. Historical fixtures/studies/control pins retain their original bytes
and source hashes at `907093bb0`.

All 25 requested units, the HDF5 checksum, exact independent source audit and
both production reporters pass. Their reports compare byte for byte. The
grid-filter unit also checks that signed retained weights keep their matching
coordinates and invalidate the old AO mask. Commands and logs are under
`/root/data/dft-loop/verification/spice-reference-settings-cpu-907093bb0-20261120/`;
`commands.txt` records the working directories and exact requested CPU scope.
No native build tree or CUDA call; zero new blocked stops. Native production
acceptance remains explicitly incomplete.


## CPU forward-integration recheck

On 2026-11-20, current `loop/dft` at `d9ac4cfe6` is merged forward into
retained `6745e0190`. The ledger conflict is reconciled explicitly: the current
queue and both sides' historical done/blocked records are retained. The landed
level-3 grid benchmark and all settings-specific numerical source, manifest,
pins, historical studies and original fixture fields are unchanged. This
resolves the **1 historical integration-conflict stop**. The **4 historical
uncertainty stops** remain resolved by operator policy; **0 execution-failure,
0 active and 0 new blocked stops**. Upstream integration remains separate.

All 25 exact pure-helper selections in the command above pass (0.240 s).
The explicit `--historical-level3` qualifier also passes against the retained
level-3 fixture. Neither command imports PySCF or performs a solve. The
setup-only manifest audit reproduces every field exactly against installed
sources/data, including source/library fingerprints, literal basis/ECP,
angular rows, metric policies and all 14 original HDF5 extractions.

One fresh independent production invocation completes exactly 14 converged
SCF/analytic-gradient/moment solves. Before solving it passes the complete
HDF5 MD5, exact extraction and frozen source/execution checks. SCF cycles in
record order are `[14,13,14,16,15,14,17,18,14,16,14,15,18,19]`; no partial
artifact remains. Both D3 programs agree within 4.2741759e-9 Ha and
1.1404223e-10 Ha/Bohr. Reference and manifest fingerprints do not change.

| Quantity | Fresh replay minus checked-in PySCF, max absolute | Gate |
| --- | ---: | ---: |
| Energy (Ha) | 1.8189894035458565e-12 | 1e-6 |
| Force (Ha/Bohr) | 5.187634499748128e-8 | 1e-5 |
| Dipole (e Bohr) | 2.0463630789890885e-12 | 1e-5 |
| Raw Q (e Bohr²) | 4.206412995699793e-12 | 1e-4 |

PySCF-minus-HDF5 diagnostic maxima remain 1.6056884931003879e-4 Ha,
2.2881371066426834e-4 Ha/Bohr, 1.9112774000973332e-4 e Bohr and
1.6206512653980099e-3 e Bohr². They are not gates. Both production reporting
entry points produce identical report bytes. Reference-only reporting keeps
both absent replay and native results `incomplete`; the fresh report has
`oracle_replay=passed`, `native_acceptance=incomplete`. No native CPU/CUDA
production acceptance is inferred.

Commands, from the worktree root (outside CTest):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_production_replay.py \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --manifest tools/pyscf_oracle/inputs/spice_production_replay.json \
  --output /root/data/dft-loop/spice-reference-settings-candidate.json
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/report_spice_production_replay.py \
  --manifest tools/pyscf_oracle/inputs/spice_production_replay.json \
  --reference tools/pyscf_oracle/pins/spice_production_replay.json \
  --replay /root/data/dft-loop/spice-reference-settings-candidate.json \
  --output /root/data/dft-loop/spice-reference-settings-report.json
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/qualify_spice_reference_subset.py \
  --manifest tools/pyscf_oracle/inputs/spice_production_replay.json \
  --reference tools/pyscf_oracle/pins/spice_production_replay.json \
  --replay /root/data/dft-loop/spice-reference-settings-candidate.json \
  --output /root/data/dft-loop/verification/spice-reference-settings-forward-20261120/qualifier-report.json
cmp /root/data/dft-loop/spice-reference-settings-report.json \
  /root/data/dft-loop/verification/spice-reference-settings-forward-20261120/qualifier-report.json
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/qualify_spice_reference_subset.py \
  --historical-level3 --candidate tools/pyscf_oracle/pins/spice_reference_subset.json \
  --output /root/data/dft-loop/verification/spice-reference-settings-forward-20261120/historical-level3-report.json
```

Full commands, audit/helper/replay/CLI logs and archived fresh candidate/report
are under `/root/data/dft-loop/verification/spice-reference-settings-forward-20261120/`.
Fresh candidate SHA256:
`929205c36a7e3f9156dfc8b2529b6eb5f3d7cf2cdaeb3ce0e3d11a56208b6d54`;
report SHA256:
`49c9dbc146f50524875eb78a435f67f3d72f4999c294407df24aa08cd747c4f5`.
This Python-only harness touches no native targets and requires no native
build, benchmark or CUDA execution. No build tree was created; CUDA calls=0.

## Final simplification recheck (from `60ec6c414`)

Repeated checkpoint/analyzer serialization now uses the existing atomic JSON
publisher; sensitivity hashing uses the existing file-hash helper. The settings
driver no longer loads a redundant aggregate record list when resuming its
per-record checkpoints. Production attaches the audited DF object directly
through PySCF's `density_fit(with_df=...)`, eliminating the discarded default
DF object. CLI dispatch is at the qualifier entry point, and the unused
validator return is removed. The reporter parses and hashes each input from
one byte snapshot. Its explicit-native failure guard, both reporting entries,
CPU/CUDA consumer formats and all numerical gates are preserved.

Only three local helper hashes change in the production manifest; every
physical setting, literal basis/ECP/grid datum, source record and oracle
library identity is unchanged. The reference and independent replay are
freshly generated (28 converged solves), with full checksum/extraction and
dual-D3 checks in both invocations. Earlier study/control artifacts keep their
original hashes and numbers; they are not relabelled or regenerated.

All requested CPU commands pass: 25 exact helper checks (0.222 s), the fresh
14-record replay, HDF5 `md5sum -c`, byte-identical setup manifest, explicit
historical qualifier, reference-only report, both production reports, their
byte comparison and the supplied independent `audit_reports.py`. The audit
recomputes every signed component and maximum directly from the reference,
fresh replay and HDF5 numbers. Reference-only replay/native statuses remain
`incomplete`; the production replay is `passed` with native acceptance
`incomplete`.

| Quantity | Fresh replay minus regenerated reference, max absolute | Gate |
| --- | ---: | ---: |
| Energy (Ha) | 1.3642420526593924e-12 | 1e-6 |
| Force (Ha/Bohr) | 8.13471672245214e-8 | 1e-5 |
| Dipole (e Bohr) | 1.4352963262354024e-12 | 1e-5 |
| Raw Q (e Bohr²) | 1.8758328224066645e-12 | 1e-4 |

The regenerated reference also passes the unchanged gates against the previous
reference: maxima 1.819e-12 Ha, 4.495e-8 Ha/Bohr, 1.571e-12 e Bohr and
7.561e-12 e Bohr². Independent D3 discrepancies remain <=4.27418e-9 Ha /
1.14043e-10 Ha/Bohr. PySCF-minus-HDF5 diagnostic maxima are
1.605688490826651e-4 Ha, 2.2881450936226497e-4 Ha/Bohr,
1.911277402655287e-4 e Bohr and 1.6206512657390704e-3 e Bohr²;
these are reported without gates.

Evidence directory:
`/root/data/dft-loop/verification/spice-reference-settings-cpu-60ec6c414-verify/`.
It contains `helpers.log`, both generation logs, the manifest audit, all four
reports, `audit-summary.json`, the unchanged supplied audit script and the
pre-simplification pins plus `before-after-summary.json`. Fresh replay SHA256:
`2be7a6556f11f6f1f23334f6a03f2139ed5f7dc6b20a85c31a42db23699c3e70`;
both production report SHA256:
`948e576c7355bf722c5a7032f9f9296f85097e8cfa21645113ef48c82a82472b`.
No native source/target/test or benchmark changed; no build tree or CUDA call.
The CPU harness recheck passes. Full native CPU/CUDA acceptance remains
incomplete. Stops: 4 historical uncertainty stops and 1 historical integration
stop remain resolved; 0 execution failures and 0 active/new blocked stops.
