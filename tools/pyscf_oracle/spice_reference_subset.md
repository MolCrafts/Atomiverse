# SPICE 2.0.1 molecular reference subset

`inputs/spice_reference_subset.json` fixes seven original HDF5 records and
conformers 0 and 1 of each. The checked-in `pins/spice_reference_subset.json`
is usable without HDF5, PySCF or a network connection. No production CPU or
CUDA code changes are needed for this fixture item.

Selection uses explicit formal charges in mapped SMILES, rather than parity
of nuclear charge. The records are connected, neutral, closed-shell systems
with three atoms each; their union covers H/B/C/N/O/F/Si/P/S/Cl/Br/I. Li/Na/K
ionic and disconnected systems are excluded and remain uncovered. Iodine uses
the 28-electron def2 ECP; Br is all-electron. Each pin records the actual
basis/ECP maps, electron and AO counts, convergence status and cycle count.
This compact chemical envelope does not establish broad production accuracy.

Source MD5: `bfba2224b6540e1390a579569b475510`. Both `md5sum -c` and
the generator's independent digest check are required. The generator rejects
unexpected source shapes, dtypes, units, charges, SMILES or conformer indices.
It keeps source group, subset, mapped SMILES, atom order, geometry, original
values and dtypes. Coordinates are never recentered or rotated.

The source observables are total energy, total nuclear gradient, SCF dipole
and **raw Cartesian SCF quadrupole**, in Ha, Ha/Bohr, e Bohr and e Bohr^2.
Forces in the separate PySCF block are negative total gradients. SPICE geometry,
gradient and moments are float32; energy is float64. JSON numbers preserve the
promoted float32 values exactly. Production acceptance uses the original exported geometry and the fixed
[PySCF replay](spice_production_replay.md). Differences to HDF5 are reported
without gating or requiring an additional uncertainty bound; quantization
controls below remain historical evidence.

## Oracle provenance

Read from the installed PySCF 2.15.1 source tree:

- `scf/hf.py`: `dip_moment`, `quad_moment`, common origin and density contraction.
- `dft/rks.py`: `get_veff`, `do_nlc`; `grad/rks.py`: full grid response.
- `scf/dispersion.py`, `grad/dispersion.py`: wb97m/D3BJ mapping and ATM handling.
- `dispersion/dftd3.py`: `DFTD3Dispersion.get_dispersion(grad=True)`.
- `lib/deps/include/xc_funcs.h`: `XC_HYB_MGGA_XC_WB97M_V = 531`.

The offline oracle calls those algorithms directly. It uses spherical
`def2-tzvppd`, `wb97m-v`, NLC disabled, and a separately evaluated two-body
D3(BJ) correction, named `wb97m` (s6=1, s8=0.3908, a1=0.5660, a2=3.1280),
ATM disabled. Dispersion is added exactly once to energy and gradient and
does not affect the SCF density or moments. Explicit level-3 Treutler/Ahlrichs,
NWChem-pruned, original-Becke grid settings and SCF tolerances are in the
manifest. Analytic gradients include the moving-grid response.

Raw quadrupoles contract `int1e_rr` with the converged density and add nuclear
contributions at origin (0,0,0), before PySCF's one-half/traceless transform.
`scf_quadrupole_traceless_diagnostic` is separately named and cannot be used
as the SPICE reference. Effective nuclear charges are used with the ECP.

`pins/spice_reference_provenance.json` recovers all 14 records from
QCArchive by exact float32 geometry and exact float64 energy. Each has one
match; neither archive iteration order nor the numeric HDF5 group name is
used as a record ID. It retains full-precision molecules, record/molecule IDs,
specifications, compute history and complete stdout with its digest.
Twelve records used Psi4 1.4.1; the bromine pair used 1.8.1. QCEngine versions
are retained per record. All stdout logs report density fitting, spherical
basis functions, an unpruned 75-radial/302-spherical Treutler grid, and the
original D3(BJ) parameters. Iodine logs explicitly report 28 ECP core electrons.
Molecules retain fix_com/fix_orientation; these are historical record settings,
not inferred from today's submission defaults.

These recovered settings do not alter the separately configured PySCF panel.
Native full-SCF acceptance and independent matched-settings SPICE numerical
bounds remain pending. The fresh HDF5 checksum prerequisite passed on
2026-11-19. All 14 PySCF solves were rerun: original SPICE fields are unchanged;
maximum changes from the prior PySCF pins were 3.19e-12 Ha energy,
1.73e-13 Ha/Bohr gradient, 1.82e-12 dipole and 1.01e-11 raw quadrupole a.u.
Two independent eight-thread generations agree within 2.73e-12 Ha energy,
1.82e-13 Ha/Bohr gradient, 2.40e-12 dipole and 7.57e-12 raw quadrupole a.u.;
they are numerically reproducible, not byte-identical floating-point SCF output.

## Reproduce

Run offline, outside CTest, from the worktree:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_reference_subset.py \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --manifest tools/pyscf_oracle/inputs/spice_reference_subset.json \
  --output /root/data/dft-loop/spice-reference-subset-candidate.json
```

The output embeds manifest and generator SHA256 hashes. Partial output has a
`.partial.json` suffix; only completion of all 14 solves publishes the final
fixture. Tests never invoke PySCF. Scoped tool units exercise extraction,
malformed-input rejection, charge parsing, and physical conventions in pins:

```bash
cd tools/pyscf_oracle
/root/work/.x86_64/bin/python -B -m unittest \
  test_spice_reference_subset.SpiceReferenceSubset.test_mapped_formal_charges \
  test_spice_reference_subset.SpiceReferenceSubset.test_extract_preserves_order_precision_and_gradient_sign \
  test_spice_reference_subset.SpiceReferenceSubset.test_raw_quadrupole_spin_translation_and_effective_charges \
  test_spice_reference_subset.SpiceReferenceSubset.test_provenance_matches_export_precision_not_entry_index \
  test_spice_reference_subset.SpiceReferenceSubset.test_output_rounding_bounds_are_half_ulp \
  test_spice_reference_subset.SpiceReferenceSubset.test_checked_in_fixture_physical_conventions
```

Full-method native comparisons belong in scientific benchmark evidence,
never in registered unit tests. CUDA must consume this same fixture; no CUDA
validation is claimed by this CPU reference-data step.

## Qualification controls (2026-11-19)

The raw-moment contraction now has an isolated unit control using independent
point-electron integrals, unequal alpha/beta populations and an iodine effective
ionic charge of 25. It checks both the charged dipole translation law and
Q′ = Q + a μᵀ + μ aᵀ + q a aᵀ, with a nonzero raw trace. This isolated algebraic control includes ECP effective charges.
The separate offline `pin_spice_moment_controls.py` also independently converges
neutral-water and water-cation UKS calculations before and after translation,
with the same basis, XC, grid and D3 settings. Its pins are in
`pins/spice_moment_controls.json`; energy/gradient invariance and both moment
translation laws pass (largest residual 3.12e-13 a.u.). The cation has unequal
alpha/beta populations. PySCF's own traceless moment implementation independently
checks the helper's spin-summed raw contraction. An exploratory hydroxyl control
failed ordinary SCF and PySCF `soscf/newton_ah.py` Newton refinement at 200 cycles; that unqualified
attempt is retained explicitly in the control provenance and is not passed. The helper follows installed PySCF 2.15.1 `scf/hf.py:quad_moment`,
including spin summation, stopping before the traceless transform.

The HDF5 itself contains no record IDs or engine provenance. The offline
`recover_spice_reference_provenance.py` follows the dataset/group mapping in
openmm/spice-dataset `downloader/downloader.py`, then matches geometry and
energy at their export precision. It rejects publication if any source record
has no match, and retains all matches rather than selecting an ambiguous one.
It records the actual full-precision minus float32 geometry displacement and
separate conservative nearest-rounding half-ULP output bounds. At a power of
two the larger adjacent spacing is used. Those output bounds are **not** total
SPICE acceptance tolerances: converged independent geometry response,
grid-convergence and cross-engine calculations remain pending. No bound is
inferred from ATV outputs. Matched PySCF gates remain energy 1e-6 Ha,
gradient 3e-6 Ha/Bohr, dipole and raw quadrupole 1e-5 a.u.

Recover independently of PySCF (requires qcportal and numpy, network access;
never run by CTest):

```bash
python -B tools/pyscf_oracle/recover_spice_reference_provenance.py \
  --pins tools/pyscf_oracle/pins/spice_reference_subset.json \
  --output tools/pyscf_oracle/pins/spice_reference_provenance.json
```

Versioned source inspection used Psi4 v1.4.1 and v1.8.1 `read_options.cc`
(grid defaults), `libmints/oeprop.cc` (zero origin, alpha+beta contraction)
and `libmints/multipoles.cc` (raw Cartesian moments). The matching stdout
establishes the actual grid and DF algorithm, overriding any defaults that
could have been changed by the driver. Psi4 v1.4.1 `empirical_dispersion.py`
passes the named D3BJ level and parameters to QCEngine's dftd3 engine;
QCEngine Psi4 and dftd3 harnesses at v0.20.1, v0.22.0 and v0.27.0 were inspected.
The dftd3 harness enables `-abc` only for the distinct `atmgr` level, not D3BJ.
Sources were fetched into `/root/data/dft-loop/oracle-src/psi4-v*/`.

Reproduce the independent UKS controls outside CTest:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_moment_controls.py \
  --output tools/pyscf_oracle/pins/spice_moment_controls.json
```

Eight named tool units pass without PySCF imports. The scoped Release
`atomiverse atv_tests` build passes. CUDA scope is none for this fixture item.
Independent SPICE geometry-response, grid/SCF sensitivity and residual
cross-engine settings bounds remain pending. They do not require a Psi4
runner: the stored HDF5 observables are the SPICE reference. No SPICE
numerical acceptance is claimed from source inspection or measured maxima alone.

Recovered archive identities (conformer order 0, 1):

| Group | Record IDs | Molecule IDs |
| --- | --- | --- |
| /c#n | 94481353, 94481148 | 87536271, 87536272 |
| /134973820 | 106007550, 106007562 | 99107118, 99107119 |
| /134976653 | 106007638, 106007482 | 99107218, 99107219 |
| /135099414 | 102274519, 102274356 | 95547131, 95547132 |
| /134987421 | 119064389, 119064435 | 105533067, 105533128 |
| /135097142 | 119126801, 119126788 | 105594382, 105594453 |
| /135100620 | 98089142, 98089311 | 91521206, 91521207 |

## Direct stored-observable qualification

`qualify_spice_reference_subset.py` checks the separately regenerated candidate
against the retained pins and archive provenance without importing PySCF.
It requires identical source fields and settings, record order, exact float32
geometry and float64 energy identity (the latter independently parsed from
retained stdout), stdout digests, working-frame geometry in both SCF/gradient
printouts, geometry displacements and output half-ULP bounds. Optional
`--spice` also checksum-locks and exactly re-extracts every source field.
Working-frame coordinates agree with archive coordinates to the printed
12-decimal precision; element names in Psi4 stdout are case-normalized only.
The report records actual grid, density fitting, spherical basis, version and
D3 parameters per record. ATM=false is established by the retained QCEngine
source review above; stdout alone does not explicitly report it.

All four original SPICE observables are compared directly with the independently
regenerated PySCF values. The reported maxima are measurements, not tolerances.
The existing quantity-specific matched-PySCF limits apply only to SCF replay.
SPICE bounds remain null/pending until geometry-response and grid/SCF sensitivity
studies separate those contributions from the independent cross-engine baseline.
In particular the recovered unpruned 75/302 Treutler nuclear grid and DF-JK
calculation differ from the exact-JK pruned level-3 original-Becke PySCF panel;
engine/libxc versions also differ. Neither output quantization nor coordinate
displacement alone bounds the resulting observable error. No native ATV errors
were used to select or relax a bound. Existing traceless schema semantics are
unchanged; this fixture explicitly names its raw Cartesian observable.

```bash
/root/work/.x86_64/bin/python -B tools/pyscf_oracle/qualify_spice_reference_subset.py --historical-level3 \
  --candidate /root/data/dft-loop/spice-reference-subset-candidate.json \
  --spice /root/data/spice/SPICE-2.0.1.hdf5 \
  --output tools/pyscf_oracle/pins/spice_reference_qualification.json
```

The two additional named units are
`test_spice_reference_subset.SpiceReferenceSubset.test_independent_uks_control_translation`
and
`test_spice_reference_subset.SpiceReferenceSubset.test_qualification_rejects_changed_source_provenance_and_scf`.
They exercise retained independently converged controls and comparison rejection
paths, without running SCF, accessing the archive or importing PySCF. The
hydroxyl nonconvergence evidence is preserved. CPU data-stage qualification
and later native CPU/CUDA full-method acceptance are separate outcomes.

Historical candidate replay (2026-11-19, in the preceding revision of
`pins/spice_reference_qualification.json`): maximum replay changes are
5.912e-12 Ha, 2.097e-13 Ha/Bohr, 3.418e-12 e Bohr and 1.939e-11 e Bohr^2.
Exact HDF5 re-extraction passes for all 14 records. Direct PySCF–SPICE maxima
are 1.33346e-4 Ha, 2.20091e-4 Ha/Bohr, 1.69683e-4 e Bohr and
1.43164e-3 e Bohr^2. These are independent baseline measurements only.
The retained fixture stays unchanged because numerical reproduction passed;
the separate candidate and report identify the fresh generation by SHA256.

The CPU settings study is documented in
[spice_reference_settings.md](spice_reference_settings.md). It adds independent
paired-geometry SCF/grid/DF sensitivity measurements, full component arrays,
explicit pending auxiliary refinement and historical numerical-setting recovery.
It does not freeze SPICE tolerances from observed cross-engine residuals.
