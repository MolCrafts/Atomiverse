# SPICE JKFIT raw data

This data item extends `basis_data::def2_jkfit()` from 13 to 16 elements,
adding B, Br and I without changing any existing numerical row. It transplants
PySCF 2.15.1 `gto/basis/def2-universal-jkfit.dat` (Apache-2.0;
Basis Set Exchange v0.8.12, data version 1 from Turbomole 7.3), SHA256
`8970edf068a6010954535eb2b1ee978900dbea989b20e305c730dabb0298de5a`.
The complete source is retained under `sources/` with PySCF LICENSE/NOTICE.

Both generation and the independent oracle call
`gto.basis.load('def2-universal-jkfit', element, optimize=False)`.
The oracle never imports `tools/gen_basis_data.py`. No shell merging,
normalization, coefficient replacement or angular-momentum truncation is
permitted. B has 25 shells (10s8p5d1f1g), Br 60 (17s13p12d9f6g3h), and
I 46 (11s10p10d7f5g3h). B's g coefficient is 0.7192560004.
Availability of h data does not qualify the current integral engines for h.

PySCF's `parse_nwchem.{search_seg,load,_parse}` preserves this source's
within-l shell/primitive order with optimization disabled; its zero removal
does not remove any of these rows. Normalization belongs to
`gto/mole.py::{gto_norm,make_bas_env}` when constructing a Mole, not the raw
table. The source snapshot, JSON rows and flat C++ pins are checked in.
Exact compiled-table comparisons cover every shell and primitive of all 16
elements, including all 12 acceptance elements and all 13 legacy rows.

`inputs/spice_jkfit_basis.json` freezes subsequent fitting inputs, not fitted
matrix outputs: exact Bohr geometries, explicit raw orbital/auxiliary/ECP
maps, PySCF spherical AO/shell order, full Coulomb and erf omega=0.3 Bohr^-1,
and the `int3c2e`, `int2c2e` and first-derivative lane conventions from
`df/{addons,incore}.py` and `df/grad/rhf.py`. It uses conformer 0 of each of
the seven checked-in SPICE subset molecules, covering the 12 elements.
Generating it reads only the checked-in subset pins, never the external HDF5.
Fitting matrices, analytic fitting gradients, SCF, CUDA and full SPICE
observable acceptance belong to later items. This CPU stage is kind `data`
and requires no timing harness. Later CUDA work retains its required speed gate.

Regenerate offline with one thread:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B \
  tools/pyscf_oracle/pin_spice_jkfit_basis.py \
  --output tools/pyscf_oracle/pins/spice_jkfit_basis.json \
  --inputs-output tools/pyscf_oracle/inputs/spice_jkfit_basis.json
/root/work/.x86_64/bin/python -B tools/gen_basis_data.py def2-universal-jkfit \
  > include/atomiverse/cpu/scf/basis_data/def2_jkfit.h
```

The table's generated numeric initializer disables clang-format so subsequent
repository formatting and generator `--check` agree byte for byte. Offline
tool checks run explicitly, never through CMake/CTest; table units use only
compiled pins.

## Validation record (2026-11-20)

- Source snapshot hash matches the installed PySCF source. All 16 supported
  elements have exact raw-row pins: 533 shells and 635 primitive rows.
- All 13 legacy rows retain every numeric token and shell order from the
  item base `9c98e6986004` (only whitespace changes there).
- Six offline tool units pass with site packages disabled (`python -I -S`),
  checking source rows, C++ pin encoding, source/script/input hashes,
  geometries, maps, shell/AO order and derivative/operator lanes.
- Two complete independent oracle regeneration / table regeneration /
  clang-format 18.1.8 cycles are byte-identical for all four artifacts.
  Generator `--check` passes after each formatting cycle.
- CPU Release/OpenBLAS configuration and both `atomiverse` / `atv_tests`
  targets passed. All four scoped table units passed, with exact equality
  for every exponent/coefficient and shell order. No integral kernel or
  CMake file changed. The created build tree was removed after validation.

CPU reproduction (from this worktree):

```bash
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S . -B /root/data/dft-loop/build/spice-jkfit-basis -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF -DATV_BUILD_GPW=OFF \
  -DBLA_VENDOR=OpenBLAS
cmake --build /root/data/dft-loop/build/spice-jkfit-basis \
  --target atomiverse atv_tests -j 16
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ctest \
  --test-dir /root/data/dft-loop/build/spice-jkfit-basis \
  --output-on-failure --no-tests=error \
  -R '^Def2JKFITTable\.(SpiceAcceptanceRawRows|SpiceLegacyRawRows|SpiceBBrIShellCountsAndCoefficients|SpiceCoverageAndUnsupportedRows)$'
/root/work/.x86_64/bin/python -I -S -B \
  tools/pyscf_oracle/test_spice_jkfit_basis.py -v
```

Logs are retained outside the removed build tree at
`/root/data/dft-loop/spice-jkfit-basis-{configure,build,ctest,offline-tests,regeneration}.log`.
Validated binary hashes (also retained in `spice-jkfit-basis-binaries.sha256`):

| Binary | SHA256 |
| --- | --- |
| `libatomiverse.a` | `29b8433d4761a19466ba72c2dbc05977027bdd2046cfc3136bc728ceba7d473b` |
| `tests/atv_tests` | `e10c3f53de80e645be8b14d2cad82a980de38ca5e55d17dd6603cef6deaa25a4` |

Original reproducibility hashes after the two cycles:

| Artifact | SHA256 |
| --- | --- |
| Table header | `28d240a33652e378d0abf7b3fa242dd253de2756449110b46e7f1960fd963243` |
| Raw-row JSON | `8c0de9c937fdedb785e239b7f170b8a3704f75da3488806ae65bbecced79327d` |
| Flat C++ pins | `0bf0f65a3c46eed742d5178d63d21ddcc2cc9d5bbfecf9692bb82f5b5c8276f4` |
| Fitting inputs | `23b346b5d90af19b903e1f092e9bfc7cb4b2b859a5857c785d89fb8a1b9dd2a2` |

## Simplification follow-up (2026-11-20)

The compiled row checker now lives beside its two unit-test consumers and
uses direct GTest assertions, retaining exact comparisons for every shell
and primitive. This removes the separate exception-based checker header and
its table parameter. The new-element test checks signed coefficients during
its shell-count traversal. The oracle imports its own PySCF modules and uses
the existing AO-offset array directly, removing module parameters and a
redundant NumPy conversion.

Production table values, source snapshots, frozen fitting inputs and flat
C++ pins are unchanged. Regenerated raw-row JSON changes only its generator
hash; its current SHA256 is
`1b168288932bf1b71feaf6e33d30ecfbe352e490f857e85e309ae90ffdda0b77`.

The prescribed CPU recheck passes: clean Release/OpenBLAS configure and both
targets, six offline tool units, oracle regeneration, table `--check`, the
external artifact verifier and all four scoped native units. All 533 shells /
635 primitive rows match exactly, with the 13 legacy elements unchanged.
Recheck artifacts, CMake cache, Ninja log and binary hashes are retained in
`/root/data/dft-loop/verify-spice-jkfit-basis-cpu-20261120/`.
The library hash above is unchanged; the simplified test executable SHA256 is
`267507e327d6c1fb7dea3c9b2b6115c2ec872cf826e5da9f3d8358e4d7701681`.

Ledger: kind `data`; stops **0**, blocking cause **none**; CPU stage **passed**.
CUDA, fitting-integral qualification and
SPICE-wide SCF observables have no acceptance claim in this item.
