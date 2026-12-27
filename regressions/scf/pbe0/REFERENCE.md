# Molecular PBE0 energies and analytic forces

[The JSON Lines archive](pbe0.jsonl) contains the input geometry in Å, charge,
spin (alpha minus beta electrons), basis, resolved settings and output of
PySCF 2.15.1 for every case. Select by `row`, `system.id` and `variant`.
For example, the first record gives −75.24570061440456 Ha for STO-3G water.
The exchange-disabled water calculation gives −72.97488323812539 Ha.

## Reproduce the external reference

Run from the source root with the benchmark dependencies and PySCF 2.15.1.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m tools.pyscf_oracle.pin_pbe0 > pbe0.jsonl
```

[The input script](../../../tools/pyscf_oracle/pin_pbe0.py) selects the eight
PBE0 declarations in `benchmarks/scf/bench_rks.py` and `bench_uks.py`.
The PySCF participant uses Cartesian STO-3G and spherical def2-SVP, MINAO,
level-3 Treutler–Ahlrichs quadrature with NWChem pruning, Treutler radii
adjustment, original Becke partition and no small-density grid removal.
DIIS starts at cycle 1 with eight vectors and no damping. Energy and orbital
gradient thresholds are 1e-12 Ha and 1e-8, with at most 200 cycles.

PySCF's `dft/rks.py` and `dft/uks.py` evaluate `get_veff` and `energy_elec`
with `0.25*HF + 0.75*GGA_X_PBE,GGA_C_PBE`. For total restricted density P,
the exchange part of the Fock matrix is −0.125 K[P]. For each unrestricted
spin density it is −0.25 K[Pσ]. The `exchange_disabled` control removes
only HF exchange and reconverges with the same semilocal ingredients.
The script checks both resolved fractions with LibXC. Forces negate the
full nuclear gradient including `get_vxc_full_response` in `grad/rks.py`
and `grad/uks.py`.

## Acceptance

Compare each of the 14 total energies including nuclear repulsion to 1e-8 Ha
and all 57 components of the eight force arrays to 1e-6 Ha/Bohr, with zero
relative tolerance. Reject exchange-disabled energies and force arrays at
these same bounds. RKS covers water, stretched H₂ and asymmetric water
(all nine components nonzero). UKS covers H₂⁺ with an empty beta channel
and triplet O₂. The [public benchmark](../../../benchmarks/scf/README.md#molecular-pbe0)
also checks convergence, finiteness, array shape and Frame agreement to
1e-10 Ha and 1e-8 eV/Å.

After running the public example, compare its cold and warm observations
against both variants of each archived input from the repository root.

```sh
python - <<'PY'
import json
from pathlib import Path
from benchmarks.framework.comparison import compare_values
from benchmarks.framework.specification import Bundle

bundle = Bundle.model_validate_json(Path("build/pbe0/results.json").read_text())
cases = {(c.row_id, c.system_id): c for c in bundle.cells if c.participant_id == "atv.cpu"}
checks = {row.id: row.checks for row in bundle.rows}
pins = Path("regressions/scf/pbe0/pbe0.jsonl").read_text().splitlines()
remaining = {(row, system, kind) for row, system in cases
             for kind in ("PBE0", "exchange_disabled")}
assert len(cases) == 14
for line in pins:
    pin = json.loads(line)
    key = pin["row"], pin["system"]["id"]
    remaining.remove((*key, pin["variant"]))
    assert cases[key].numerical == "pass"
    for sample in cases[key].observations:
        for check in checks[pin["row"]]:
            name = check.observable
            error = compare_values(sample.observables[name], pin["observables"][name],
                                   check.atol, check.rtol)
            assert "max_abs_error" in error and error["pass"] == (pin["variant"] == "PBE0"), (key, error)
assert not remaining
PY
```

## Moving-grid contraction

For each block let S contain every Cartesian AO that passes the existing
radial screen at any point in the block. Stack the AO values and their three
first derivatives in B. The product B P[S,S] gives both the value and
derivative contractions for each spin. Omitted columns contribute zero
under the same screen, including for second derivatives. The matrix cost
is O(points × |S|²) per block and spin.

An AO at center A depends on the displacement of a grid point from A.
For a point attached to atom P, its spatial derivative therefore contributes
with opposite signs to P and A, cancelling when A = P. Contract the density,
gradient and kinetic-energy terms once and apply both signs. The separate
Becke partition derivative still acts on all atoms.
