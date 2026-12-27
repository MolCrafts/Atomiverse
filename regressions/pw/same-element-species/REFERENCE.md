# Same-element silicon providers

QE 7.6 uses labels in `Modules/read_cards.f90` (`card_atomic_species`,
`card_atomic_positions`) and transfers their indices through `pos_iosys`
in `PW/src/input.f90`. Si1 selects Si-f.upf and Si2 selects Si-no-f.upf
from [the projector case](../nc-f-projectors/REFERENCE.md). PW stores the
equivalent zero-based provider slot per row. For slot s on atom i it checks
Z(s) = Z(i), sets the ion charge to valence(s), and sums those charges for
the neutral electron count. This costs one pass over providers and atoms.
Both fresh and fixed-basis setups use the mapping.

The displaced eight-atom diamond cell uses PBE (QE PW92 constants), Γ,
16 occupied bands, 26/104 Ry and a 36³ grid. All three SCFs converged with
QE conv_thr = 1e-12 Ry. PW uses density tolerance 1e-12. Compare total energy
in Ha, each force in Ha/Bohr and each stress in eV/Å³ (xx yy zz xy xz yz)
with absolute bounds 1e-5, 1e-4 and 2e-3 respectively, as in
`tools/qe_oracle/pin_periodic_dispersion.py`. Across the three public PW
runs the largest errors were 8.97e-8, 3.04e-6 and 5.17e-7 or less.

The original and cyclically permuted QE energies are −62.25336003 Ry.
Exchanging only the first two assignments gives −62.25339267 Ry, outside
the original energy gate. Collapsing all slots to zero in PW misses the
original by 4.297e-4 Ha. The pins include the printed source lines and hashes.

From the repository root with QE 7.6 on PATH and an absolute writable
`scratch` directory, regenerate the pins with

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
d=regressions/pw/same-element-species
for name in original permuted reassigned; do
  mkdir -p "$scratch/$name"
  (cd "$d/qe" && ESPRESSO_TMPDIR="$scratch/$name" pw.x -in "$name.in") > "$scratch/$name.out" || exit 1
done
python -m tools.qe_oracle.pin_same_element_species --decks "$d/qe" \
  --outputs "$scratch" --output "$d/pins.jsonl" --command 'pw.x -in <case>.in'
```

With the PW extension installed, replay from the repository root with

```bash
PYTHONPATH=python/tests python - <<'PY'
from test_pw_same_element_species import solve
from tools.qe_oracle.pin_periodic_dispersion import LIMITS, load, maxima
pins = load("regressions/pw/same-element-species/pins.jsonl")
for case, pin in pins.items():
    errors = maxima(solve(case), pin)
    print(case, errors)
    assert all(errors[k] <= limit for k, limit in LIMITS.items())
errors = maxima(solve("original", collapse=True), pins["original"])
assert errors["energy"] > LIMITS["energy"]
assert maxima(pins["original"], pins["reassigned"])["energy"] > LIMITS["energy"]
PY
```
