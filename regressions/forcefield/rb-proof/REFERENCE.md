# Mixed multi/harmonic torsions

LAMMPS stable_22Jul2025 (Python version 20250722, one rank, LJ units)
produced [pins.json](pins.json) from
[in.rb](../../../tools/lammps_oracle/inputs/evaluate_mirrors/in.rb).
Run from the repository root in the respective Python environments.

```sh
PYTHONPATH=tools/lammps_oracle python -B - <<'PY' > regressions/forcefield/rb-proof/pins.json
import json, lammps, pin_evaluate_mirrors as p
with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    print(json.dumps(dict(p.rb_pins(sim)), indent=2, allow_nan=False))
PY
python regressions/forcefield/rb-proof/evaluate.py
python regressions/forcefield/rb-proof/evaluate.py cuda
```

Each array gives unnormalized step-zero PE, 12 xyz force triples in atom
ID order and six extensive virials (xx, yy, zz, xy, xz, yz), computed as
pressure from `compute pv all pressure NULL virial` times volume in LJ
units. Both runs printed PE −1.6125993508334344. The second translates
all positions by 7 along x and wraps into the periodic cube of side 12.
The first quartet then straddles the boundary.

LAMMPS `src/MOLECULE/dihedral_multi_harmonic.cpp` (`coeff`, `compute`)
uses rows 1, 2 and 3 for successive quartets. For each row, with
c = cos(φ), V = Σ Cₖ cᵏ and Fᵢ = −(Σ k Cₖ cᵏ⁻¹) ∇ᵢc for k ≥ 1 in
the derivative. Atomiverse obtains c from normalized plane normals of
minimum-image bonds and sums the same polynomial in linear time in
the row length. The active rows have nonzero V at c = −1 and the
last row is explicitly zero.

Replay with a padded row 0 and unchanged IDs, then without padding and
IDs reduced by one. Every finite component must agree within 1e-8
relative, zero absolute tolerance, including exact zero forces on atoms
9–12. Substituting type 2 for type 1 must fail this comparison.
Removing the padding without shifting IDs must reject type 3.
