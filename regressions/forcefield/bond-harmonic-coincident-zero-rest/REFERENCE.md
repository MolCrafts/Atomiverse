# Harmonic bonds at coincidence and across a periodic boundary

External reference from LAMMPS 2025-07-22 (2025.7.22.4.0). From the repository
root with that LAMMPS Python package installed, run

```sh
python -B tools/lammps_oracle/pin_bond_harmonic.py
```

The pin fills `tools/lammps_oracle/inputs/radial/in.dimer` in reduced LJ units.
In the periodic cube of side 12, atom 1 is at (origin, 4, 4) and atom 2 at `end`. The script creates one type-1
harmonic bond with K = 3 and the indicated rest length. Pair style zero
(cutoff 3) contributes nothing. Each `values` array contains unnormalized
potential energy (all bond energy), both xyz forces in atom order and the
six extensive virials xx, yy, zz, xy, xz, yz. The pin multiplies virial-only
pressure by the box volume divided by LAMMPS nktv2p.

```jsonl
{"lammps": 20250722, "package": "2025.7.22.4.0", "origin": 4, "r0": 0, "end": "4 4 4", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"lammps": 20250722, "package": "2025.7.22.4.0", "origin": 4, "r0": 0, "end": "4.75 4.5 4.25", "values": [2.625, 4.5, 3.0, 1.5, -4.5, -3.0, -1.5, -3.375, -1.5, -0.375, -2.25, -1.125, -0.75]}
{"lammps": 20250722, "package": "2025.7.22.4.0", "origin": 11.75, "r0": 0, "end": "0.5 4.5 4.25", "values": [2.625, 4.5, 3.0, 1.5, -4.5, -3.0, -1.5, -3.375, -1.5, -0.375, -2.25, -1.125, -0.75]}
{"lammps": 20250722, "package": "2025.7.22.4.0", "origin": 4, "r0": 1.2, "end": "4 4 4", "values": [4.319999999999999, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"lammps": 20250722, "package": "2025.7.22.4.0", "origin": 4, "r0": 1.2, "end": "4.75 4.5 4.25", "values": [0.21001670380690546, -1.2728428253083666, -0.848561883538911, -0.4242809417694555, 1.2728428253083666, 0.848561883538911, 0.4242809417694555, 0.954632118981275, 0.42428094176945547, 0.10607023544236387, 0.6364214126541833, 0.31821070632709164, 0.21214047088472773]}
{"lammps": 20250722, "package": "2025.7.22.4.0", "origin": 11.75, "r0": 1.2, "end": "0.5 4.5 4.25", "values": [0.21001670380690546, -1.2728428253083666, -0.848561883538911, -0.4242809417694555, 1.2728428253083666, 0.848561883538911, 0.4242809417694555, 0.954632118981275, 0.42428094176945547, 0.10607023544236387, 0.6364214126541833, 0.31821070632709164, 0.21214047088472773]}
```

Compare both `energy` and `energy_bond`, each force and each `stress` component
from Python `Evaluate(units="lj")` with `bond.Harmonic([0, 3], [0, r0])`.
Require relative error at most 1e-8 per nonzero component and exact zeros.

LAMMPS `src/MOLECULE/bond_harmonic.cpp` (`BondHarmonic::compute` and
`single`) retains K(r − r₀)² at r = 0 and uses zero force there.
`Bond::ev_tally` in `src/bond.cpp` accumulates the displacement-force
products. For zero rest length, substituting r² = d·d gives E = K d·d
and F₁ = −2K d for the minimum-image displacement d = x₁ − x₂.
This takes constant work per bond without a square root or division,
and d ⊗ F₁ vanishes at coincidence.

At origin 11.75 the nearest image of the second atom has x = 12.5.
The displacement thus matches the interior oblique case. Both use raw
type 1, the last valid index of the padded two-entry tables.

In LAMMPS stable_22Jul2025_update4, `BondHarmonic::allocate` and
`BondHarmonic::coeff` assign paired coefficients by one-based type.
`Bond::init` checks coverage before evaluation. Atomiverse allows type
zero and checks coverage of referenced types when resolving the bond
list. This costs one range check per bond on rebuild and none per bond
on cache hits. Distributed ranks agree on invalid types before tallying.

## Shared endpoint

Run `python -B tools/lammps_oracle/pin_bond_harmonic_mixed.py` with the
same LAMMPS package. The `in.harmonic-chain` deck puts atoms 1 and 2 at
(4, 4, 4) and atom 3 at (4.75, 4.5, 4.25). The two entries in `types`
assign bonds 1–2 and 2–3 respectively. Type 1 uses (K, r₀) = (3, 0)
and type 2 uses (4, 1.2). The nine force components are in atom order.

```jsonl
{"lammps": 20250722, "package": "2025.7.22.4.0", "types": [1, 2], "values": [0.28002227174254063, 0.0, 0.0, 0.0, -1.697123767077822, -1.131415844718548, -0.565707922359274, 1.697123767077822, 1.131415844718548, 0.565707922359274, 1.2728428253083666, 0.565707922359274, 0.1414269805898185, 0.8485618835389109, 0.42428094176945547, 0.282853961179637]}
{"lammps": 20250722, "package": "2025.7.22.4.0", "types": [2, 1], "values": [8.385, 0.0, 0.0, 0.0, 4.5, 3.0, 1.5, -4.5, -3.0, -1.5, -3.375, -1.5, -0.375, -2.25, -1.125, -0.75]}
```

Use `bond.Harmonic([0, 3, 4], [0, 0, 1.2])` for the chains. Compare
both `Evaluate.run(frame)` and `MD.run(frame, 0)` with all records above
in LJ units. Require finite components, exact zeros, 1e-8 relative to
LAMMPS and 1e-9 relative between FP64 backends. Each bond evaluates its
own type in a single pass, so a coincident pair contributes its energy
without changing the force from the other bond on atom 2.
