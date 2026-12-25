# Small force components after cancellation

## External reference

LAMMPS stable_22Jul2025 (20250722), one rank, zero steps. From the repository
root run `python tools/lammps_oracle/pin_small_force_resolution.py`. Its first seven
output lines are archived verbatim in [lammps-20250722.jsonl](lammps-20250722.jsonl).
Lines 8–9 are archived in [cvff-controls-20250722.jsonl](cvff-controls-20250722.jsonl).
Each includes potential, proper and improper energies, xyz forces in increasing
atom ID order, and extensive virials in xx, yy, zz, xy, xz, yz order. The
virial is LAMMPS `compute pressure NULL virial` times volume divided by
`nktv2p`. The historical GAFF dump has separate provenance.

| Line | Input | Atom | Printed x force |
| --- | --- | ---: | ---: |
| 1 | cosine-obtuse | 2 | -1.326203116111882e-05 |
| 2 | Fourier 56 | 13 | -0.04185794752139672 |
| 3 | Fourier 57 | 13 | 0.041530522113641805 |
| 4 | CVFF 8 | 13 | 0.00021663280812589392 |
| 5 | all proper torsions | 13 | -0.0003274254077549124 |
| 6 | all impropers | 13 | 0.00021663280812589392 |
| 7 | GAFF combined | 13 | -0.0001107925996290185 |

Line 1 uses `tools/lammps_oracle/inputs/small_force_resolution/in.cosine`
in metal units (eV, Å). Lines 2–7 use
`tools/lammps_oracle/inputs/gaff_fourier_cvff/in.torsion` and
`tests/data/gaff_fourier_cvff/{system.data,torsion.ff}` in real units
(kcal/mol, Å). The pin selects topology rows before reading the data,
retaining all 37 atoms and both Fourier terms of type 9. All other forces
are disabled.

Compile [replay.cpp](replay.cpp) as C++20 against `atomiverse` with IO,
EVALUATE and POTENTIALS enabled. For the device run compile the same source
as CUDA with `SMALL_FORCE_CUDA` defined. Run from the repository root.
Both public Evaluate clients convert the zero-based Frame tags to output
order by placing tag i at position i (LAMMPS ID i + 1). Compare every
nonzero scalar using absolute difference divided by the absolute reference,
at most 1e-8 relative to LAMMPS and 1e-9 for FP64 CUDA relative to CPU.
Require exact agreement at zero, including cancellation. Reject nonfinite
values, missing components and missing or unexpected atom or case IDs.

## Force calculation and representation

The LAMMPS sources at [stable_22Jul2025](https://github.com/lammps/lammps/tree/stable_22Jul2025/src)
are `MOLECULE/angle_cosine.cpp` (`AngleCosine::compute`),
`EXTRA-MOLECULE/dihedral_fourier.cpp` (`DihedralFourier::compute`) and
`MOLECULE/improper_cvff.cpp` (`ImproperCvff::compute`). The angle energy
is K(1 + cos θ) and its central force is the negative sum of the two end
forces. Fourier sums K[1 + cos(nφ − δ)] over terms before distributing the
gradient. CVFF uses K[1 + d cos(nφ)]. LAMMPS accumulates in double.
The two proper torsions and one improper in lines 2–4 are the only terms
acting on atom 13 in line 7.

For a deposit f in the run's force units, let S = 2³² × 964.8533212331002
and B = 2²⁴. The FP64 codec takes h = trunc(f S) and
r = round-to-nearest-even(B fma(f, S, −h)). Separate signed 64-bit sums
H and R preserve cancellation in any deposit order that avoids overflow.
Decode as [(H + trunc(R/B)) + (R mod B)/B] / S with the signed remainder
and the first addition in integers. Thus each deposit contributes at most
1/(2 B S) quantization error apart from floating-point rounding. The
original |f S| < 2⁶³ limit applies to conversion and the normalized sum.
Both limb additions check for wrap. The cost is two integer atomic adds
per shared component, with a residual read near the range limit, and 48
bytes of force storage per atom. No extra interaction traversal is needed.

## Nearly planar CVFF 8

Line 4 isolates improper 8 (IDs 13, 15, 14, 18) with K = 10.5 kcal/mol,
d = −1 and n = 2. At cos φ ≈ −0.999999977833513, small changes in the
rounding of the projected forces survive cancellation in the yy, xy and
xz virials. The public CPU and CUDA clients therefore use the bond-dot
projection of LAMMPS `ImproperCvff::compute` (c7ae612a9497).

For minimum-image legs u = r₁ − r₂, v = r₃ − r₂, w = r₄ − r₃, let
p = û·v̂, q = −v̂·ŵ and c₀ = û·ŵ. Divide c₀ + pq by the product of the
two angle sines (each floored at 0.001) and clamp to [−1,1] to obtain c.
The existing geometry check skips collapsed planes before this calculation.
Evaluate K[1 + d Tₙ(c)] and its derivative directly as polynomials. For
line 4 these are 2K(1 − c²) and −4Kc. The negative gradients in u, v and w
give F₁, G and F₄. The chain rule gives F₂ = −G − F₁ and F₃ = G − F₄.

The upper triangle of u ⊗ F₁ + v ⊗ G + w ⊗ F₄ equals the tally in
`src/improper.cpp` (`Improper::ev_tally`) since G = F₃ + F₄. The pin
undoes the scaling in `src/compute_pressure.cpp`
(`ComputePressure::compute_vector`). Each tuple takes constant work,
with separate multiply and add rounding on both backends. CUDA assigns
one thread per tuple and reduces energy and the six virials together.

## Near-planar unit geometries

Both clients read the same `.data` and `.ff` files as the LAMMPS decks
under `tools/lammps_oracle/inputs/small_force_resolution/`. Only CVFF is
active, in real units with d = −1 and n = 2.

- `in.cvff-plane` uses four atoms in a periodic 30 Å cube and K = 10.5
  kcal/mol. The fourth atom is displaced by z = 1/4096 Å from the plane.
  The energy is 2Kz²/(1 + z²) for unit in-plane legs in Å.
- `in.cvff-chains` uses three five-atom chains in a periodic 14 Å cube.
  Each chain has two consecutive impropers with K = 0.5 and 0.25 kcal/mol.
  The last chain crosses the x boundary. The CUDA unit rounds x and y
  to multiples of 1/1024 Å and sets z = 5 + y/8 + (i mod 3)/4096 Å
  for zero-based atom i. These binary fractions survive FP32 storage.

To reproduce the archives from the repository root, run

```sh
python tools/lammps_oracle/pin_small_force_resolution.py > pins.jsonl
head -n 7 pins.jsonl > lammps-20250722.jsonl
tail -n 2 pins.jsonl > cvff-controls-20250722.jsonl
```
