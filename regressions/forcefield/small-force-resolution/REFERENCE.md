# Small force components after cancellation

## External reference

LAMMPS stable_22Jul2025 (20250722), one rank, zero steps. From the repository
root run `python tools/lammps_oracle/pin_small_force_resolution.py`. Its seven
output lines are archived verbatim in [lammps-20250722.jsonl](lammps-20250722.jsonl).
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
Require exact zeros for absent interactions. For cancellation to an exact
zero, the absolute tolerance is 1e-12 in the observable's units.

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
