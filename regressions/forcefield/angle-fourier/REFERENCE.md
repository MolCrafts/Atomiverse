# Fourier angle reference

Single-rank LAMMPS 22 July 2025 (20250722, EXTRA-MOLECULE) printed
[eleven JSON records](lammps-20250722.jsonl). Regenerate them from the
repository root with the LAMMPS Python library, then use the Atomiverse
package and matching molpy for the replay.

```sh
python tools/lammps_oracle/pin_angle_fourier.py > regressions/forcefield/angle-fourier/lammps-20250722.jsonl
python regressions/forcefield/angle-fourier/proof.py
```

The pin script supplies the coordinates and coefficients to
`tools/lammps_oracle/inputs/charmm_public_proof/in.single` and
`tools/lammps_oracle/inputs/evaluate_mirrors/in.chain`. The records use
metal units, zero-based angle rows (i, j, k, type), tag-ordered forces
(eV/Å) and unnormalized potential energy (eV). The six extensive virials
(xx, yy, zz, xy, xz, yz in eV) come from the virial-only pressure multiplied
by volume and divided by LAMMPS nktv2p. With pair style zero, both total
and angle energy must equal the pinned energy. Compare each component
through Evaluate and zero-step velocity Verlet MD in FP64 with relative
tolerance 1e-8 and zero absolute tolerance. For each driver on the acute triple,
dropping
C2 must fail the energy, force and virial comparisons. Adding one to C0
must raise both energies by K and leave forces and virial exactly unchanged
from that driver’s unmodified result.

The algorithm follows LAMMPS stable_22Jul2025 at
`c7ae612a9497437412cb787b78769570f48653dd`,
`src/EXTRA-MOLECULE/angle_fourier.cpp` (AngleFourier::coeff, allocate and
compute) and `src/angle.cpp` (Angle::ev_tally). For minimum-image legs u
and v from j, set R = |u||v| and clamp c = (u · v)/R to [−1, 1].
U = K[C0 + C1 c + C2 (2c² − 1)] gives g = dU/dc = K(C1 + 4 C2 c).
The endpoint force on i is g(c u/|u|² − v/R). Exchange u and v for k.
The center balances both forces. Accumulate u ⊗ Fᵢ + v ⊗ Fₖ for the
virial. One pass over cached angles costs linear time.

## Bulk comparison

From a scratch directory set B to the absolute path of
`benchmarks/compare/angle-charmm/bulk.py`, LMP to the LAMMPS Python
executable and ATV to the Atomiverse Python executable. Use a separate
directory for each style. The saved liquid contains 46,656 atoms in
15,552 trimers at density 0.8. Both programs use the same coefficients
(10, 0.625, 0.5, 0.5), harmonic bonds, LJ cutoff 2.5, skin 0.3 and
1–2 and 1–3 exclusions. Each timed run starts from the saved positions
and velocities and includes initial setup and 100 NVE steps of 0.002.
Check that the final angle contribution is nonzero and that angle and
total potential energy agree to 1e-8 relative before comparing best times.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$LMP" "$B" prepare --style fourier
"$LMP" "$B" check-lammps --style fourier
"$ATV" "$B" check-cpu --style fourier
"$ATV" "$B" profile --style fourier
"$LMP" "$B" lammps --style fourier
for i in 1 2 3 4 5; do
    "$ATV" "$B" cpu --style fourier
    "$LMP" "$B" lammps --style fourier
done
```

Run `python regressions/forcefield/angle-fourier/proof.py --device cuda`
for both drivers against the same pins and each CPU component (1e-9 relative,
zero absolute tolerance in FP64). Each thread evaluates one live angle
using the cosine derivative above. The block reduces energy and the six
virial entries, including zero contributions from inactive lanes. Forces
go to the three atoms through the fixed-point accumulator. For the liquid
use `check-cuda` after `check-cpu`, then alternate `cuda` with `cpu`.
