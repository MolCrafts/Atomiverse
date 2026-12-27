# CHARMM angles with Urey–Bradley springs

The single-rank LAMMPS 22 July 2025 library (20250722, MOLECULE)
produced [these values](lammps-20250722.jsonl). From the repository root,
use a Python environment with that library for the first command and the
built Atomiverse package with matching molpy for the second.

```sh
python tools/lammps_oracle/pin_angle_charmm.py > regressions/forcefield/angle-charmm/lammps-20250722.jsonl
python regressions/forcefield/angle-charmm/proof.py
python regressions/forcefield/angle-charmm/proof.py --cuda
```

The pin script supplies the coordinates and angle coefficients to
`tools/lammps_oracle/inputs/charmm_public_proof/in.single` and the two-type
`tools/lammps_oracle/inputs/evaluate_mirrors/in.chain` in metal units.
Each record holds the unnormalized potential energy (eV), forces in tag
order (eV/Å) and the six extensive virials (eV) in xx, yy, zz, xy, xz, yz
order from pressure times volume divided by LAMMPS nktv2p. The pair style
is zero. Both total and angle energy must match the same reference.
Evaluate and zero-step MD must match each component within 1e-8 relative
in FP64, with exact agreement for zeros. The `--cuda` run also checks each
CUDA value against its CPU counterpart at 1e-9 relative with zero absolute
tolerance. The MD pressure recorder requests the virial on CUDA. Omitting Kub must change the
acute and pure endpoint energies beyond this tolerance.

The algorithm follows LAMMPS stable_22Jul2025
`src/MOLECULE/angle_charmm.cpp` (`AngleCharmm::coeff`, `compute`) and
`src/angle.cpp` (`Angle::ev_tally`). For minimum-image legs u and v from
the center, r = |v − u|. The energy is K(θ − θ₀)² + Kub(r − r₀)².
Clamp the normalized dot product to [−1, 1] before acos and floor the sine
at 0.001 in the angular derivative. The endpoint spring has zero force
at r = 0. Its two opposite forces cancel at the center. Accumulate
u ⊗ Fᵢ + v ⊗ Fₖ for the virial. This takes one pass over the resolved
angles and uses no separate endpoint bond list.

The CUDA kernel assigns one thread per angle and adds the spring before
scattering the three forces. A block reduction combines the energy and
six virials. All-zero Kub tables use the plain harmonic specialization.

For the bulk comparison run `benchmarks/compare/angle-charmm/bulk.py`
with `--atoms 50001` from a scratch directory with `OMP_NUM_THREADS=1`. Use `prepare` with
LAMMPS once to equilibrate the liquid. Run `check-lammps`, `check-cpu` and `check-cuda` in that order
to compare initial energies and tag-ordered forces on the same state.
Use `cuda` for the GPU timing. Warm up with `profile` under
Atomiverse and `lammps` under LAMMPS, then alternate `cpu` and `lammps`
five times. Each call times 100 NVE steps from the saved state, including
the initial force and neighbor build. Compare final total potential
and angle energies before comparing the best wall times.
