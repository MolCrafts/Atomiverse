# Harmonic bends through Evaluate and zero-step MD

The external reference is single-rank LAMMPS 20250722 with the MOLECULE
package. Run the first command with its Python module, the second with
the FP64 Atomiverse package and matching molpy.

```sh
python tools/lammps_oracle/pin_angle_harmonic.py > regressions/forcefield/harmonic-angle-proof/lammps-20250722.jsonl
python regressions/forcefield/harmonic-angle-proof/proof.py
```

The pin script fills `tools/lammps_oracle/inputs/charmm_public_proof/in.single`
(metal) and `tools/lammps_oracle/inputs/evaluate_mirrors/in.chain` (reduced LJ).
Both use periodic cubes, unit masses, zero pair forces, extensive thermo
output and run 0. Lines 1–4 of the JSONL file give the acute, obtuse,
periodic and nearly straight bends in Å, eV and eV/Å. Lines 5–7 give two
overlapping angles, their wrapped translation and a sparse type mapping
in LJ units. Each angle lists endpoint, center and endpoint tags.
The corresponding parameter row gives K and equilibrium degrees.
Forces follow increasing tag order. Frame stress is compared to the pressure-derived
virial in LAMMPS order (xx, yy, zz, xy, xz, yz).

With a CUDA build, append `--cuda` to the replay command to check both
drivers on the device as well. The CUDA MD pressure recorder requests
virials at step zero. Each thread evaluates one bend with the
same length product and squared-length denominators as the host. Device
results must also match CPU results to 1e-9 relative with exact zeros.

The replay passes radians to both drivers. It checks the returned tag set,
total and angle energies, every Cartesian force and all six virial components
with relative tolerance
1e-8 and zero absolute tolerance, including exact reference zeros.
It repeats each case with zero-based, one-based and sparse IDs and
a cyclic permutation of atom rows. Each driver must also give a different
energy when passed degrees directly.

The algorithm follows LAMMPS stable_22Jul2025
`src/MOLECULE/angle_harmonic.cpp` (`coeff`, `compute`, `single`).
For minimum-image legs u and v from the center, clamp their normalized
dot product to [−1, 1] before taking acos. The energy is K(θ − θ₀)².
The angular derivative uses max(sin θ, 0.001) in the denominator.
The center receives the negative sum of endpoint forces. The virial is
u ⊗ Fᵢ + v ⊗ Fₖ as in `src/angle.cpp` (`ev_tally`). Each resolved tuple
takes constant work. The tuple cache resolves tags, so each leg still
needs its own image selection.

## Liquid comparison

Run `benchmarks/compare/angle-charmm/bulk.py` with `--style harmonic --atoms 50001` on
every invocation from the same scratch directory. Use one rank and one
thread for each engine. Run `prepare` then `check-lammps` with LAMMPS and
`check-cpu` with Atomiverse to compare initial energies and forces.
Warm up once each with `cpu` and `lammps`, then alternate these modes
five times. Compare the best time per engine for 100 NVE steps including
initial evaluation, with timestep 0.002. Both use the same equilibrated
50,001 atoms at density 0.8, LJ cutoff 2.5 and skin 0.3, excluding
1–2 and 1–3 pairs. The 16,667 bends alternate between K = 25 at 105°
and K = 30 at 110°.

The larger setup selects 16,667 evenly spaced whole molecules from
16,872 candidates on a 36 × 38 × 37 lattice before equilibration.
Omitting `--atoms` keeps the original 46,656-atom lattice and omitting
`--style` selects CHARMM. For example, with both packages available,
start in the repository root and use an empty scratch directory.

```sh
runner=$PWD/benchmarks/compare/angle-charmm/bulk.py
cd "$(mktemp -d)"
export OMP_NUM_THREADS=1
for mode in prepare check-lammps check-cpu cpu lammps; do
    python "$runner" --style harmonic --atoms 50001 "$mode" || exit 1
done
```

For a device comparison, run `check-cuda` after `check-cpu` in the same
directory. It checks the initial energies and forces against LAMMPS
(1e-8 relative) and the saved CPU result (1e-9 relative). Use `cuda`
for the corresponding 100-step timing.
