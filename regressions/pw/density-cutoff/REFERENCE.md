# Independent PW charge cutoff

The source is [Si₂ PBEsol](../pbe-family/qe-inputs/si2-rks-pbesol/input.in)
and its Si GTH q4 potential. Run from the repository root with QE 7.6 on
PATH and a writable temporary directory.

```bash
python tools/qe_oracle/pin_density_cutoff.py --pw "$(command -v pw.x)" \
  --source regressions/pw/pbe-family/qe-inputs --scratch "${TMPDIR:-/tmp}" \
  --output regressions/pw/density-cutoff/pins.jsonl
python -m benchmarks.periodic.pw_density_cutoff
```

[The pins](pins.jsonl) record the QE dense grid and G count. Gamma-only
QE stores one member of each conjugate pair plus the origin. Keep 12 Ry
orbitals, six bands, Fermi–Dirac width 0.02 Ry, mixing 0.2 and the 40³
dense and smooth grids. Omit `ecutrho`, set it to 48 Ry, then 72 Ry.
Repeat 72 Ry with the second lattice vector (0.4, 6, 0) Å. The last
case uses the original cubic cell with all six FFT dimensions omitted.
QE selects 32³ and PW independently sizes its base mesh and padded GGA
quadrature. The automatic case measures sensitivity to those different grids.

QE 7.6 (tag qe-7.6) sets the ratio in `PW/src/input.f90:set_cutoff`,
the radii in `setup.f90:setup` and the two meshes in
`data_structure.f90:data_structure`. See `sum_band.f90:sum_band` and
`v_of_rho.f90:v_of_rho` for density and potential transforms.
PW enumerates the Gamma sphere at half the supplied Ry value in Hartree.
At each k the orbital products have wavevectors G − G′ of length at most
2√ecut_ry, so retaining at least four times the orbital energy includes
every product. PW reuses the common mesh and existing compact band transforms
with linear storage in mesh points and O(N log N) work per FFT.
Strain samples retain the reference Miller indices.

Apply the [periodic gates](../pbe-family/REFERENCE.md) with QE
`conv_thr=1e-11`, initial Davidson threshold 1e-12 and PW density L2
tolerance 1e-9, both converged. Compare free energy within 1e-5 Ha,
each Cartesian force within 1e-4 Ha/Bohr and each stress within
2e-3 eV/Å³. The QE parser halves Ry values. Multiply the resulting
Ha/Bohr³ by Hartree in eV divided by Bohr in Å cubed, retaining QE's
sign and xx, yy, zz, xy, xz, yz order. Across the five cases the largest
absolute errors were 4.38e-7 Ha, 1.62e-5 Ha/Bohr and 5.42e-7 eV/Å³
(rounded up). Restoring the fixed fourfold sphere makes
`PwSetup.SetupPwProblemExpandsOnlyDensitySphere` fail with equal mode counts.

## Sampling the silicon supercell

Run these commands at the repository root with the benchmark dependencies,
the Python extension and QE 7.6 (`pw.x`) on PATH for the QE run.

```bash
python benchmarks/compare/pw-density-cutoff/run.py --engine cpu
python benchmarks/compare/pw-density-cutoff/run.py --engine qe
```

Each command prints a final JSON record with the free energy (Ha), forces
(Ha/Bohr), stress (eV/Å³), SCF iterations and elapsed seconds. Both use the
[distorted 16-atom cell](../pbe-family/qe-inputs/si2-rks-pbesol/si16.in),
40 bands, 12/72 Ry cutoffs and the same 80 × 40 × 40 grids. The full
unshifted 4³ mesh uses fractional coordinates (i, j, k)/4 with each index
from 0 through 3. QE uses `K_POINTS automatic` with zero shifts,
`nosym` and `noinv`. Pass `--mesh N` to both commands to change the number
of points per axis. The optional `--atoms 32` selects the larger 80-band
deck and requires a separate sampling check.

For this 16-atom cell, require the free energy per atom to change by less
than 1 meV from the selected mesh to each of the next two finer meshes.
This sampling criterion is independent of the same-mesh comparison limits
above and applies only to the free energy at the stated cutoffs.

QE 7.6 printed the following total free energies (the `!` line in Ry,
divided by two). The 3³ to 4³ change is 8.02 meV/atom. Relative to 4³,
5³ and 6³ differ by 0.131 and 0.828 meV/atom respectively in both codes.

| Points per axis | QE free energy (Ha) |
| --- | ---: |
| 3 | -62.583634170 |
| 4 | -62.588351475 |
| 5 | -62.588274490 |
| 6 | -62.587864430 |

Across 4³, 5³ and 6³ the maximum absolute PW differences from QE were
below 3.49e-8 Ha, 7.36e-7 Ha/Bohr and 7.65e-7 eV/Å³.
