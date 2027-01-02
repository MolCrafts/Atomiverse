# Output and analysis

Thermo output, trajectory and checkpoint writers, and the analysis observers.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::Thermo

::: ATV::cpu::write_xyz_frame

::: ATV::cpu::write_mrec_frame

::: ATV::cpu::MrecRecorder

::: ATV::cpu::MrecWriter

::: ATV::cpu::XyzRecorder

::: ATV::cpu::XYZ

::: ATV::RDF

::: ATV::cpu::mulliken_charge

For Python, see [Hirshfeld charges from a density grid](../tutorial/ch20-hf-properties-environment.md#hirshfeld-charges-from-a-density-grid).

::: ATV::cpu::hirshfeld_charge

::: ATV::cuda::hirshfeld_charge

::: ATV::cpu::DensityGrid

::: ATV::cpu::PotentialProfile

::: ATV::cpu::SpeciesDensityProfile

::: ATV::cpu::WidomPotential

::: ATV::cpu::Widom

Every Widom model requires a finite, strictly positive temperature.
For a shifted LJ mixture, construct `Widom(temperature, probe_type, coeffs,
cutoff, n_trials, seed)` with explicit `ATV::LJTypeCoeff` rows in reduced
units. Read the probe type with `probe_type()` and the original rows with
`coeffs()`. An unset row cutoff uses `cutoff()`. The two mixture getters
throw `std::logic_error` for scalar models.

Register a dedicated list with `set_neighbor(ATV::cpu::NeighborList<>{cutoff, skin})`.
Its cutoff must cover every row. Use `sample(host)` for uniform positions
or `sample(host, sites)` for a second Frame of prescribed positions in the
same periodic orthorhombic cell. Typed estimators require standalone snapshots.

`trial_energies()`, `trial_weights()` and `trial_forces()` return the last
batch in site order. Copy these values before sampling again or calling
`reset()`. See the [mixture example](../tutorial/sampling.md#insert-one-probe-species-into-a-mixture)
for the overlap convention and running statistics.

## Molecular electron density and cube files

Use the same molpy Frame as the converged STO-3G calculation. It must
declare `units_style` and contain `atomic_number`, `x`, `y` and `z`.
This example uses the two hydrogen atoms in the
[Hirshfeld example](../tutorial/ch20-hf-properties-environment.md#hirshfeld-charges-from-a-density-grid).

```python
import atomiverse as atv

method = atv.scf.RHF("STO-3G")
method.calc_energy(frame)
grid = method.density_grid(frame, shape=(96, 80, 80), padding=4.0)
grid.write_cube("h2.cube")
charges = atv.scf.hirshfeld_charge(frame, grid.rho, grid.origin, grid.lengths, beta=[0, 1])
```

`density_grid(frame, shape, padding)` samples the latest converged determinant
after `calc_energy` or `calc_forces`. It accepts molecular RHF, UHF, ROHF, real GHF,
RKS, UKS and ROKS results. Supply three positive counts and a nonnegative margin
in Å on each side of the molecular bounds. With zero padding, an axis of zero
width has a minimum extent of 0.000001 Å.

The returned `atv.scf.DensityGrid` owns its samples and nuclear geometry.
`origin` and `lengths` are triples in Å, regardless of the Frame units.
`rho` returns a fresh C-order `float64` array of spin-summed density in e/Bohr³
with shape `(nx, ny, nz)` and z fastest. Each axis starts at its origin and
advances by its length divided by its count. The upper boundary is excluded.

`grid.write_cube(path)` writes the stored samples in that order, with coordinates
and steps in Bohr. Editing a returned array, moving the Frame or running another
solve leaves the snapshot unchanged. A missing or unconverged result raises
`RuntimeError`. A different basis, mismatched geometry or invalid dimensions
raise `ValueError`. File errors raise `RuntimeError`.
