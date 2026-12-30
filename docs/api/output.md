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
