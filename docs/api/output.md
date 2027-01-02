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

## Streaming trajectory observers

Register each observer once. The driver keeps it alive. Retain a Python
reference to read its results after the final call to `run`. For example,
given a periodic `frame` with masses, velocities, unique positive atom tags
and a metal unit profile,

```python
import atomiverse as atv

sim = atv.md.MD(dt=0.001, units="metal")  # ps
sim.set_thermostat(atv.md.thermostat.Langevin(300, 300, 0.1, 0.001, 17))
rdf = atv.md.RDF(r_max=5.0, n_bins=50, freq=10)
msd = atv.md.MSD(dt=0.01, freq=10, window=50)
vacf = atv.md.VACF(dt=0.01, resolution=50, freq=10)
for observer in (rdf, msd, vacf):
    sim.set_observer(observer)
sim.run(frame, 500)
sim.run(frame, 500)
sim.shutdown()
print(rdf.n_samples, msd.n_frames, vacf.n_frames)  # 101 each
print(rdf.bin_centers, rdf.gr)
print(msd.lag_times, msd.curve, msd.diffusion)
print(vacf.lag_times, vacf.curve)
```

`freq` counts completed steps. Its default of zero samples every step.
Step zero is included. Continue with the same unedited frame to count
each boundary once. Read the counts between runs. Call `shutdown()` to
end the trajectory or let the driver go out of scope. The observer retains
its results. Reading a curve too early or with too few samples raises
`RuntimeError`. Start each new trajectory with a fresh driver and observers.

- `RDF(r_max, n_bins, freq=0)` reports bin centers in run length units
  (Å here) and dimensionless g(r). Use a periodic cell and at least two atoms.
- `MSD(dt, freq=0, window=256)` reports the all-origins mean squared
  displacement (Å² here). The Einstein fit over 20–80% of the lag range
  gives `diffusion` in length squared per time (Å²/ps here). Signed images
  restore continuous positions. A jump longer than half the shortest cell
  height between captures stops the run. Reduce the interval between samples.
- `VACF(dt, resolution=256, freq=0)` returns mean-subtracted covariance
  per velocity component in squared velocity units ((Å/ps)² here).

Both correlations require unique, positive `atoms.tag` values. Set `dt` to
the fixed time between captures in run time units (ps here). MD rejects
adaptive steps and mismatched intervals before sampling. Lags start at
zero. Capture at least
`window + 1` or `resolution + 1` frames, respectively. See the
[trajectory analysis tutorial](../tutorial/ch13-observables.md) for the estimators.

::: ATV::RDF

::: ATV::MSD

::: ATV::VACF

## Other observables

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
