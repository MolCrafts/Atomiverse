# SLLOD shear through a box flip

The external oracle is LAMMPS stable_22Jul2025
(`c7ae612a9497437412cb787b78769570f48653dd`). Each line of
[lammps.jsonl](lammps.jsonl) records the installed distribution version,
one thermo line and the three ID-sorted atom lines from the same step.
Regenerate with the single-rank LAMMPS Python library from the project root.

```sh
python -B tools/lammps_oracle/pin_sllod.py > regressions/dynamics/sllod/lammps.jsonl
```

The [deck](../../../tools/lammps_oracle/inputs/sllod/in.flip) uses LJ units,
periodic boundaries, unit masses, ε = σ = 1, cutoff 2.5, skin 0.3 and no tail.
Atom 1 crosses y on step 2 except in the coincident case (step 4).
The exact tie is at step 2. All four cases flip at step 4.
Each run prints steps 0 through 7 without restarting the fixes. The
[extractor](../../../tools/lammps_oracle/pin_sllod.py) sets the initial lab
velocities explicitly. The cases use positive and negative xy shear, one
and three thermostat links, a binary-exact half-length tilt and a crossing
on the flip step. The unshifted and shifted runs differ only in the energy
zero of `PairLJCut::compute`.

Compile [client.cpp](client.cpp) as C++20 linked to `atomiverse` for CPU
or as CUDA C++20 with separable compilation for both devices. Pass `cpu`
or `cuda`. Each endpoint uses a fresh public MD run from step zero.
Use the shifted records for paired comparisons. The CPU client also
prints unshifted records and repeats the coincident case with the normal
neighbor displacement check. Compare by case, shift, step and tag.

## State and arithmetic

For the upper triangular cell H, `ComputeTempDeform` subtracts the bias
b = Hdot H⁻¹r at zero lower bounds. The client supplies peculiar velocities
c. At step zero add b to the client velocities for comparison. At the
first initial integration the integrator adds b once. All subsequent
velocities are laboratory values. The input for atom 2 has y image +1.

Following `FixNH::nhc_temp_integrate` and `FixNVTSllod::nh_v_temp`
(psllod no), each shear half-step uses

    G = Hdot H⁻¹
    a = exp(−dt ηdot₀/2)
    v' = b + a c − (dt/2) G c

G is refreshed with the cell. The chain carries its temperature scaled
by a² until the final half-step measures peculiar KE again. The force
half-kick precedes `FixNH::nve_x`, r ← r + dt v. This differs from the
later reversible peculiar drift retained for extension. The per-step
integrator work is linear in atom count plus chain length. The pair walk
uses the existing neighbor list and cluster tiles.

`FixDeform::end_of_step` changes xy by rate × 9 × dt after the second
half-kick and thermostat. The energy, forces and configurational virial
use the force cell, while the output box includes that step's increment.
Only a strict excursion past half the x length schedules the next
`pre_exchange`. For positive shear the basis changes B ← B − A and
`Domain::image_flip` adds iy to ix before `Domain::remap_all` wraps
positions. This remap leaves velocity alone even on a simultaneous
crossing. Ordinary `Domain::pbc` subtracts Hdot n for removed image n.

On CUDA the first half-step measures peculiar kinetic energy once and
later steps reuse the carried value. The final half-step combines the
force kick and measurement. CUB reduces each block in double precision,
then the last block advances the chain after all blocks contribute.
The drift wraps ordinary crossings. When a flip is pending, the flip
kernel transforms each image and wraps the position in the new basis
without accessing velocities. The last block publishes the updated cell.
Both reductions use device counters on the MD stream.

## Record comparison

- Thermo columns are lo xyz, hi xyz, xy xz yz, PE, lab KE, total energy,
  peculiar temperature (six degrees of freedom), six configurational and
  six total pressure entries, then η and ηdot from inner to outer link.
- Atom columns are id, ix iy iz, position, lab velocity, force, unwrapped
  position R = r + H image, peculiar cx and unwrapped Vx = vx + 9 rate iy.
  The other velocity components are unchanged by either conversion.
- Compare kStress with W = 720 P_config from `ComputePressure`. Also
  compare −(W + Σ vvᵀ)/720 with negative total pressure. Both tensors
  use xx yy zz xy xz yz order.
- Require finite values, complete prefixes and exact tags, images and
  flip steps. For every nonzero component use relative error at most
  1e−8 against LAMMPS and 1e−9 between FP64 backends. Use absolute
  error at most 1e−12 for zeros.
- Negative control: suppress the x velocity jump in `sllod_pbc` in a
  private build. The ordinary crossing must fail the lab and peculiar
  velocity checks. Restore the jump and require all prefixes to pass.
