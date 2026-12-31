# Transmit a wave packet through an atomistic–continuum overlap

Copy this directory outside the source tree. Use a double-precision CPU
installation from the same checkout with MD and FEM enabled, a C++20
compiler and Python 3.10 or newer. The example links the installed
`Atomiverse::atomiverse` target. Its internal `ProjectedSlab` interface may
change between builds. The comparison uses only the Python standard library.
It is not built on Apple silicon, where `long double` has no more digits than `double`.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build
export OMP_NUM_THREADS=1
python3 compare.py build/projected-slab
```

Append `P` or `X` to run just one packet. The script runs full molecular
dynamics (`md`) first, then three coupled models on the same clock. It
checks the traces and removes the temporary files on exit. To keep one
trace, supply a new output path and use only the result of a successful run.

```sh
build/projected-slab X profile shear.txt
```

## Physical setup

Use reduced units with unit lattice spacing, bulk site mass and spring
stiffness. Axial and face-diagonal bonds are harmonic in their length.
The x faces are free. The y and z directions are periodic. At zero initial
displacement, a cosine carrier with a fourth-power cosine envelope excites
the velocity within 20 planes of x = −40. Its amplitude is 0.0001. There
is no thermal background. Velocity Verlet advances both regions at a step
of 0.08, with a sample at step zero.

| Packet | x extent | y × z sites | Polarization | Wave vector | Steps |
|---|---|---|---|---|---|
| P, longitudinal | −112 to 96 | 4 × 4 | x | (π/8, 0, 0) | 600 |
| X, oblique shear | −144 to 128 | 4 × 10 | y | (π/5, 0, π/5) | 1400 |

The coupled runs keep atoms through x = 8. An elastic solid of spacing two
starts at x = −8. The two descriptions share mass and stiffness across 16
layers. Projection matches the weak motion of 17 atomic planes to nine
coarse planes. `linear` uses a linear partition and trilinear bricks.
`profile` and `angular` use two fixed sets of layer fractions, a coarse
lattice stiffness and a product midpoint reconstruction. Both the layer
fractions and the symmetric interpolation weights are given in `slab.cpp`.
They are specific to this lattice. The angular choice can increase the
echo and phase error for the oblique packet.

## Read the comparison

- `receiver_%` is the relative Euclidean error in velocity at x = 16,
  over all times, components and even transverse indices. Each coupled
  receiver is a node at the same site as its full MD reference.
- `echo_%` integrates the signed flux of the difference wave across
  x = −16 to −15, divided by forward MD flux. Each crossing bond uses
  the difference in force and the difference in mean endpoint velocity.
  Positive values indicate net return toward the source. The finite window
  can include other waves, so this is a signed diagnostic.
- `phase_deg` is the argument of the inner product of the MD and trial
  receiver modes at z wave number π/5, conjugating MD. Only X uses it.
- `drift_%` is peak absolute change in total energy. `work_%` compares
  trapezoidal work of the constraint on the solid with the solid's energy
  change at the last frame. Both use initial total energy as denominator.
  Full MD has no solid work. Passing the balance checks still allows
  nonzero transmission errors. Floating-point sums can vary with bond order.

## Trace layout

The first line gives `ATV-SLAB-1`, packet, model, site counts along y and z,
atom count, bond count, node count, overlap atom count and frame count.
Each remaining line starts with these 18 whitespace-separated values in
reduced units. Fields for an absent solid are zero.

| Zero-based columns | Values |
|---|---|
| 0–2 | Step, time increment, norm of the total internal force |
| 3–6 | Bond potential, atomic kinetic, solid potential and solid kinetic energy |
| 7–8 | Constraint power on atoms and on the solid |
| 9–11 | Norms of the weak displacement, velocity and acceleration gaps |
| 12–14 | Norm of summed constraint forces, cumulative projection count including initialization, total mass |
| 15–17 | Change in total momentum along x, y and z |

The rest of the line holds displacements on x = −16 and −15, velocities
on those same two planes, then receiver velocities. Each field is ordered
by plane, y index, z index and finally Cartesian component (fastest).
