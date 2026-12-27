# Classical polarization of two point charges

The analytic reference uses the classical dipole definition in the finite-field
convention of Dufils et al., Phys. Rev. Lett. **123**, 195501 (2019).
See the [single-electrode case](../electric-fields/REFERENCE.md) for the
MetalWalls convention. In an orthorhombic cell the unwrapped coordinate is
\(u_{id}=r_{id}+L_d n_{id}\). A wrap subtracts one length from the position
and adds one image, preserving the sum. Thus the dipole is
\(\mu_d=\sum_i q_i u_{id}\) and \(P_d=\mu_d/(L_xL_yL_z)\).

The input in `replay.py` has unit masses and charges +1 and −1 e. In an
8 × 10 × 12 Å cell their positions are (7.5, 0.5, 11.5) and (3, 4, 5) Å
with images (0, 0, 0) and (−1, 1, −1). Only the positive charge moves,
at (1, −1, 1) Å/ps. Zero LJ strength gives free motion. Subtracting the
initial unwrapped positions and adding velocity times elapsed time gives
\(\mu(t)=(25/2+t,-27/2-t,37/2+t)\) for time in ps. The stationary cubic
control places the charges at z = 12 and 8 Å on the z axis of a 20 Å cube.

For the tilted case, take the rows of \(H\) to be (8, 2, −1), (0, 10, 2)
and (0, 0, 12) Å. The fractional positions are (15, 1, 15)/16 and
(1, 1, 1)/2 with the same initial images. The first velocity is
(5, −8, 12)/8 Å/ps. At 1 ps the first image becomes (1, −1, 1).
Subtracting \(Hk\) from a position and adding \(k\) to its image leaves
\(u=r+Hn\) unchanged. Thus \(\mu(t)=(23+2t)(5,-8,12)/16\) and
\(P=\mu/|\det H|=\mu/960\). Both reductions sum three components
in one pass over owned atoms and divide after summation.

Run from the repository root with Python 3.12.3 for the pins and an
installed Atomiverse for the replay.

```sh
python3 -B regressions/md/classical-polarization/pin.py
python3 -B regressions/md/classical-polarization/replay.py
python3 -B regressions/md/classical-polarization/replay.py --cuda
```

| Case | Dipole (e·Å) | Polarization (e/Å²) |
| --- | --- | --- |
| Initial | 25/2, −27/2, 37/2 | 5/384, −9/640, 37/1920 |
| 1 ps | 27/2, −29/2, 39/2 | 9/640, −29/1920, 13/640 |
| 2 ps | 29/2, −31/2, 41/2 | 29/1920, −31/1920, 41/1920 |
| Tilted initial | 115/16, −23/2, 69/4 | 23/3072, −23/1920, 23/1280 |
| Tilted 1 ps | 125/16, −25/2, 75/4 | 25/3072, −5/384, 5/256 |
| Tilted 2 ps | 135/16, −27/2, 81/4 | 9/1024, −9/640, 27/1280 |
| Cubic | 0, 0, 4 | 0, 0, 1/2000 |

The initial row sets the trajectory origin. Compare each completed step and
the cubic control with absolute tolerance 1e-14 per component in the units
above, following `tests/cpu/observe/test_classical_polarization.cpp`.
The cubic transverse components vanish exactly because both charges lie on
the z axis. Check split and uninterrupted trajectories, including images by
tag. The optional FP64 CUDA replay also checks every nonzero component
against CPU within 1e-9 relative error.
