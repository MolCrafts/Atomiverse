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

Run from the repository root with Python 3.12.16 for the pins and an
installed Atomiverse for the replay.

```sh
python3 -B regressions/md/classical-polarization/pin.py
python3 -B regressions/md/classical-polarization/replay.py
```

| Case | Dipole (e·Å) | Polarization (e/Å²) |
| --- | --- | --- |
| Initial | 25/2, −27/2, 37/2 | 5/384, −9/640, 37/1920 |
| 1 ps | 27/2, −29/2, 39/2 | 9/640, −29/1920, 13/640 |
| 2 ps | 29/2, −31/2, 41/2 | 29/1920, −31/1920, 41/1920 |
| Cubic | 0, 0, 4 | 0, 0, 1/2000 |

The initial row sets the trajectory origin. Compare each completed step and
the cubic control with absolute tolerance 1e-14 per component in the units
above, following `tests/cpu/observe/test_classical_polarization.cpp`.
