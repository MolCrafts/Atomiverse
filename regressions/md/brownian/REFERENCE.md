# Brownian translation in reduced units

Run from the repository root with single-rank LAMMPS 22 Jul 2025 Update 4
and its BROWNIAN package for the first command, then the built Atomiverse
Python package for the second.

```bash
python tools/lammps_oracle/pin_brownian.py | diff - regressions/md/brownian/lammps-20250722.jsonl
python regressions/md/brownian/check.py
```

The deck `tools/lammps_oracle/inputs/brownian/in.brownian` measures unwrapped
displacements with `compute displace/atom`. The six output lines in
`lammps-20250722.jsonl` record the means and raw second moments from
`compute reduce ave` in x, y, z order. The 16,384 unit charges start on a
32 × 32 × 16 lattice at least 16 units from the periodic faces. Both programs
use a 64-unit cube, no pair forces, temperature 1.25 and timestep 0.01.

In LAMMPS tag `stable_22Jul2025_update4`, see `src/BROWNIAN/fix_brownian_base.cpp`
(`init`), `fix_brownian.cpp` (`init`, `initial_integrate_templated`) and
`src/random_mars.cpp` (`gaussian`). With friction 10, mobility is 0.1 and
D = T/10 = 0.125. Both updates cost O(N) per step. Atomiverse draws Gaussian
noise by seed, absolute step and tag. LAMMPS uses a rank stream and writes
displacement per time to velocity. Only displacement is compared.

* Lines 1–4 use `rng none` at 1 and 100 steps. Subtract free from forced
  displacements, then divide each axis by its field component times elapsed
  time. The field is (0.5, −0.25, 0.125). Atomiverse uses seed 271828 for
  both trajectories so the noise cancels. Every particle's three mobilities
  must match the LAMMPS values within 1e−8 relative.
* Lines 5–6 use `rng gaussian` with seeds 314159 and 8675309. Compare with
  independent Atomiverse samples at time 1 using seeds 271828 and 1618033.
  The identical-seed replay checks exact tag-aligned repeatability and the
  changed seed must change the trajectory. Neither adds independent samples.
* Einstein's diffusion law (A. Einstein, Annalen der Physik 322, 549–560,
  1905, doi:10.1002/andp.19053220806) gives per-axis variance 2Dt. The
  mean is Ft/10 with standard error sqrt(2Dt/N). Estimate D by the unbiased
  sample variance divided by 2t. Its Gaussian standard error is
  D sqrt(2/(N−1)). Free mean squared displacement is 6Dt = 0.75 with
  standard error 6Dt sqrt(2/(3N)). Require each program within five standard
  errors of theory and each independent difference within five times the
  quadrature sum of the two standard errors.
