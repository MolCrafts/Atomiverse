# Classical Python Evaluate single points

## External reference

LAMMPS stable_22Jul2025 (Python library version 20250722, one rank)
produced [pins.json](pins.json). From the repository root, regenerate with

```sh
python -B tools/lammps_oracle/pin_evaluate_mirrors.py > regressions/forcefield/evaluate-mirrors/pins.json
```

Each named array is the step-zero total potential energy, xyz forces in
ascending atom ID order, then the extensive configurational virial in
xx, yy, zz, xy, xz, yz order. The decks use unnormalized thermo output.
The pin script reads `pe`, gathers `f`, and multiplies each component of
`compute pressure NULL virial` by volume divided by `nktv2p`. All records
use LJ units except `field-metal` (eV, Å, elementary charge, V/Å).

Build [native.cpp](native.cpp) as a C++20 executable named `mirrors`
linked to `atomiverse` in an FP64 build with MD, potentials, neighbor
lists and KSPACE enabled. It constructs the concrete CPU components
directly, builds the driver and calls `ATV::cpu::Evaluate::run(Frame&)`.
It reads forces by tag independently of the molpy conversion and Python
parameter mirrors. From the repository root with matching molpy and
extension versions, run the CPU comparison or add CUDA as shown below.

```sh
case_dir=regressions/forcefield/evaluate-mirrors
ATV_LOG_LEVEL=off ./mirrors > native.jsonl
ATV_LOG_LEVEL=off python "$case_dir/evaluate.py" native.jsonl
ATV_LOG_LEVEL=off python "$case_dir/evaluate.py" native.jsonl cuda
```

Each path must supply all 14 unique finite records. The replay also
compares the difference between the two screened records. Compare each
scalar at 1e-8 relative to LAMMPS and 1e-9 between each pair of native
CPU, Python CPU and Python CUDA results, with zero absolute tolerance.
The zero field virials must be exactly zero. The negative control changes
the first bond stiffness from 3.2 to 3.3 and must disagree with the bond pin.
The coarse PME record tests convergence and is excluded from the final
external tolerance. Both controls are included in backend parity.

## Input provenance and observables

Paths below are relative to `tools/lammps_oracle/`. The style and coefficient
commands in `pin_evaluate_mirrors.py` complete the two templated decks.
The cited LAMMPS source paths are relative to `src/` at the tag above.

* `inputs/radial/in.dimer` gives the oblique Born pair. In
  `pair_born.cpp`, `PairBorn::init_one` and `compute` use
  \(A e^{(\sigma-r)/\rho}-C/r^6+D/r^8\) minus its cutoff value.
* `inputs/evaluate_mirrors/in.chain` isolates each bonded style on four
  sites. The `compute` methods in `MOLECULE/bond_harmonic.cpp`,
  `angle_harmonic.cpp` and `angle_cosine.cpp` use two types per deck.
  The harmonic coefficients multiply the squared displacements directly.
  The Python input converts degrees to radians. The cosine term is
  \(K(1+\cos\theta)\). In `MOLECULE/dihedral_multi_harmonic.cpp`,
  `DihedralMultiHarmonic::compute` uses all five coefficients in ascending
  powers of the torsional cosine.
* The dimer field decks use `fix_efield.cpp`, `FixEfield::post_force`
  and `compute_scalar`. Both atoms have nonzero image flags. With energy
  enabled and virial disabled, \(F_i=q_i E\) in both unit systems and
  \(U=-\sum_i F_i\cdot(r_i+H n_i)\).
* `pin_screened_walk.replay` reads `inputs/screened_walk/screened_walk.in`
  and its four-site data. See the [shell pins](../pcff-nemd/REFERENCE.md#four-atom-screened-walk).
  `KSPACE/pair_lj_cut_coul_long.cpp`, `PairLJCutCoulLong::compute`,
  independently scales LJ and subtracts the excluded fraction of the bare
  Coulomb interaction from the screened pair. The totals compare Ewald
  with order-six PPPM at the same split. Subtracting ordinary from scaled
  cancels the common reciprocal contribution on each side.

## Reciprocal-space isolation

The second dimer separation exceeds the real cutoff of 3. The charges
are +1 and −1 in a periodic cube of side 12. The split parameter is 0.35.
In `KSPACE/pppm.cpp`, `PPPM::make_rho`, `compute_gf_ik`, `poisson_ik`
and `fieldforce_ik` use the centered mesh and ik differentiation. The
explicit 32³ mesh and spacing 0.375 both target the same order-six pin.

For smooth PME the external target is the converged direct reciprocal sum
from `KSPACE/ewald.cpp`, `Ewald::compute` and `eik_dot_r`. In LJ units,
with \(S(k)=\sum_j q_j e^{i k\cdot r_j}\), the energy is

\[
\frac{2\pi}{V}\sum_{k\ne0}
\frac{e^{-k^2/(4\alpha^2)}}{k^2}|S(k)|^2
-\frac{\alpha}{\sqrt{\pi}}\sum_j q_j^2 .
\]

The net-charge term vanishes. Raising each Ewald mode limit from 8 to 12
changes no component by more than 1e-12 relative. Smooth PME replaces
the structure factors with an FFT of B-spline deposited charges, corrects
the spline response in the influence function and differentiates the
interpolation weights for forces. For order p and M mesh points this costs
O(N p³ + M log M). Refining spacing 0.75 to 0.25 and order 6 to 10
reduces the largest relative force error from 8.39e-5 or less to below
6e-14 in the CPU replay. Registration uses the existing solvers unchanged.
