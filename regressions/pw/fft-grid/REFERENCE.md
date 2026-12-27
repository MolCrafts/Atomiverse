# Explicit FFT grid on skew Si₂

Use `pw.fft_grid = (24, 28, 30)` before calling `pw.forces(frame)` or
`pw.stress(frame)`. The entries follow the three lattice vectors in order.
Each must be even and at least the corresponding automatic dimension
(14, 14, 14 here). Only the all-zero triple selects automatic sizing.
An explicit mesh also fixes the XC quadrature. It leaves the cutoff-defined
plane-wave sphere unchanged.

From the repository root with a PW-enabled Python installation, run

```sh
PYTHONPATH=".:$PYTHONPATH" python regressions/pw/fft-grid/check.py
```

[The replay](check.py) reads the Cartesian positions and transposes the
[QE input](../../../tools/qe_oracle/inputs/pw-fft-grid/si2-skew.in) cell rows
into Frame columns. It sets `pw.fft_grid` from `nr1`, `nr2`, and `nr3` in axis
order and requires the smooth grid (`nr1s`, `nr2s`, `nr3s`) to match.
All three calls use restricted Γ-point PBE, GTH-PBE-q4,
eight electrons in four fixed-occupation bands and 8/32 Ry wave/density
cutoffs. The PW density tolerance is 1e-9 with a 200-iteration cap.
The calls to `run`, `forces` and `stress` must converge and agree in energy within 1e-9 Ha.

## External reference

Quantum ESPRESSO 7.6 pw.x converged in 34 iterations with
`conv_thr=1e-12` Ry and `diago_thr_init=1e-12`. Both mesh triples were
specified. The output reported

```text
     Dense  grid:      422 G-vectors     FFT dimensions: (  24,  28,  30)
```

[pins.jsonl](pins.jsonl) retains the printed total energy (−14.33956787 Ry),
ordered total forces and full stress tensor with output line numbers.
The [Si pseudopotential](../pbe-family/qe-inputs/si2-rks-pbesol/Si_GTH_PBE_q4.gth)
has SHA-256 `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8`.

The replay checks both the deck and pseudopotential against the archived
SHA-256 hashes before running PW.

To recapture with QE 7.6 on PATH, run from the repository root in Bash.

```bash
set -eu
D=$(mktemp -d)/oracle
mkdir -p "$D/scratch"
cp tools/qe_oracle/inputs/pw-fft-grid/si2-skew.in "$D/"
cp regressions/pw/pbe-family/qe-inputs/si2-rks-pbesol/Si_GTH_PBE_q4.gth "$D/"
(cd "$D" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pw.x -in si2-skew.in > si2-skew.out)
grep -E 'Program PWSCF|Dense +grid|convergence has been achieved|JOB DONE' "$D/si2-skew.out"
python -m tools.qe_oracle.pin_periodic_dispersion capture --decks "$D" \
  --command 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pw.x -in si2-skew.in' \
  --output "$D/pins.jsonl"
cat "$D/pins.jsonl"
```

## Comparison and limits

The absolute limits are 1e-5 Ha for each energy, 1e-4 Ha/Bohr per force
component and 2e-3 eV/Å³ per compression-positive stress component
(xx, yy, zz, xy, xz, yz). The replay prints signed PW minus QE differences
and maximum absolute errors. It converts eV/Å to Ha/Bohr without removing
any net force. QE subtracts the mean force in
[forces.f90](https://github.com/QEF/q-e/blob/qe-7.6/PW/src/forces.f90).

At this cutoff exchanging the first and third extents changes the results
but still passes those numerical limits. The ordered mesh assertions in
`PwSetup.SetupPwProblemAppliesExplicitGrid` distinguish that error, including
after strain. This case tests a specified mesh, not convergence with mesh size.

For restricted fixed occupations, the first and accepted Davidson solves
include an independent seed pool. Intermediate CPU sweeps may start with
the previous orbitals at the same k point. On trial sweeps the CPU uses
the smeared solver’s residual schedule before applying the guard below.
The independent pool and final band threshold return within one decade
of the working density target or on the last allowed sweep. Only such
a full check can accept convergence, guarding against band crossings.
Both backends reduce the working band threshold
from 0.1·tol to max(1e-13, 1e-4·tol) Ha when this tightens the solve.
This limits the orbital error that Pulay extrapolation carries into small
force and shear components. The SCF energy uses
the input density that generated the potential. The stopping test measures
‖ρ_out − ρ_in‖₂ before Pulay mixing, so damping a step cannot by itself
satisfy the tolerance. For explicit grids and restricted fixed occupations,
the working density threshold is min(tol, max(2e-14, 1e-4·tol)) Bohr⁻³.
The local force integrates the density against an ionic potential gradient,
so its error is linear in the density error even at stationary energy.
Compare the two FP64 replays at 1e-9 relative per
energy, force and stress component in addition to the QE limits above.

The SCF and final band solves can use a smaller FFT for the local product Vψ.
For each axis the transform length exceeds twice both the largest absolute
potential index and the largest within-sphere difference |G − G′| across
all k points. The periodic convolution therefore cannot wrap a potential
coefficient onto a different requested difference. This reduces each
transform to O(M log M) for the compact volume M. The final orbital density uses the same
compact transform because its Fourier coefficients also involve only
differences G − G′. The restricted SCF density, XC quadrature and independent
residual check retain the requested mesh.

The public replay requests energy and then both derivatives from the same
method and frame. After each SCF the solver records its existing solve key
in O(N) time and storage for N atoms. Matching geometry, species, cell
and solver settings let derivative requests use the accepted workspace
and extract final bands lazily. Changing even one grid axis invalidates
that match. Explicit runs and nested evaluations still execute the SCF.

Within each Davidson solve the nonlocal operator is constant. The solver
packs P magnetic projector components as columns of B once for each
k point. For a block of C orbitals Ψ it forms B†Ψ, scales each row by
its signed coupling D, and adds B D B†Ψ to HΨ. This sums the original
rank-one contributions in two matrix products, with O(G P C) work and
O(G P + P C) scratch for G plane waves. Reflection-symmetric real Bloch
functions use the real inner product of interleaved components. General
complex states use the Hermitian inner product. The independent residual
check still applies each projector separately.
