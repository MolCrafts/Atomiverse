# Fixed-step steepest descent

Let u = r − (5,5,5) Å. For diagonal A in eV/Å² the well has
E = uᵀAu/2 and F = −Au. Each mobile atom moves by sF, where
s = α × velocity_impulse.scale() / mass. The initial force is evaluated
before the first move. The directional derivative summed over mobile
atoms is −Σ s|F|², negative unless all mobile forces vanish. A positive
bound D multiplies each nonzero step by min(1, D/|sF|), preserving its
direction. Updates and force measurements take linear work, with constant
extra storage per thread. No line search or previous direction is used.

For an uncapped step, uⱼ(t) = (1 − sAⱼⱼ)ᵗ uⱼ(0). A displaced component
loses energy for 0 < sAⱼⱼ < 2, alternates at 2 and grows above 2.

- Anisotropic A = diag(1,2,3), s = 1/4 and u(0) = (1,1/2,1)
  give (3/4,1/4,1/4) then (9/16,1/8,1/16).
- For A = I and s = 1 the isotropic and stationary cases both reach
  the exact center after one move.
- The bounded case uses A = I, s = 1, D = 1/4 Å. Starting one Å
  along x leaves offsets 3/4 and 1/2 Å.
- With A = I and s = 3 the same start gives offsets −2 and 4 Å.
  The energies are 1/2, 2 and 8 eV. Both uphill steps are accepted.
  As in Fletcher–Reeves, CUDA divides force ticks by the original
  scale to preserve a unit force exactly in FP64. Multiplying by its
  rounded reciprocal would give 0.99999999999999989.

## OpenMM Reference

Regenerate [the printed records](openmm.jsonl) from the repository root.

```sh
python -B tools/openmm_oracle/pin_fr_cg.py tools/openmm_oracle/inputs/sd.json
```

OpenMM 8.6.1.dev-b399af4 evaluates the prescribed positions.
In platforms/reference/src/ReferenceKernels.cpp,
ReferenceCalcCustomExternalForceKernel::initialize uses Lepton to
differentiate the energy. Its execute method uses
SimTKReference/ReferenceCustomExternalIxn.cpp, calculateForce, to
accumulate negative derivatives. One eV per particle is 96.48533212331002
kJ/mol and one Å is 0.1 nm. The external well supplies no cell virial.

Compile minimize.cpp as C++20 and as CUDA against atomiverse. Each
budget starts with a fresh unit-mass Frame in metal units. The client
divides the specified s by the metal acceleration conversion to set α.
Compare case, step and coordinates exactly against the records in order.
Require exact zeros and relative error ≤ 1e−9
for each nonzero energy and force component against OpenMM and between
backends in FP64. Changing the mass to 2 without changing α must fail
at anisotropic step 1.

For reactions and all six virial components run the
[fixed-atom client](../fixed-atom/REFERENCE.md) in both languages.
Both anchor systems use α = 9 and mass 12 in reduced units (s = 3/4).
Apply the original fixed-atom tolerances and require force_converged.

For either executable named `sd`, check every printed state in order
from the repository root. The checker rejects missing and extra states.

```sh
./sd | python -B regressions/minimizer/sd/check.py
```

With the Python package and molpy installed, run the public replay
from the repository root.

```sh
python -B regressions/minimizer/sd/replay.py
python -B regressions/minimizer/sd/replay.py --device cuda
```

Three unit-mass particles share a fixed anchor at the well center. Each
starts displaced along just one axis and its zero-rest-length spring has
K = Aⱼⱼ/2. This reproduces the three independent force components and their
total energy in reduced units. Only x moves in the capped case, so clipping
also matches the single-particle well. The replay checks the same trajectory
records, then both coupled and independent anchor minima, including images,
reaction forces and the extensive virial Σ rᵢ ⊗ Fᵢ from the pinned states.

Both anchor decks run with and without a 1/32 displacement bound. For
the separate stopping check, sA = 1 and the initial offset is either zero
or one. A move removes min(1/32, offset). The energy change starts at
1e30 and first vanishes on move 2 or 33 respectively. The latter crosses
the 32-move submission boundary. The CUDA client checks the trace length
and final completed move even with a budget of 100000.

The CUDA update decodes force ticks, divides the vector by its largest
absolute component p when p > 0, and computes c = D / |F/p|. If s > c/p,
it uses c(F/p) before wrapping. This is the same projection without forming
an overflowing displacement. Fixed atoms skip the update and retain their
forces. Each thread handles one atom without an intermediate vector array.

In the coupled deck two opposing bonds leave a force as small as
2⁻⁵³. The [FP64 accumulator](../../forcefield/small-force-resolution/REFERENCE.md)
uses 42 fractional bits per coarse tick. Two deposits cost at most one
tick of rounding, 1/(2⁴² × 2³² × 964.8533212331002) < 1e-25. This
keeps the 1e-9 relative comparison even for the small residual. The
signed fractional word can hold 2²¹ coarse ticks in magnitude, down
from 2²⁵. Overflow checks and the physical force range are unchanged.
