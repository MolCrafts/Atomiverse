# Regressions

End-to-end checks against the laws of physics. They run complete calculations
through the public Python interface and compare them with a principle, never with
the output of another program. Reference numbers belong to the unit tests in
`tests/` and `python/tests/`.

```sh
python3 .github/check.py regressions   # builds what is needed
python -m pytest regressions         # with atomiverse installed
```

One principle, one file:

| File | Principle |
|---|---|
| `test_conservation.py` | a trajectory without a thermostat keeps energy and momentum; half the step gives a quarter of the energy error |
| `test_force.py` | the force is the negative gradient of the energy |
| `test_stress.py` | the virial is the negative derivative of the energy by the strain |
| `test_symmetry.py` | translation, rotation and the exchange of equal atoms change nothing; net force and torque are zero |
| `test_size_consistency.py` | twice the matter has twice the energy |
| `test_variational.py` | more freedom in the wave function never raises the energy |
| `test_ensemble.py` | a sampler gives the exact mean and variance of its ensemble |
| `test_vibration.py` | the Hessian is symmetric, is the derivative of the forces and leaves rigid motions free |

## Adding a method

Add one row; write no new file and no new check.

- **Energy, force, stress, symmetry, size:** a `Method` row in `catalog.py` names the
  system, the call and the principles that the method claims. All files that state
  these principles pick it up. Systems are in `systems.py`; use one that is there.
  `strain` names the strains a stress is tested with, `grid` what a real-space grid
  adds to the errors. Use `_PAIRS` for force fields that set a neighbor list.
  Keep each system factory deterministic. Force, symmetry, size and Hessian tests
  share the read-only starting result for each method's default system in one pytest
  session. Each displaced, rotated, permuted or doubled system gets a fresh calculation.
- **Dynamics, samplers, energy ladders, Hessians:** a row in the list `ROWS` of the file.
  Conservation has one row for each *kind* of dynamics, not one for each method:
  `test_force.py` already shows that the forces of a method fit its energy.

A new file needs a principle that is not in the table.

## Rules

- A tolerance follows from the numerical method: step size, SCF threshold, grid,
  statistical error. Never widen it until a method passes.
- A row fits in a few seconds on one core. Take the smallest system that shows the effect.
- The start is away from every minimum and symmetry, where a wrong force would be zero too.
