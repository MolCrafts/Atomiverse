# Regressions

End-to-end checks against the laws of physics. They run complete calculations
through the public Python interface and compare them with a principle, never with
the output of another program. Reference numbers belong to the unit tests in
`tests/` and `python/tests/`.

```sh
python3 .github/check.py regressions   # builds what is needed
python -m pytest regressions           # with atomiverse installed
python3 regressions/suite.py status    # every case and its roadmap row
```

## The unit

The smallest unit is a **case**: one method on one small system, or one kind of
dynamics, sampler, energy ladder or Hessian. A **principle** is applied to a case,
which makes one pytest test, such as `test_force.py::…[potentials.lj]`. A test
makes one or more **checks**, each a number and the bound it must stay below.

A case is called `AREA.NAME`. The area is the module of `atomiverse` that is under
test and follows from the first `ATV_BUILD_*` flag of the row; `NAME` is the `name` of
the row, in lower case with hyphens. `suite.csv` has one row per case:

| Column | Meaning |
|---|---|
| `case` | the name, as pytest prints it |
| `roadmap` | the capability it covers, `PAGE/ID` as `molci roadmap find` prints it; empty if the roadmap has none |

`suite.py check` runs at every commit and refuses a malformed name, a name that is there
twice and an unknown roadmap row. `test_suite.py` fails if a case is missing in
`suite.csv` or has no regression.

## The principles

One principle, one file:

| File | Principle |
|---|---|
| `test_conservation.py` | a trajectory without a thermostat keeps energy and momentum; half the step gives a quarter of the energy error. With rescaling, include heat removed by the bath in the energy balance |
| `test_electrode_response.py` | two Gaussian plates at fixed potentials follow the analytic charge response and its lagged covariance as an ion moves between them |
| `test_force.py` | the force is the negative gradient of the energy |
| `test_stress.py` | the virial is the negative derivative of the energy by the strain |
| `test_symmetry.py` | translation, rotation and the exchange of equal atoms change nothing; net force and torque are zero |
| `test_size_consistency.py` | twice the matter has twice the energy |
| `test_variational.py` | more freedom in the wave function never raises the energy |
| `test_ensemble.py` | a sampler gives the exact mean and variance of its ensemble |
| `test_vertical_gaps.py` | computing vertical ionization or attachment energies leaves the parent state unchanged |
| `test_vibration.py` | the Hessian is symmetric, is the derivative of the forces and leaves rigid motions free |

CTest exercises these public C++ interfaces in the HF build.

| C++ case | Principle |
|---|---|
| [Lowdin](../integration/lowdin_ecp.cpp) | The retained AuH populations conserve charge and have zero spin after changing the ECP selection. |
| [SphericalCube](../integration/spherical_cube.cpp) | The H2 density integrates to two electrons and equals twice the squared occupied orbital on a grid in Bohr. |

## Adding a method

Add one file with its row to `methods/` and its name to `suite.csv`. Reuse the existing
test file and checks.

- **Energy, force, stress, symmetry, size:** a `Method` row in the list `METHODS` of a file
  in `methods/` names the system, the call and the principles that the method claims.
  `catalog.py` collects these files by itself, so two new methods never change the same
  file. What several files need is in `model.py`. All files that state
  these principles pick it up. Systems are in `systems.py`; use one that is there.
  `strain` names the strains a stress is tested with, `grid` what a real-space grid
  adds to the errors. Use `_PAIRS` for force fields that set a neighbor list.
  Keep each system factory deterministic. Force, symmetry, size and Hessian tests
  share the read-only starting result for each method's default system in one pytest
  session. Each displaced, rotated, permuted or doubled system gets a fresh calculation.
- **Samplers:** add a `Sampler` to `ROWS` in the matching module under `ensemble/`.
  For a new family, add a module and include its rows in `ensemble/rows.py` in collection order.
  The shared moment checks stay in `test_ensemble.py`.
- **Dynamics, energy ladders, Hessians:** a row in the list `ROWS` of the file.
  Conservation has one row for each *kind* of dynamics, not one for each method:
  `test_force.py` already shows that the forces of a method fit its energy.

A new test file needs a principle that is not in the table.

## Results

`python -m pytest regressions --results out.json` writes every check, and
`python3 regressions/suite.py status out.json` shows for each case and principle how much
of its bound the tightest check used: 100 % is the limit. The file is not committed.

| Key | Meaning |
|---|---|
| `schema`, `end_unix_s` | `atomiverse.regression-result/1`, and when the run ended |
| `results[]` | one per test: `case`, `principle` (its file), `status` (`ok`, `wrong_answer`, `error`, `skipped`), `reason`, `seconds`, `checks` |
| `checks[]` | the form of `atomiverse.perf-result/2` of the benchmarks: `name`, `kind`, `value`, `bound`, `unit`, `pass`, `justification` |

A principle states every check through the `check` fixture, `check(name, value, bound, unit)`,
which records the number and fails the test above the bound.

## Rules

- A tolerance follows from the numerical method: step size, SCF threshold, grid,
  statistical error. Never widen it until a method passes.
- A row fits in a few seconds on one core. Take the smallest system that shows the effect.
- The start is away from every minimum and symmetry, where a wrong force would be zero too.
