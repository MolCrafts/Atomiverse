# Extending the CPU Subsystems

What file to create, what to inherit, how to register it and how to test it, for three
extensions that sit at different places:

1. **an MD integrator** — a Component of the `cpu::md::MD` preset;
2. **a minimizer** — a Component of the `cpu::minimizer::Minimize` preset;
3. **an SCF mixer** — an `internal::` helper that a method owns and a setting selects.

The reasons behind the loop node and its presets are in [CPU Internals](cpu-internals.md),
the general steps in [Extending Components](extending-components.md).

## Case 1: Adding an MD Integrator

The example is the Beeman scheme, which users should pick exactly as they pick
`VelocityVerlet`.

**Where it lives.** `include/atomiverse/cpu/dynamics/beeman.h` and
`src/cpu/dynamics/beeman.cpp`: its phase enum is `md::Phase`, so it belongs to MD.

**The skeleton.** Inherit the kind (`Integrator`), publish the timestep, and declare the
phases:

```cpp
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::md
{

/// @brief Beeman integrator.
class Beeman : public cpu::Integrator, public cpu::TimestepProvider
{
  public:
    /// @param dt Timestep [run time].
    explicit Beeman(double dt);

    [[nodiscard]] std::string name() const override { return "beeman"; }
    [[nodiscard]] const cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    [[nodiscard]] double timestep() const override { return dt_; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }
    void build(const cpu::BuildContext& ctx) override; // allocates the previous forces
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    double dt_;
    std::vector<double> fx_prev_, fy_prev_, fz_prev_;
};

} // namespace ATV::cpu::md
```

- **Bindings.** `sim.set_integrator(Beeman{dt})` reads `default_bindings()`, so the user does
  not think about phases. A component whose phase the user must choose declares none and is
  registered with `sim.on(phase).add(...)`.
- **State.** The forces of the previous step are derived data: they live on the component, not
  on the Frame. Allocate them in `build()`, never in `launch()`. Rows move at a neighbor
  rebuild, so data kept per atom must follow the atom's tag.
- **Validation.** `cpu::md::MD::validate_components` requires an `Integrator`. The driver
  needs no change.

**Tests.** `tests/cpu/dynamics/test_beeman.cpp`, next to `test_velocity_verlet.cpp`: launch
one phase on a few atoms and compare the new positions and velocities with the formula;
check that the constructor refuses a bad timestep. Conservation of energy over a trajectory
is a row in `regressions/test_conservation.py`, only if no row covers this kind of dynamics.

## Case 2: Adding a Minimizer

The worked example is `cpu::minimizer::FIRE`
([`fire.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/minimize/fire.h),
`src/cpu/minimize/fire.cpp`), which stands beside `LBFGS` and `CG`.

- **Kind and phases.** It inherits `cpu::Optimizer` and binds to `search_direction` and
  `convergence_check` of `minimizer::Phase`.
- **Parameters.** The defaults are those of the paper. A setter takes the values that belong
  together and checks them: `set_timestep`, `set_acceleration`, `set_velocity_mixing`,
  `set_max_step`. The largest timestep follows from the first one unless it is given.
- **State.** Its velocity is not the velocity of the atoms, so it lives on the component and
  not in the `kAtom_v*` columns.
- **It does not judge itself.** It has no tolerance and no `converged()`. At
  `convergence_check` it measures and publishes into `ctx.runtime.loop.metrics`:

```cpp
if (ATV::ConvergenceMetrics* m = ctx.runtime.loop.metrics) {
    m->energy            = e;
    m->max_force         = fmax;
    m->rms_force         = frms;
    m->max_displacement  = dmax;
    m->rms_displacement  = drms;
    m->energy_change     = std::abs(e - energy_prev_);
    m->has_displacement  = has_prev_;   // no previous geometry on the first step
}
```

A `Criterion` decides whether these numbers mean "converged". `Minimize` attaches
`cpu::ForceConverged` unless the user adds one: maximum and RMS force, maximum and RMS
displacement and the energy change must all be small enough. Other tolerances are
`opt.add_criterion(cpu::ForceConverged{0.01})`; the answer is `opt.converged()` and
`opt.stop_reason()`.

**Tests.** `tests/cpu/minimize/test_fire.cpp` launches single steps on forces written by
hand and checks each rule: growth of the timestep, decay of the mixing, restart at
non-positive power, the step limit, and the published metrics. No test runs a minimization.

## Case 3: Adding an SCF Mixer

**Where it lives.** A mixer is not a Component: it has no bindings and never enters a Plan. It
is a helper under
[`cpu/scf/internal/`](https://github.com/MolCrafts/Atomiverse/tree/dev/include/atomiverse/cpu/scf/internal),
in the namespace `cpu::scf::internal`; `ediis_adiis.h` there and `DIISMixer` in
`cpu/linalg/internal/diis_mixer.h` are the examples.

The Component is the stage that calls it. The stages of the SCF loop
(`fock → mix → diagonalize → density → check`,
[`cpu/scf/stages/`](https://github.com/MolCrafts/Atomiverse/tree/dev/include/atomiverse/cpu/scf/stages))
belong to the method, and their sequence is fixed. The user selects the algorithm inside a
stage with a setting of the method:

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_mixer(cpu::scf::MixerKind::ADIIS_CDIIS);
rhf.calc_energy(frame);
```

A new mixer is therefore one enumerator of `MixerKind` (`cpu/scf/scf_enums.h`), one private
member of `MixStage`, and one branch in `MixStage::launch`. If it is better than an old one in
every case, delete the old one.

**Tests.** `tests/cpu/scf/internal/test_<name>.cpp`, for the header of the same name: feed it a
short series of Fock and error matrices with a known answer. That two mixers reach the same
energy is an end-to-end check and does not go to `tests/`.

Public headers (`cpu/evaluate/evaluate.h`, `cpu/dynamics/md.h`, `cpu/minimize/lbfgs.h`) must
not include from `cpu/scf/internal/`; tests may.

## Choosing Where Your Extension Belongs

1. **Does it run in a phase that the user can see** (force, integrate, search_direction,
   end_of_step, …)? Then it is a Component: inherit the kind, declare the bindings, plug it
   into the existing driver. Otherwise it is a helper: put it in the `internal/` directory of
   the method that owns the loop, and make it a member of the stage that calls it.
2. **Does it change when the loop stops, or whether an iteration counts?** The first is a
   `cpu::Criterion` (`add_criterion`), the second a `cpu::OutcomePolicy` (`set_outcome`).
   Neither is a driver class. Only a new sequence of stages justifies one.
3. **Does it cross the host/device boundary?** Then read [Architecture](architecture.md): the
   answer is an `AsyncConsumer` of the shared capture buffer.

## Documentation

A new component needs the API comments of its header, its row in the
[roadmap](../roadmap/index.md) (`molci roadmap`), and a sentence in the tutorial chapter of its
subject.
