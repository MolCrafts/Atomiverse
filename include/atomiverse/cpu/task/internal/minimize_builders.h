/// @file cpu/task/internal/minimize_builders.h
/// @brief Typed Minimize params -> the components and criterion they mirror.
///
/// The constructor takes the arguments it has, the setters take the rest, so a
/// value that is out of range is rejected here and not at launch.
///
/// They are declared functions rather than inline blocks because each has THREE
/// call sites — the launcher replay's explicit binding and its categorical
/// setter (`src/cpu/task/task_materializer.cpp`), plus the Python handle's
/// `set_optimizer` (`python/src/bindings/bind_minimizer.cpp`) — and a knob
/// reaching only some of them would be invisible until a launcher run diverged
/// from a hand-built or a Python-built one. `LBFGSParams` and `CGParams` need
/// no builder: their fields ARE the constructor arguments.
///
/// `internal`, not public API: these are params-mirror-to-component factories,
/// which the public C++ surface does not have — a user constructs
/// `cpu::minimizer::FIRE` and calls its setters.
#pragma once

#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "atomiverse/cpu/minimize/cell_relax.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/joint_cell_relax.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/triclinic_cell_relax.h"
#include "atomiverse/cpu/task/task_spec.h"

namespace ATV::cpu::task::internal
{

/// @brief Build a `FIRE` with all eight parameters.
/// @param p Typed FIRE params (pseudo-timesteps [fs], mixing and caps).
/// @return Optimizer ready for any registration path.
cpu::minimizer::FIRE tuned_fire(const FIREParams& p);

/// @brief Build an `IsotropicCellRelax` with its target and cell step.
/// @param p Typed isotropic relax params (pressure [eV/Å³], gains).
/// @return Optimizer ready for any registration path.
cpu::minimizer::IsotropicCellRelax tuned_isotropic_cell_relax(const IsotropicCellRelaxParams& p);

/// @brief Build an `AnisotropicCellRelax` with its target, cell step and axes.
/// @param p Typed orthorhombic relax params (pressure [eV/Å³], gains, mask).
/// @return Optimizer ready for any registration path.
cpu::minimizer::AnisotropicCellRelax tuned_anisotropic_cell_relax(const AnisotropicCellRelaxParams& p);

/// @brief Build a `TriclinicCellRelax` with its strain step.
/// @param p Typed full-cell relax params (strain gain, cap, modulus).
/// @return Optimizer ready for any registration path.
cpu::minimizer::TriclinicCellRelax tuned_triclinic_cell_relax(const TriclinicCellRelaxParams& p);

/// @brief Build a `JointIsotropicRelax` with its target, atom step and cell step.
/// @param p Typed joint relax params (pressure [eV/Å³], atom step [Å], gains).
/// @return Optimizer ready for any registration path.
cpu::minimizer::JointIsotropicRelax tuned_joint_isotropic_relax(const JointIsotropicRelaxParams& p);

/// @brief Attach the task's single stop policy to the minimizer.
///
/// `Minimize::install_defaults` supplies its own `ForceConverged` only when no
/// criterion was added, so naming one here replaces it — which is the whole
/// point of the criterion variant: a variable-cell run terminates on pressure or
/// stress, never on forces.
///
/// The criterion is CONSTRUCTED here, so its own invariants (`ptol > 0`,
/// `stol > 0`, at least one unmasked axis) throw at this call rather than at
/// `build()` — which is what lets the Python handle report them at the
/// `add_criterion(...)` line that caused them.
///
/// @param driver    Target minimizer driver, still unbuilt.
/// @param criterion The typed stop policy carried by the `MinimizeTask`.
void add_minimize_criterion(minimizer::Minimize& driver, const MinimizeCriterionParams& criterion);

} // namespace ATV::cpu::task::internal
