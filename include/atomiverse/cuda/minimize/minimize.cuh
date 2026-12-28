/// @file cuda/minimize/minimize.cuh
/// @brief cuda::minimizer::Minimize — the CUDA energy-minimizer preset.
///
/// `Minimize` is the single user-facing CUDA minimizer: a
/// `cuda::Driver<minimizer::Phase>` that owns a `run(frame, max_iter)` loop and a
/// build-time `validate_components()` contract (≥ 1 `Optimizer` and ≥ 1
/// plugin that `provides_energy()` or `provides_force()`).
///
/// There is no `cuda::OptimizeDriver` category above it any more. "Stop when converged"
/// is not a *kind of driver*, it is a **policy**: `install_defaults()` attaches a
/// `cuda::ForceConverged` handler when the user attached none, and the user can replace
/// it — tighten the tolerances, add a NaN guard, compose both — without touching a
/// driver class or an optimizer:
///
/// @code{.cpp}
///   cuda::minimizer::Minimize min;
///   min.set_optimizer(cuda::minimizer::LBFGS{});
///   min.add_criterion(cuda::ForceConverged{/*ftol=*/1e-3});   // replaces the default
///   min.add_criterion(cuda::StopOnNaN{});                     // …and composes with it
/// @endcode
///
/// Algorithms are hot-swappable components, not driver subclasses:
/// `cuda::minimizer::SteepestDescent`, `cuda::minimizer::CG` and
/// `cuda::minimizer::LBFGS` are Optimizer components plugged in via `add()`. Each of
/// them **measures and publishes** into `ctx.runtime.loop.metrics` (via the shared
/// `cuda::minimizer::ConvCheck`) and **decides nothing** — the handler decides. This
/// mirrors `cpu::minimizer::Minimize` exactly.
///
/// The constructor adds only infrastructure components. The phase-agnostic `Zero*`
/// initializers (`cuda/md/init.cuh`) are bound explicitly to `minimizer::Phase`.
///
/// @see cuda::Driver for the loop primitives + the handler slot
/// @see cuda/driver/criterion.cuh for ForceConverged / StopOnNaN
/// @see cuda::minimizer::SteepestDescent / CG / LBFGS for the Optimizer components
/// @see minimizer::Phase for the minimizer phase sequence
#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/minimize/cell_relax.cuh"
#include "atomiverse/cuda/minimize/projected_gradient.cuh"

namespace ATV::cuda::minimizer
{
namespace internal
{
struct Batch;
}

/// @brief CUDA energy-minimization preset.
///
/// Binds the phase-agnostic `Zero*` infrastructure components to
/// `minimizer::Phase::force`:
/// - ZeroForces at force phase (order -1000) — zeros fx, fy, fz.
/// - ZeroEnergy at force phase (order -999) — zeros potential energy.
/// - ZeroStress at force phase (order -998) — zeros the virial tensor.
///
/// Usage:
/// @code{.cpp}
/// cuda::minimizer::Minimize min;
/// min.set_optimizer(cuda::minimizer::SteepestDescent{0.01});
/// min.set_neighbor(cuda::NeighborList{3.0});
/// min.set_evaluator(cuda::PairLJCut{1.0, 1.0, 3.0});
/// min.build();          // install_defaults() → validate_components() → compile Plan
/// BigInt iters = min.run(frame, 500);
/// bool ok = min.converged();          // the LOOP knows — not the optimizer
/// @endcode
///
/// Inheritance: Minimize → cuda::Driver<minimizer::Phase> →
/// Driver<minimizer::Phase, cuda::device_tag>.
// NOLINTNEXTLINE(bugprone-exception-escape): a driver bound to a Runtime refuses to move.
class Minimize : public cuda::Driver<ATV::minimizer::Phase>
{
  public:
    /// @brief Construct the minimizer, binding the phase-agnostic `Zero*`
    ///        infrastructure components to `minimizer::Phase::force`.
    Minimize()
    {
        on(ATV::minimizer::Phase::force).add(ZeroForces{}, -1000);
        on(ATV::minimizer::Phase::force).add(ZeroEnergy{}, -999);
        on(ATV::minimizer::Phase::force).add(ZeroStress{}, -998);
    }

    /// @brief Iterate to convergence, or up to `max_iter` iterations.
    ///
    /// The Optimizer PUBLISHED its metrics during the step; the handlers judge them
    /// here. Neither `CG` nor `LBFGS` decides its own convergence any more — which is
    /// why a nested optimizer can no longer stop this loop.
    ///
    /// @param frame Host-resident system state; transferred H2D, minimized
    ///        on the device, retrieved D2H, updated in place.
    /// @param max_iter Iteration budget [dimensionless iteration count].
    /// @return Number of iterations actually executed (≤ `max_iter`).
    BigInt run(cpu::Frame& frame, BigInt max_iter);

    /// set_evaluator / set_neighbor / set_observer / set_record come from
    /// cuda::Driver.

    /// @brief Configure the optimization algorithm.
    template <typename O>
    Minimize& set_optimizer(O&& o)
        requires(!std::is_lvalue_reference_v<O>)
    {
        const std::string n = o.name();
        this->mount_singular_(optimizer_set_, n, "set_optimizer", nullptr,
                              [&] { this->bind_defaults(std::forward<O>(o)); });
        return *this;
    }
    template <typename O>
    Minimize& set_optimizer_ref(O& o)
    {
        this->mount_singular_(optimizer_set_, o.name(), "set_optimizer", &o, [&] { this->bind_defaults_ref(o); });
        return *this;
    }
    template <typename O>
    Minimize& set_optimizer(O&) = delete;

  protected:
    /// @brief Optimizer + energy or force plugin.
    void validate_components() const override
    {
        this->require_optimizer();
        this->require_energy_or_force();
    }

    /// @brief Attach the default termination policy, if the user attached none.
    ///
    /// A Minimize with no handler would never stop early — the optimizer publishes
    /// metrics and nobody judges them. So the PRESET supplies the policy it is
    /// a preset for. It contributes a default, not a semantics: textbook
    /// tolerances, overridden wholesale with
    /// `min.add_criterion(cuda::ForceConverged{ftol, …})` before `build()`. Same rule and
    /// same defaults as `cpu::minimizer::Minimize`.
    void install_defaults() override
    {
        if (!this->has_convergence_criterion())
            this->add_criterion(cuda::ForceConverged{});
        const auto s = this->scan_pending_infra_();
        this->throw_if_missing_neighbor_list_(s, "cuda::minimizer::Minimize",
                                              "Add `min.set_neighbor(cuda::NeighborList{cutoff})`.");
    }

    void clear_singular_on_unfix_(std::string_view name_or_id) override
    {
        if (optimizer_set_ && *optimizer_set_ == name_or_id)
            optimizer_set_.reset();
    }

  private:
    /// The device vote of every criterion; empty for one that only the host can judge.
    std::vector<Criterion::DevicePolicy> device_policies_(internal::CellRun* cell);
    /// The mounted projected gradient, or null, after checking that it can run.
    ProjectedGradient* projected_gradient_();
    /// Prepare the device to judge the run itself.
    void arm_(internal::Batch& batch, bool retain_trace);
    /// Run on an armed device. Returns the completed iterations and whether a criterion stopped the run.
    std::pair<BigInt, bool> run_resident_(internal::Batch& batch, const std::vector<Criterion::DevicePolicy>& policies,
                                          BigInt max_iter);

    std::optional<std::string> optimizer_set_;
};

} // namespace ATV::cuda::minimizer
