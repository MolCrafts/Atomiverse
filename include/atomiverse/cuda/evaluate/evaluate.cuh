/// @file cuda/evaluate/evaluate.cuh
/// @brief cuda::Evaluate — one-pass CUDA evaluator preset.
///
/// `cuda::Evaluate` runs the registered evaluator components exactly once on the current
/// `cpu::Frame` (transferred H2D, evaluated on the device, retrieved D2H) and returns —
/// no time advance, no minimization loop. "Compute one or more quantities at this
/// geometry": single-point energy, force, density, dipole, charge.
///
/// Single-point CUDA SCF energy / density workflows go here:
/// `cuda::Evaluate + cuda::scf::RHF`.
///
/// Validation rule (build-time): at least one plugin that
/// `provides_energy()`, `provides_force()` or `updates_owned_charges()`.
///
/// **No handler.** One pass is not a termination policy — there is no loop to terminate.
///
/// Inheritance: Evaluate → cuda::Driver<evaluate::Phase> →
/// Driver<evaluate::Phase, cuda::device_tag>. There is no `cuda::EvaluateDriver`
/// category in between any more — a class whose whole contribution was "loop exactly
/// once" is a *budget of one*, not a taxonomy.
///
/// @code{.cpp}
///   cuda::Evaluate eval;
///   eval.set_evaluator(cuda::scf::RHF{cpu::scf::BasisSet::STO3G});
///   eval.build();
///   eval.run(frame);            // frame.meta.get(kEnergy) [eV]
/// @endcode
///
/// @see cuda::single_point for the free-function single-evaluator helper
#pragma once

#include <exception>
#include <optional>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"

namespace ATV::cuda
{

/// @brief One-pass CUDA evaluator preset.
///
/// Categorical setters (`set_evaluator` / `set_neighbor` / `set_observer` /
/// `set_record`) come from `cuda::Driver`. Constructor binds ZeroForces /
/// ZeroEnergy / ZeroStress at `prepare`, matching `cpu::Evaluate`.
// NOLINTNEXTLINE(bugprone-exception-escape): a driver bound to a Runtime refuses to move.
class Evaluate : public Driver<ATV::evaluate::Phase>
{
  public:
    /// @brief Select the physical outputs of this evaluation.
    /// @param forces Request nuclear forces and initialize their accumulators.
    /// @param stress Request stress and initialize its accumulator.
    explicit Evaluate(bool forces = true, bool stress = true) : compute_force_(forces), compute_stress_(stress)
    {
        if (compute_force_)
            this->on(ATV::evaluate::Phase::prepare).add(ZeroForces{}, -1000);
        this->on(ATV::evaluate::Phase::prepare).add(ZeroEnergy{}, -999);
        if (compute_stress_)
            this->on(ATV::evaluate::Phase::prepare).add(ZeroStress{}, -998);
    }

    /// @brief Whether this evaluation requests nuclear forces.
    [[nodiscard]] bool compute_force() const { return compute_force_; }
    /// @brief Whether this evaluation requests system stress.
    [[nodiscard]] bool compute_stress() const { return compute_stress_; }

    /// @brief Run a single evaluation pass through the compiled Plan.
    /// @param frame Host-resident system state; transferred H2D, evaluated
    ///        on the device, retrieved D2H, updated in place.
    void run(cpu::Frame& frame)
    {
        try
        {
            setup_pass(frame);
            using driver::internal::InputGeometry;
            std::optional<InputGeometry::Snapshot> geometry;
            if constexpr (kPrecisionMode != PrecisionMode::Double)
            {
                for (auto* component : this->plan_.components())
                {
                    auto* consumer = component->as_input_geometry();
                    if (!consumer)
                        continue;
                    if (!geometry)
                        geometry.emplace(frame);
                    const auto& source = this->backend_->context().units.physical();
                    const auto native = ATV::units::PhysicalUnits::from_style("electronic");
                    consumer->upload_geometry(geometry->positions,
                                              ATV::units::Conversion(source.length(), native.length()).scale());
                }
            }
            this->backend_->context().exec.forces_requested = compute_force_;
            this->backend_->context().exec.stress_requested = compute_stress_;
            EvaluationTransaction::Scope evaluation(this->backend_->evaluation_transaction());
            step_once(0);
            teardown_pass(frame, compute_force_);
            evaluation.accept();
        }
        catch (...)
        {
            // Discard failed device results; keep the compiled plan and timing
            // configuration so the same evaluator can be retried.
            const auto failure = std::current_exception();
            if (this->backend_)
            {
                try
                {
                    this->backend_->shutdown();
                }
                catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
                {
                    // Backend attempts all releases before reporting cleanup
                    // errors. Keep the original evaluation failure as the cause.
                }
            }
            this->built_plugins_.clear();
            std::rethrow_exception(failure);
        }
    }

  protected:
    void install_defaults() override
    {
        const auto s = this->scan_pending_infra_();
        this->throw_if_missing_neighbor_list_(s, "cuda::Evaluate",
                                              "Add `eval.set_neighbor(cuda::NeighborList{cutoff})`.");
    }

    /// @brief Require an energy, force or charge source.
    void validate_components() const override
    {
        ATV::evaluate::internal::require_output(this->scan_pending_infra_(), ATV::cuda::Evaluate::throw_missing);
    }

  private:
    bool compute_force_;
    bool compute_stress_;
};

} // namespace ATV::cuda
