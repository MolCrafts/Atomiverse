#include "atomiverse/cpu/units/frame.h"
/// @file src/cpu/semiempirical/pm3.cpp
#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include <utility>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{
PM3::PM3(int charge, int multiplicity) : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::PM3, charge, multiplicity)
{
}

PM3::~PM3() = default;

// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a method that is solving refuses the move
PM3::PM3(PM3&& other) noexcept(false) : NddoMethod(static_cast<NddoMethod&&>(other)), engine_(std::move(other.engine_))
{
}

void PM3::sync_engine_()
{
    discard_evaluation();
    engine_ = std::make_unique<NDDOSolver>(method(), charge(), multiplicity());
}
void PM3::build(const cpu::Frame& reference)
{
    if (units::needs_conversion(reference, "electronic"))
    {
        auto native = units::convert(reference, "electronic");
        build(native);
        return;
    }
    sync_engine_();
    engine_->build(reference);
}
PM3Result& PM3::calc_energy(const cpu::Frame& frame)
{
    if (!engine_ || !engine_->built())
        build(frame);
    engine_->set_controls(*this);
    auto& result = drive_(*engine_, frame);
    engine_->commit_density();
    return result;
}
PM3Result& PM3::calc_energy(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/false, /*accumulate=*/false);
    return engine_->result();
}

PM3Result& PM3::calc_forces(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/true, /*accumulate=*/false);
    return engine_->result();
}

void PM3::prepare(const cpu::BuildContext& qm_ctx)
{
    // Repeated parent passes must not erase the last accepted guess.
    // scf_prepare validates/rebuilds changed atom identities at evaluation.
    if (!built())
        build(qm_ctx.frame);
}

void PM3::publish(cpu::Frame& frame, bool forces_requested, bool accumulate)
{
    if (!engine_ || !engine_->built())
        build(frame);
    engine_->set_controls(*this);
    publish_(*engine_, frame, forces_requested, accumulate);
}

void PM3::evaluate(const cpu::LaunchContext& qm_ctx) { publish_in_context_(qm_ctx, /*accumulate=*/false); }

void PM3::reset_history()
{
    discard_evaluation();
    clear_results_();
    if (engine_)
        engine_->reset_history();
}
const PM3Result& PM3::last_result() const
{
    if (!engine_)
    {
        static const PM3Result empty = [] {
            PM3Result result;
            result.method = ATV::semiempirical::SemiEmpiricalMethod::PM3;
            return result;
        }();
        return empty;
    }
    return engine_->last_result();
}
bool PM3::built() const noexcept { return engine_ && engine_->built(); }
bool PM3::has_density() const noexcept { return engine_ && engine_->has_density(); }
} // namespace ATV::cpu::semiempirical
