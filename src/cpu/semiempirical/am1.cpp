#include "atomiverse/cpu/units/frame.h"
/// @file src/cpu/semiempirical/am1.cpp
#include "atomiverse/cpu/semiempirical/am1.h"

#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{

AM1::AM1(int charge, int multiplicity, bool sto6g)
    : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::AM1, charge, multiplicity), sto6g_(sto6g)
{
}

AM1::~AM1() = default;

// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a method that is solving refuses the move
AM1::AM1(AM1&& other) noexcept(false)
    : NddoMethod(static_cast<NddoMethod&&>(other)), sto6g_(other.sto6g_), engine_(std::move(other.engine_))
{
}

AM1::AM1(const AM1& other)
    : NddoMethod(static_cast<const ATV::semiempirical::NddoControls&>(other)), sto6g_(other.sto6g_)
{
}

void AM1::sync_engine_()
{
    discard_evaluation();
    engine_ = std::make_unique<NDDOSolver>(method(), charge(), multiplicity(), sto6g_);
}

void AM1::build(const cpu::Frame& reference)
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

AM1Result& AM1::calc_energy(const cpu::Frame& frame)
{
    if (!engine_ || !engine_->built())
        build(frame);
    engine_->set_controls(*this);
    auto& result = drive_(*engine_, frame);
    engine_->commit_density();
    return result;
}

AM1Result& AM1::calc_energy(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/false, /*accumulate=*/false);
    return engine_->result();
}

AM1Result& AM1::calc_forces(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/true, /*accumulate=*/false);
    return engine_->result();
}

const AM1Result& AM1::last_result() const
{
    if (!engine_)
    {
        static AM1Result empty;
        return empty;
    }
    return engine_->last_result();
}

bool AM1::built() const noexcept { return engine_ && engine_->built(); }

bool AM1::has_density() const noexcept { return engine_ && engine_->has_density(); }

void AM1::validate_nested_() const
{
    if (multiplicity() > 1)
        throw std::invalid_argument("Unrestricted AM1 requires standalone calc_energy or calc_forces");
}

void AM1::prepare(const cpu::BuildContext& qm_ctx)
{
    validate_nested_();
    // Repeated parent passes must not erase the last accepted guess.
    // scf_prepare validates/rebuilds changed atom identities at evaluation.
    if (!built())
        build(qm_ctx.frame);
}

void AM1::publish(cpu::Frame& frame, bool forces_requested, bool accumulate)
{
    if (!engine_ || !engine_->built())
        build(frame);
    engine_->set_controls(*this);
    publish_(*engine_, frame, forces_requested, accumulate);
}

void AM1::evaluate(const cpu::LaunchContext& qm_ctx)
{
    // Private QM frame: overwrite energy/forces.
    publish_in_context_(qm_ctx, /*accumulate=*/false);
}

void AM1::reset_history()
{
    discard_evaluation();
    clear_results_();
    if (engine_)
        engine_->reset_history();
}

const NDDOSystem& AM1::system() const
{
    if (!engine_)
        throw std::runtime_error("AM1::system before build");
    return engine_->system();
}

const NDDOScfState& AM1::state() const
{
    if (!engine_)
        throw std::runtime_error("AM1::state before build");
    return engine_->state();
}

} // namespace ATV::cpu::semiempirical
