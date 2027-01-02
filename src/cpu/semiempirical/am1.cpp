/// @file src/cpu/semiempirical/am1.cpp
#include "atomiverse/cpu/semiempirical/am1.h"

#include <stdexcept>

namespace ATV::cpu::semiempirical
{

AM1::AM1(int charge, int multiplicity, bool sto6g)
    : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::AM1, charge, multiplicity), sto6g_(sto6g)
{
}

AM1::~AM1() = default;

// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a method that is solving refuses the move
AM1::AM1(AM1&& other) noexcept(false) : NddoMethod(static_cast<NddoMethod&&>(other)), sto6g_(other.sto6g_) {}

AM1::AM1(const AM1& other)
    : NddoMethod(static_cast<const ATV::semiempirical::NddoControls&>(other)), sto6g_(other.sto6g_)
{
}

void AM1::build(const cpu::Frame& reference) { rebuild_(reference, sto6g_); }

AM1Result& AM1::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame whole(frame);
    return calc_energy(whole);
}

AM1Result& AM1::calc_energy(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/false, /*accumulate=*/false);
    return engine()->result();
}

AM1Result& AM1::calc_forces(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/true, /*accumulate=*/false);
    return engine()->result();
}

const AM1Result& AM1::last_result() const
{
    if (!engine())
    {
        static AM1Result empty;
        return empty;
    }
    return engine()->last_result();
}

bool AM1::built() const noexcept { return engine() != nullptr && engine()->built(); }

bool AM1::has_density() const noexcept { return engine() != nullptr && engine()->has_density(); }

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
    if (!built())
        build(frame);
    engine()->set_controls(*this);
    publish_(*engine(), frame, forces_requested, accumulate);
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
    if (engine())
        engine()->reset_history();
}

const NDDOSystem& AM1::system() const
{
    if (!engine())
        throw std::runtime_error("AM1::system before build");
    return engine()->system();
}

const NDDOScfState& AM1::state() const
{
    if (!engine())
        throw std::runtime_error("AM1::state before build");
    return engine()->state();
}

} // namespace ATV::cpu::semiempirical
