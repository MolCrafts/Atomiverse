/// @file src/cpu/semiempirical/rm1.cpp
#include "atomiverse/cpu/semiempirical/rm1.h"
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
RM1::RM1(int charge, int multiplicity) : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::RM1, charge, multiplicity)
{
}

RM1::~RM1() = default;

// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a method that is solving refuses the move
RM1::RM1(RM1&& other) noexcept(false) : NddoMethod(static_cast<NddoMethod&&>(other)) {}

void RM1::build(const cpu::Frame& reference) { rebuild_(reference); }

RM1Result& RM1::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame whole(frame);
    return calc_energy(whole);
}
RM1Result& RM1::calc_energy(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/false, /*accumulate=*/false);
    return engine()->result();
}

RM1Result& RM1::calc_forces(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/true, /*accumulate=*/false);
    return engine()->result();
}

void RM1::prepare(const cpu::BuildContext& qm_ctx)
{
    // Repeated parent passes must not erase the last accepted guess.
    // scf_prepare validates/rebuilds changed atom identities at evaluation.
    if (!built())
        build(qm_ctx.frame);
}

void RM1::publish(cpu::Frame& frame, bool forces_requested, bool accumulate)
{
    if (!built())
        build(frame);
    engine()->set_controls(*this);
    publish_(*engine(), frame, forces_requested, accumulate);
}

void RM1::evaluate(const cpu::LaunchContext& qm_ctx) { publish_in_context_(qm_ctx, /*accumulate=*/false); }

void RM1::reset_history()
{
    discard_evaluation();
    clear_results_();
    if (engine())
        engine()->reset_history();
}
const RM1Result& RM1::last_result() const
{
    if (!engine())
    {
        static RM1Result empty;
        return empty;
    }
    return engine()->last_result();
}
bool RM1::built() const noexcept { return engine() != nullptr && engine()->built(); }
bool RM1::has_density() const noexcept { return engine() != nullptr && engine()->has_density(); }
const NDDOSystem& RM1::system() const
{
    if (!engine())
        throw std::runtime_error("RM1::system before build");
    return engine()->system();
}
const NDDOScfState& RM1::state() const
{
    if (!engine())
        throw std::runtime_error("RM1::state before build");
    return engine()->state();
}
} // namespace ATV::cpu::semiempirical
