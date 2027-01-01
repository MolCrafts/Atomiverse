/// @file src/cpu/semiempirical/mndo.cpp
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"

namespace ATV::cpu::semiempirical
{
MNDO::MNDO(int charge, int multiplicity)
    : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::MNDO, charge, multiplicity)
{
}

MNDO::~MNDO() = default;

// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a method that is solving refuses the move
MNDO::MNDO(MNDO&& other) noexcept(false) : NddoMethod(static_cast<NddoMethod&&>(other)) {}

void MNDO::build(const cpu::Frame& reference) { rebuild_(reference); }

MNDOResult& MNDO::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame whole(frame);
    return calc_energy(whole);
}
MNDOResult& MNDO::calc_energy(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/false, /*accumulate=*/false);
    return engine()->result();
}

MNDOResult& MNDO::calc_forces(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/true, /*accumulate=*/false);
    return engine()->result();
}

void MNDO::prepare(const cpu::BuildContext& qm_ctx)
{
    // Repeated parent passes must not erase the last accepted guess.
    // scf_prepare validates/rebuilds changed atom identities at evaluation.
    if (!built())
        build(qm_ctx.frame);
}

void MNDO::publish(cpu::Frame& frame, bool forces_requested, bool accumulate)
{
    if (!built())
        build(frame);
    engine()->set_controls(*this);
    publish_(*engine(), frame, forces_requested, accumulate);
}

void MNDO::evaluate(const cpu::LaunchContext& qm_ctx) { publish_in_context_(qm_ctx, /*accumulate=*/false); }

void MNDO::reset_history()
{
    discard_evaluation();
    clear_results_();
    if (engine())
        engine()->reset_history();
}
const MNDOResult& MNDO::last_result() const
{
    if (!engine())
    {
        static const MNDOResult empty = [] {
            MNDOResult result;
            result.method = ATV::semiempirical::SemiEmpiricalMethod::MNDO;
            return result;
        }();
        return empty;
    }
    return engine()->last_result();
}
bool MNDO::built() const noexcept { return engine() != nullptr && engine()->built(); }
bool MNDO::has_density() const noexcept { return engine() != nullptr && engine()->has_density(); }
} // namespace ATV::cpu::semiempirical
