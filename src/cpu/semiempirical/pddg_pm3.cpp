/// @file src/cpu/semiempirical/pddg_pm3.cpp
#include "atomiverse/cpu/semiempirical/pddg_pm3.h"

#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"
#include "nddo_solver_methods.h"

namespace ATV::cpu::semiempirical
{
using ATV::semiempirical::NDDOResult;
using ATV::semiempirical::SemiEmpiricalMethod;

PDDGPM3::PDDGPM3(int charge, int multiplicity) : NddoMethod(SemiEmpiricalMethod::PDDGPM3, charge, multiplicity)
{
    if (const auto* error = internal::nddo_solver_rules(method(), charge, multiplicity).state_error)
        throw std::invalid_argument(error);
}

void PDDGPM3::build(const cpu::Frame& frame) { rebuild_(frame); }

void PDDGPM3::publish(cpu::Frame& frame, bool forces_requested, bool accumulate)
{
    if (!engine() || !engine()->built())
        build(frame);
    engine()->set_controls(*this);
    publish_(*engine(), frame, forces_requested, accumulate);
}

NDDOResult& PDDGPM3::calc_energy(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/false, /*accumulate=*/false);
    return engine()->result();
}

NDDOResult& PDDGPM3::calc_forces(cpu::Frame& frame)
{
    publish(frame, /*forces_requested=*/true, /*accumulate=*/false);
    return engine()->result();
}

const NDDOResult& PDDGPM3::last_result() const
{
    static const auto empty = [] {
        NDDOResult result;
        result.method = SemiEmpiricalMethod::PDDGPM3;
        return result;
    }();
    return engine() ? engine()->last_result() : empty;
}

bool PDDGPM3::has_density() const noexcept { return engine() != nullptr && engine()->has_density(); }

void PDDGPM3::reset_history()
{
    discard_evaluation();
    invalidate_result();
    if (engine())
        engine()->reset_history();
}
} // namespace ATV::cpu::semiempirical
