/// @file src/cpu/semiempirical/dftb2_result_validation.cpp
/// @brief Finite-value checks for DFTB2 results.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <cmath>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
void DFTB2::Workspace::require_finite(bool want_forces, bool want_stress) const
{
    if (!std::isfinite(owner->energy_ev_()))
        throw std::runtime_error("DFTB2: non-finite total energy");
    for (double q : owner->last_dq_)
    {
        if (!std::isfinite(q))
            throw std::runtime_error("DFTB2: non-finite charge");
    }
    for (double q : cm5)
    {
        if (!std::isfinite(q))
            throw std::runtime_error("DFTB2: non-finite CM5 charge");
    }
    if (want_forces)
    {
        for (const auto& component : force)
        {
            for (double value : component)
            {
                if (!std::isfinite(value))
                    throw std::runtime_error("DFTB2: non-finite force");
            }
        }
    }
    if (want_stress)
    {
        for (double value : owner->last_stress_)
        {
            if (!std::isfinite(value))
                throw std::runtime_error("DFTB2: non-finite stress");
        }
    }
}

} // namespace ATV::cpu::semiempirical
