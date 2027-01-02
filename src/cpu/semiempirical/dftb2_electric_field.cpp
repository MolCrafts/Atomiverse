/// @file src/cpu/semiempirical/dftb2_electric_field.cpp
/// @brief Uniform electric field for molecular DFTB2.
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{

void DFTB2::set_electric_field(const std::array<double, 3>& field)
{
    for (double component : field)
    {
        if (!std::isfinite(component))
            throw std::invalid_argument("DFTB2: electric field components must be finite [V/Å]");
    }
    if (range_separation_ && field != std::array<double, 3>{})
        throw std::invalid_argument("LC-DFTB does not support an electric field");
    if (field == electric_field_)
        return;
    if (range_separation_)
        throw std::invalid_argument("LC-DFTB does not support an external electric field");
    if (boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB2: a uniform electric field needs boundary=cluster");
    electric_field_ = field;
    reset_predictor();
    invalidate_results();
}

} // namespace ATV::cpu::semiempirical
