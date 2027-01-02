/// @file src/cpu/semiempirical/dftb2_electric_field.cpp
/// @brief External potentials for molecular DFTB2.
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <algorithm>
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

void DFTB2::set_external_potential(std::optional<std::vector<StorageReal>> potential,
                                   std::optional<std::vector<std::array<StorageReal, 3>>> gradient)
{
    if (gradient && (!potential || gradient->size() != potential->size()))
        throw std::invalid_argument("DFTB2: supply one external potential [eV] per gradient [eV/Å]");
    if (potential)
    {
        if (boundary_ != DftbBoundary::cluster)
            throw std::invalid_argument("DFTB2: external potential needs boundary=cluster");
        if (range_separation_)
            throw std::invalid_argument("LC-DFTB does not support an external potential");
        const auto finite = [](StorageReal value) { return std::isfinite(value); };
        if (potential->empty() || !std::ranges::all_of(*potential, finite))
            throw std::invalid_argument("DFTB2: supply a nonempty vector of finite external potentials [eV]");
        if (gradient)
        {
            for (const auto& row : *gradient)
            {
                if (!std::ranges::all_of(row, finite))
                    throw std::invalid_argument("DFTB2: external potential gradients must be finite [eV/Å]");
            }
        }
    }
    if (potential == external_potential_ && gradient == external_potential_gradient_)
        return;
    external_potential_ = std::move(potential);
    external_potential_gradient_ = std::move(gradient);
    reset_predictor();
    invalidate_results();
}

} // namespace ATV::cpu::semiempirical
