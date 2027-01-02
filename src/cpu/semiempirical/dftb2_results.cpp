/// @file src/cpu/semiempirical/dftb2_results.cpp
/// @brief Accessors for the last DFTB2 results.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_potential.h"
#include "dftb2_workspace.h"

#include <array>
#include <span>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::semiempirical
{
double DFTB2::last_electron_count() const { return workspace_ ? workspace_->electron_count : 0.; }

std::array<double, 6> DFTB2::last_stress() const
{
    auto stress = last_stress_;
    for (double& value : stress)
        value *= stress_scale_;
    return stress;
}

std::vector<double> DFTB2::electrostatic_potential(std::span<const std::array<double, 3>> positions) const
{
    if (boundary_ != DftbBoundary::cluster || !workspace_ || !workspace_->molecular_frame.has_value())
        throw std::logic_error("DFTB2: electrostatic potential requires a converged cluster calculation");
    const auto& frame = *workspace_->molecular_frame;
    const auto charges = last_charges();
    if (charges.empty() || charges.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::logic_error("DFTB2: electrostatic potential requires a converged cluster calculation");
    const std::array coordinates{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    return internal::dftb2::electrostatic_potential(coordinates, charges, positions);
}

std::span<const double> DFTB2::last_cm5_charges() const { return workspace_->cm5; }

} // namespace ATV::cpu::semiempirical
