/// @file cpu/multiscale/internal/thermal_diffusion.cpp
/// @brief Backward Euler with lumped storage and insulated exterior faces.
#include "atomiverse/cpu/multiscale/internal/thermal_diffusion.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/multiscale/internal/thermal_assembly.h"

namespace ATV::cpu::multiscale::internal
{

ThermalDiffusion::ThermalDiffusion(std::span<const Vec3> nodes, std::span<const std::array<int, 8>> cells,
                                   double volumetric_capacity, double conductivity, double dt)
    : dt_(dt)
{
    if (!std::isfinite(dt_) || dt_ <= 0)
        throw std::invalid_argument("thermal diffusion requires a positive finite duration");
    auto system = thermal_assembly(nodes, cells, volumetric_capacity, conductivity);
    capacities_ = std::move(system.capacities);
    stiffness_ = std::move(system.stiffness);
    const auto n = capacities_.size();
    if (stiffness_.size() > lower_.max_size())
        throw std::invalid_argument("thermal diffusion factor is too large");
    lower_.resize(stiffness_.size());

    // Bound the effect of assembly roundoff relative to local heat storage.
    // Total energy alone can hide a poorly resolved small insulated component.
    for (std::size_t i = 0; i < n; ++i)
    {
        long double row = 0;
        for (std::size_t j = 0; j < n; ++j)
            row += std::abs(stiffness_[i * n + j]);
        if (!(16 * std::numeric_limits<double>::epsilon() * row * dt_ < 1e-11L * capacities_[i]))
            throw std::invalid_argument("unresolved nodal storage at this thermal time step");
    }

    // Factor C + dt K once. The constant mode of K needs no temperature
    // constraint, since the storage term gives it a strictly positive pivot.
    const long double roundoff = 64 * n * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const long double entry =
                static_cast<long double>(dt_) * stiffness_[i * n + j] + (i == j ? capacities_[i] : 0);
            long double value = entry;
            for (std::size_t k = 0; k < j; ++k)
                value -= lower_[i * n + k] * lower_[j * n + k];
            if (!std::isfinite(value) || (i == j && !(value > roundoff * entry)))
                throw std::invalid_argument("unresolved thermal diffusion factor");
            lower_[i * n + j] = i == j ? std::sqrt(value) : value / lower_[j * n + j];
        }
    }
}

double ThermalDiffusion::energy(std::span<const double> temperatures) const
{
    if (temperatures.size() != capacities_.size())
        throw std::invalid_argument("expected one absolute temperature per thermal node");
    long double sum = 0;
    for (std::size_t i = 0; i < temperatures.size(); ++i)
    {
        if (!std::isfinite(temperatures[i]) || temperatures[i] <= 0)
            throw std::invalid_argument("expected positive finite absolute temperatures");
        sum += static_cast<long double>(capacities_[i]) * temperatures[i];
    }
    const auto stored = static_cast<double>(sum);
    if (!std::isfinite(stored) || stored <= 0)
        throw std::invalid_argument("unrepresentable stored thermal energy");
    return stored;
}

std::vector<double> ThermalDiffusion::advance(std::span<const double> temperatures) const
{
    const double initial = energy(temperatures);
    const auto n = temperatures.size();
    std::vector<long double> change(n);
    // Solve for the increment. K annihilates constants, so use temperature
    // differences to preserve each isothermal component exactly.
    for (std::size_t i = 0; i < n; ++i)
    {
        long double flux = 0;
        for (std::size_t j = 0; j < n; ++j)
            flux += stiffness_[i * n + j] * (static_cast<long double>(temperatures[j]) - temperatures[i]);
        long double value = -dt_ * flux;
        for (std::size_t j = 0; j < i; ++j)
            value -= lower_[i * n + j] * change[j];
        change[i] = value / lower_[i * n + i];
    }
    std::vector<double> result(n);
    for (std::size_t i = n; i-- > 0;)
    {
        for (std::size_t j = i + 1; j < n; ++j)
            change[i] -= lower_[j * n + i] * change[j];
        change[i] /= lower_[i * n + i];
        result[i] = static_cast<double>(temperatures[i] + change[i]);
    }

    // Some brick geometries have positive off-diagonal entries in K.
    // Reject nonpositive temperatures without clipping legitimate undershoots.
    constexpr long double tolerance = 1e-11L;
    (void)energy(result);
    long double balance = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        long double residual = capacities_[i] * (static_cast<long double>(result[i]) - temperatures[i]);
        balance += residual;
        long double scale = static_cast<long double>(capacities_[i]) * temperatures[i];
        for (std::size_t j = 0; j < n; ++j)
        {
            const long double term = static_cast<long double>(dt_) * stiffness_[i * n + j] * result[j];
            residual += term;
            scale += std::abs(term);
        }
        if (!(std::abs(residual) < tolerance * scale))
            throw std::invalid_argument("unresolved nodal heat balance");
    }
    if (!(std::abs(balance) < tolerance * initial))
        throw std::invalid_argument("unbalanced insulated thermal energy");
    return result;
}

} // namespace ATV::cpu::multiscale::internal
