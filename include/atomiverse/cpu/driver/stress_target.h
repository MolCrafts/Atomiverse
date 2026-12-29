#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu
{
/// @brief Selected compression-positive pressures in xx, yy, zz, xy, xz, yz order.
/// Empty entries freeze the corresponding strain. Zero is an active pressure.
class StressTarget
{
  public:
    using Components = std::array<std::optional<double>, 6>;
    using Diagonal = std::array<std::optional<double>, 3>;

    /// @brief Construct a full cell objective.
    /// @param target Selected components [style pressure], all zero by default.
    explicit StressTarget(Components target = {0, 0, 0, 0, 0, 0}) : values_(target)
    {
        bool active = false;
        for (auto value : values_)
        {
            if (value && !std::isfinite(*value))
                throw std::invalid_argument("Stress target must be finite");
            active |= value.has_value();
        }
        if (!active)
            throw std::invalid_argument("Stress target needs at least one active component");
    }

    /// @brief Construct an orthorhombic objective.
    /// @param target Selected normal pressures [style pressure].
    explicit StressTarget(Diagonal target) : StressTarget(Components{target[0], target[1], target[2]}) {}

    /// @brief Construct a uniform normal pressure objective.
    /// @param pressure Pressure on each selected axis [style pressure].
    /// @param axes Active x, y and z edges.
    explicit StressTarget(double pressure, std::array<bool, 3> axes = {true, true, true})
        : StressTarget(Diagonal{axes[0] ? std::optional{pressure} : std::nullopt,
                                axes[1] ? std::optional{pressure} : std::nullopt,
                                axes[2] ? std::optional{pressure} : std::nullopt})
    {
    }

    /// @brief Selected pressures in Frame order.
    /// @return Empty for each inactive component.
    [[nodiscard]] const Components& values() const { return values_; }
    bool operator==(const StressTarget&) const = default;

    /// @brief Signed errors and the active infinity norm [style pressure].
    struct Residual
    {
        MetaF64x6 errors{};
        double peak = 0;

        /// @brief A cell step requires even inactive reactions to be finite.
        /// @return True for a valid geometry and six finite errors.
        [[nodiscard]] bool finite() const
        {
            return std::isfinite(peak) &&
                   std::all_of(errors.begin(), errors.end(), [](double e) { return std::isfinite(e); });
        }
    };

    /// @brief Compute c W/V − T. Inactive slots report reaction pressures.
    /// @param virial Extensive Frame virial [style energy].
    /// @param volume Current volume [style length cubed].
    /// @param scale Conversion from energy density to style pressure.
    /// @return Errors and peak, infinite peak for invalid volume or selected pressure.
    [[nodiscard]] Residual residual(const MetaF64x6& virial, double volume, double scale) const
    {
        Residual result;
        if (!(volume > 0) || !std::isfinite(volume))
        {
            result.peak = std::numeric_limits<double>::infinity();
            return result;
        }
        for (std::size_t k = 0; k < values_.size(); ++k)
        {
            const double error = virial[k] / volume * scale - values_[k].value_or(0);
            result.errors[k] = error;
            if (values_[k])
                result.peak = std::isfinite(error) ? std::max(result.peak, std::abs(error))
                                                   : std::numeric_limits<double>::infinity();
        }
        return result;
    }

  private:
    Components values_;
};
} // namespace ATV::cpu
