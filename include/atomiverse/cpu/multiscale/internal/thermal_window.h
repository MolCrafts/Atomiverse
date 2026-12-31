/// @file cpu/multiscale/internal/thermal_window.h
/// @brief Four equally spaced atomic steps per solid heat step.
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_diffusion.h"
#include "atomiverse/cpu/multiscale/internal/thermal_surface.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Use the initial footprint throughout, or integrate each piecewise linear track.
enum class ThermalTrace
{
    Fixed,
    Moving
};

struct ThermalExchange
{
    double heat;                                   ///< Energy gained by the atoms.
    double initial_temperature, final_temperature; ///< Atomic thermal mode before and after contact.
    double entropy;                                ///< Contact increment [energy/temperature].
    std::size_t events;                            ///< Interior crossings on the actual path.
    std::vector<double> weights;                   ///< Contact grid fractions, x fastest.
    std::vector<double> contact_temperatures;      ///< All solid nodes before diffusion, in Frame order.
};

/// @brief Thermal exchange at run boundaries on one complete, nonperiodic Frame.
/// Use a fixed insulated mesh and a fixed set of equal-mass atoms
/// with a resolved thermal mode. Positive conductance requires double velocity storage.
/// The caller advances the mechanics separately.
class ThermalWindow
{
  public:
    /// @param frame Initial state with physical units, thermal membership and temperature fields.
    /// @param volumetric_capacity Heat capacity per volume [energy/temperature/length³].
    /// @param conductivity Isotropic conductivity [energy/time/length/temperature].
    /// @param dt Atomic step [time].
    /// @param conductance Total patch conductance [energy/time/temperature], zero for diffusion only.
    /// @param trace Rule for distributing the conductance over the surface.
    /// @throws std::invalid_argument For unsupported data, parameters or initial coverage.
    ThermalWindow(const Frame& frame, double volumetric_capacity, double conductivity, double dt, double conductance,
                  ThermalTrace trace = ThermalTrace::Moving);

    /// @brief Sample after the final velocity update. Every fourth step publishes velocities,
    /// kinetic energy and stress, and the diffused temperature field together.
    /// @param frame Current state in the original units. Atom rows may have moved.
    /// @param step Consecutive atomic step number, starting at one.
    /// @param dt Unchanged atomic step [time].
    /// @return Exchange diagnostics every fourth step, otherwise no value.
    /// @throws std::invalid_argument On inconsistent input or failed exchange. Retry the same
    /// sample after correction. The caller owns rollback of any preceding mechanical step.
    [[nodiscard]] std::optional<ThermalExchange> sample(Frame& frame, BigInt step, double dt);

  private:
    ThermalSurface surface_;
    ThermalDiffusion solid_;
    std::string profile_;
    std::array<double, 3> lengths_;
    int count_;
    double dt_, integrated_, mass_, scale_, boltzmann_;
    std::vector<TagInt> tags_;
    std::vector<Vec3> previous_;
    std::vector<double> fixed_, accumulated_;
    BigInt step_ = 0;
    std::size_t crossings_ = 0;
};

} // namespace ATV::cpu::multiscale::internal
