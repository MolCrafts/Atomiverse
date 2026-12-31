/// @file cpu/multiscale/internal/sliding_transfer.h
/// @brief Work, impulse and heat on a rectangular Q1 height field.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Time- and atom-averaged Q1 weights on a fixed rectangular grid.
struct SlidingWeights
{
    std::vector<double> weights; // Per node, x fastest.
    std::size_t events = 0;      // Interior crossings summed over atoms and steps.
};

/// @brief Integrate straight tracks between equally spaced frames. A corner counts once, frame endpoints never count.
/// @param x_axis Strictly increasing nodal x coordinates [length].
/// @param y_axis Strictly increasing nodal y coordinates [length].
/// @param frames At least two finite position frames [length] in the same atom order. Only x and y enter the weights.
/// @return Nodal weights of unit sum and the crossing count.
/// @throws std::invalid_argument For invalid data, unresolved crossings or an unbalanced integral.
[[nodiscard]] SlidingWeights sliding_weights(std::span<const double> x_axis, std::span<const double> y_axis,
                                             std::span<const std::span<const Vec3>> frames);

/// @brief One endpoint in consistent run units, with matching atom order at both ends.
struct SlidingFrame
{
    std::span<const Vec3> positions, forces;       // Per atom. Force is positive into the solid.
    std::span<const double> heat_rates;            // Per atom [energy/time], positive into the solid.
    std::span<const double> heights, temperatures; // Per node, x fastest.
};

/// @brief Integrals over one step. The three moments are angular impulses.
struct SlidingBalance
{
    std::vector<Vec3> impulse;
    std::vector<double> heat, weights; // Per node, with weights averaged over atoms and time.
    Vec3 surface_moment = Vec3::zeros(), gap_moment = Vec3::zeros(), kick_correction = Vec3::zeros();
    double nodal_work = 0, slip_work = 0, gap_work = 0, work = 0, thermal_dual = 0;
    std::size_t events = 0, loaded_events = 0;
};

/// @brief Integrate linear tracks and endpoint fields. A corner counts once, endpoints never count.
/// @param x_axis Strictly increasing nodal x coordinates [length].
/// @param y_axis Strictly increasing nodal y coordinates [length].
/// @param start Initial atom and surface fields.
/// @param end Final atom and surface fields.
/// @param dt Positive duration [time].
/// @return Nodal impulses and heats, work decomposition [energy], thermal dual [energy × temperature]
///         and the correction from integrated angular impulse to endpoint half kicks.
/// @throws std::invalid_argument For invalid data, unresolved crossings or nonfinite results.
[[nodiscard]] SlidingBalance sliding_transfer(std::span<const double> x_axis, std::span<const double> y_axis,
                                              const SlidingFrame& start, const SlidingFrame& end, double dt);

} // namespace ATV::cpu::multiscale::internal
