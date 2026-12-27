#include "atomiverse/cpu/dynamics/fix_wall_morse.h"
#include "apply_wall.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md {
// LAMMPS stable_22Jul2025 FixWallMorse::precompute and wall_particle.
FixWallMorse::FixWallMorse(int axis, int side, double wall_pos, double epsilon,
                           double alpha, double r0, double cutoff)
    : wall_{axis,    side,  wall_pos, cutoff,
            epsilon, alpha, r0,       2 * epsilon * alpha,
            0} {
    if (axis < 0 || axis > 2 || (side != -1 && side != 1)
        || !std::isfinite(wall_pos))
        throw std::invalid_argument(
            "Morse wall requires axis 0..2, side -1 or +1 and a finite plane");
    if (!(epsilon > 0 && alpha > 0 && cutoff > 0 && r0 >= 0)
        || !std::isfinite(epsilon) || !std::isfinite(alpha)
        || !std::isfinite(cutoff) || !std::isfinite(r0))
        throw std::invalid_argument(
            "Morse wall requires positive finite epsilon, alpha and cutoff and "
            "nonnegative finite r0");
    wall_.offset = wall_.evaluate(cutoff).energy;
}
FixWallMorse::Face::Point FixWallMorse::Face::evaluate(double d) const {
    const double q = std::exp(-alpha * (d - r0));
    return {epsilon * (q * q - 2 * q) - offset, amplitude * (q * q - q)};
}
void FixWallMorse::Face::throw_contact(int bad, double coordinate) const {
    throw std::runtime_error("Particle on or inside fix wall surface: atom "
                             + std::to_string(bad) + " on axis " + "xyz"[axis]
                             + ", plane " + std::to_string(plane)
                             + ", coordinate " + std::to_string(coordinate));
}
void FixWallMorse::launch(const LaunchContext& ctx) {
    reaction_ = internal::apply_wall(ctx, wall_);
}
} // namespace ATV::cpu::md
