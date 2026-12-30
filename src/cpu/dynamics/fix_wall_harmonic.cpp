#include "atomiverse/cpu/dynamics/fix_wall_harmonic.h"
#include "apply_wall.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md
{
FixWallHarmonic::FixWallHarmonic(int axis, int side, double wall_pos, double epsilon, double cutoff)
    : wall_{axis, side, wall_pos, cutoff, epsilon}
{
    if (axis < 0 || axis > 2 || (side != -1 && side != 1) || !std::isfinite(wall_pos))
        throw std::invalid_argument("Harmonic wall requires axis 0..2, side -1 or +1 and a finite plane");
    if (!(epsilon > 0 && cutoff > 0) || !std::isfinite(epsilon) || !std::isfinite(cutoff))
        throw std::invalid_argument("Harmonic wall requires positive finite epsilon and cutoff");
}

FixWallHarmonic::Face::Point FixWallHarmonic::Face::evaluate(double d) const
{
    const double h = cutoff - d;
    const double q = epsilon * h;
    return {q * h, 2 * q};
}

void FixWallHarmonic::Face::throw_contact(int bad, double coordinate) const
{
    throw std::runtime_error("Particle on or inside fix wall surface: atom " + std::to_string(bad) + " on axis " +
                             "xyz"[axis] + ", plane " + std::to_string(plane) + ", coordinate " +
                             std::to_string(coordinate));
}

void FixWallHarmonic::launch(const LaunchContext& ctx) { reaction_ = internal::apply_wall(ctx, wall_); }
} // namespace ATV::cpu::md
