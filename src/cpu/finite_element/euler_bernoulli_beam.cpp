#include "atomiverse/cpu/finite_element/euler_bernoulli_beam.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::fem
{

EulerBernoulliBeam::EulerBernoulliBeam(double axial_stiffness, double flexural_rigidity)
    : axial_stiffness_(axial_stiffness), flexural_rigidity_(flexural_rigidity)
{
    if (!(axial_stiffness > 0 && flexural_rigidity > 0) || !std::isfinite(axial_stiffness) ||
        !std::isfinite(flexural_rigidity))
        throw std::invalid_argument("EulerBernoulliBeam needs positive finite axial stiffness and flexural rigidity");
}

void EulerBernoulliBeam::add(std::span<const Vec3> gradient, double length, std::span<double> matrix) const
{
    if (gradient.size() != 2 || matrix.size() != 36 || !(length > 0) || !std::isfinite(length))
        throw std::invalid_argument("EulerBernoulliBeam needs a LinearSegment of positive length and a 6 by 6 matrix");

    // LinearSegment has one point of unit weight and gradients -t/h, t/h.
    const Vec3 t = gradient[1] * length;
    if (gradient[0].z() != 0 || gradient[1].z() != 0 || gradient[0].x() != -gradient[1].x() ||
        gradient[0].y() != -gradient[1].y() ||
        !(std::abs(t.norm_squared() - 1) <= 16 * std::numeric_limits<double>::epsilon()))
    {
        throw std::invalid_argument(
            "EulerBernoulliBeam needs opposite gradients of magnitude 1/length in the xy plane");
    }

    // For nodal vector q, A.q is axial extension, B.q is the sum of end
    // rotations minus twice the chord slope along n = (-ty, tx), and R.q
    // is the change of rotation. Linear extension gives strain A.q/h.
    // Cubic Hermite bending gives curvature (R.q + 3 B.q (2s/h - 1))/h.
    // Integrating the squared strains gives the three outer products below.
    const double nx = -2 * gradient[1].y();
    const double ny = 2 * gradient[1].x();
    const std::array<double, 6> axial{-t.x(), -t.y(), 0, t.x(), t.y(), 0};
    const std::array<double, 6> slope{nx, ny, 1, -nx, -ny, 1};
    constexpr std::array<double, 6> rotation{0, 0, -1, 0, 0, 1};
    const double stretch = axial_stiffness_ / length;
    const double bend = flexural_rigidity_ / length;
    for (int i = 0; i < 6; ++i)
    {
        for (int j = i; j < 6; ++j)
        {
            const double entry =
                stretch * axial[i] * axial[j] + bend * (3 * slope[i] * slope[j] + rotation[i] * rotation[j]);
            matrix[6 * i + j] += entry;
            if (i != j)
                matrix[6 * j + i] += entry;
        }
    }
}

} // namespace ATV::cpu::fem
