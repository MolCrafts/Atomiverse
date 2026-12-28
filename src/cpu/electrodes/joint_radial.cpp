#include "atomiverse/cpu/electrodes/internal/joint_radial.h"
#include <cmath>
#include <numbers>
namespace ATV::cpu::electrodes::internal
{
JointRadial::JointRadial(double r, double beta, double gamma, double damping)
{
    constexpr double norm = 2 * std::numbers::inv_sqrtpi;
    if (r == 0.0)
    {
        value = norm * (gamma - beta);
        charge_gradient = gradient = 2 * norm * (beta * beta * beta - gamma * gamma * gamma) / 3;
        hessian = third = 0; // multiplied by displacement
        return;
    }
    double s = 1 / (r * r);
    value = charge_gradient = hessian = third = 0;
    auto add = [&](double b, double sign) {
        double g = norm * b * std::exp(-b * b * r * r);
        double v = std::erfc(b * r) / r;
        double p = -(v + g) * s;
        double q = (-3 * p + 2 * b * b * g) * s;
        value += sign * v;
        charge_gradient += sign * p;
        hessian += sign * q;
        third -= sign * (5 * q + 4 * b * b * b * b * g) * s;
    };
    add(beta, 1);
    if (gamma != 0.0)
        add(gamma, -1);
    gradient = charge_gradient;
    if (damping != 0.0)
    {
        double z = damping * r * r * r;
        double e = std::exp(-z) * s / r;
        gradient += e;
        hessian -= 3 * (1 + z) * e * s;
        third += (15 * (1 + z) + 9 * z * z) * e * s * s;
    }
}
} // namespace ATV::cpu::electrodes::internal
