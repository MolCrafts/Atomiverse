#include "atomiverse/cpu/finite_element/internal/j2_return.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::fem::internal
{

// Simo and Taylor (1985), doi:10.1016/0045-7825(85)90070-2.
// Normality reduces the trial equivalent stress q by 3 G dα. Equating
// this to the updated yield strength eliminates the local solve.
J2Trial radial_return(const Tensor& strain, const Tensor& plastic, double alpha, double bulk, double shear,
                      double yield, double hardening)
{
    J2Trial trial{{}, plastic, alpha, {{}, bulk, 2 * shear, 0}};
    const double trace = strain[0] + strain[1] + strain[2];
    Tensor& s = trial.stress;
    // Project the elastic strain itself so trace roundoff in a restart
    // cannot feed the flow direction.
    const double mean = (trace - (plastic[0] + plastic[1] + plastic[2])) / 3;
    for (int i = 0; i < 6; ++i)
        s[i] = 2 * shear * ((strain[i] - plastic[i]) - (i < 3 ? mean : 0));
    const double squared = contract(s, s);
    const double q = std::sqrt(1.5 * squared);
    const double strength = yield + hardening * alpha;
    if (!std::isfinite(q) || !std::isfinite(strength))
        throw std::runtime_error("J2Plasticity: nonfinite trial state");
    if (q > strength)
    {
        const double norm = std::sqrt(squared);
        const double denominator = 3 * shear + hardening;
        const double increment = (q - strength) / denominator;
        trial.alpha += increment;
        const double b = (strength + hardening * increment) / q;
        auto& tangent = trial.tangent;
        tangent.transverse *= b;
        tangent.correction = 2 * shear * (hardening / denominator - b);
        for (int i = 0; i < 6; ++i)
        {
            tangent.normal[i] = s[i] / norm;
            trial.plastic[i] += std::sqrt(1.5) * increment * tangent.normal[i];
            s[i] *= b;
        }
    }
    for (int i = 0; i < 3; ++i)
        s[i] += bulk * trace;
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!std::ranges::all_of(s, finite) || !std::ranges::all_of(trial.plastic, finite) || !finite(trial.alpha))
        throw std::runtime_error("J2Plasticity: nonfinite returned state");
    return trial;
}

// The radial eigenvalue is 2 G H / (3 G + H). Apply its difference
// from the transverse eigenvalue as one rank-one term on dev(D).
Tensor tangent_action(const J2Tangent& tangent, const Tensor& direction)
{
    const double trace = direction[0] + direction[1] + direction[2];
    const double pressure = (tangent.bulk - tangent.transverse / 3) * trace;
    const double radial = tangent.correction * contract(tangent.normal, direction);
    Tensor result{};
    for (int i = 0; i < 6; ++i)
        result[i] = tangent.transverse * direction[i] + (i < 3 ? pressure : 0) + radial * tangent.normal[i];
    return result;
}

} // namespace ATV::cpu::fem::internal
