#pragma once
#include "atomiverse/potentials/internal/gb_obc2.h"

namespace ATV::cpu::internal
{
// Mongan et al., doi:10.1021/ct600085e. Evaluate the denominator in
// angstroms and differentiate with respect to the run length.
struct GbNeck
{
    struct Direction
    {
        double center, amplitude;

        template <bool derivative>
        [[nodiscard]] double term(double r, double inv_angstrom) const
        {
            const double x = (r - center) * inv_angstrom;
            const double xx = x * x;
            const double fourth = xx * xx;
            const double denominator = 1 + xx * (1 + 0.3 * fourth);
            if constexpr (derivative)
                return amplitude * x * inv_angstrom * (2 + 1.8 * fourth) / (denominator * denominator);
            return amplitude / denominator;
        }
    };
    Direction ij{}, ji{};
    double limit_sq;

    GbNeck(double ri, double rj, double angstrom, double scale = 0.361825);
};

inline potentials::internal::ObcRadius gbn_radius(double radius, double a, double sum, double alpha = 1.09511284,
                                                  double beta = 1.907992938, double gamma = 2.50798245)
{
    const double psi = a * sum;
    const double t = std::tanh(psi * (alpha + psi * (gamma * psi - beta)));
    const double slope = alpha + psi * (3 * gamma * psi - 2 * beta);
    const double born = 1 / (1 / a - t / radius);
    return {born, born * born * a * (1 - t * t) * slope / radius};
}
} // namespace ATV::cpu::internal
