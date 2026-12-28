/// @file cpu/gpw/internal/xdm_dispersion.cpp
/// @brief Free-atom XDM pairwise energy + analytic forces (see header).

#include "atomiverse/cpu/gpw/internal/xdm_dispersion.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/gpw/internal/dispersion_pairs.h"

namespace ATV::cpu::gpw
{
namespace
{

void free_atom(int Z, double& alpha, double& m1, double& m2, double& m3)
{
    if (!xdm_supports_element(Z))
    {
        throw std::runtime_error("GPW XDM: element Z=" + std::to_string(Z) +
                                 " is not in the in-tree free-atom table (no fallback)");
    }
    const double* row = kXdmFreeAtom[Z - 1];
    alpha = row[0];
    m1 = row[1];
    m2 = row[2];
    m3 = row[3];
}

} // namespace

XdmResult xdm_pbe(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                  const double cell_bohr[3], bool periodic, double rcut_bohr, double a1, double a2_bohr)
{
    const std::size_t n = Z.size();
    if (pos_bohr.size() != n)
        throw std::runtime_error("GPW XDM: Z and pos size mismatch");

    std::vector<double> alpha(n);
    std::vector<double> m1(n);
    std::vector<double> m2(n);
    std::vector<double> m3(n);
    for (std::size_t i = 0; i < n; ++i)
        free_atom(Z[i], alpha[i], m1[i], m2[i], m3[i]);

    return internal::sum_pairs<XdmResult>(pos_bohr, cell_bohr, periodic, rcut_bohr, [&](std::size_t i, std::size_t j) {
        const double fac = alpha[i] * alpha[j] / (m1[i] * alpha[j] + m1[j] * alpha[i]);
        const double c6 = fac * m1[i] * m1[j];
        const double c8 = 1.5 * fac * (m1[i] * m2[j] + m2[i] * m1[j]);
        const double c10 = 2.0 * fac * (m1[i] * m3[j] + m3[i] * m1[j]) + 4.2 * fac * m2[i] * m2[j];
        if (!(c6 > 0.0) || !(c8 > 0.0) || !(c10 > 0.0))
            throw std::runtime_error("GPW XDM: non-positive C6/C8/C10 for a pair");
        const double rc = (std::sqrt(c8 / c6) + std::pow(c10 / c6, 0.25) + std::sqrt(c10 / c8)) / 3.0;
        const double rvdw = a1 * rc + a2_bohr;
        const double d6 = std::pow(rvdw, 6.0);
        const double d8 = std::pow(rvdw, 8.0);
        const double d10 = std::pow(rvdw, 10.0);
        return [=](double r, double r2) {
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            const double r8 = r4 * r4;
            const double r10 = r8 * r2;
            const double den6 = r6 + d6;
            const double den8 = r8 + d8;
            const double den10 = r10 + d10;
            return internal::PairTerm{-c6 / den6 - c8 / den8 - c10 / den10, 6.0 * c6 * r4 * r / (den6 * den6) +
                                                                                8.0 * c8 * r6 * r / (den8 * den8) +
                                                                                10.0 * c10 * r8 * r / (den10 * den10)};
        };
    });
}

} // namespace ATV::cpu::gpw
