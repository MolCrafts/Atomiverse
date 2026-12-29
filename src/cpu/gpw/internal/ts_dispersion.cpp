/// @file cpu/gpw/internal/ts_dispersion.cpp
/// @brief Tkatchenko–Scheffler pairwise energy + analytic forces (see header).

#include "atomiverse/cpu/gpw/internal/ts_dispersion.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/dispersion/internal/ts_tables.h"
#include "atomiverse/cpu/gpw/internal/dispersion_pairs.h"

namespace ATV::cpu::gpw
{
namespace
{

/// @brief Free-atom α₀, C₆, R_vdW for atomic number Z (throws if unsupported).
void free_atom_params(int Z, double& alpha, double& c6, double& rvdw)
{
    if (!ATV::dispersion::internal::ts_supports_element(Z))
    {
        throw std::runtime_error("GPW TS: element Z=" + std::to_string(Z) +
                                 " is not in the in-tree free-atom table (no fallback)");
    }
    const double* row = ATV::dispersion::internal::kTsFreeAtom[Z - 1];
    alpha = row[0];
    c6 = row[1];
    rvdw = row[2];
}

/// @brief TS combination rule for C6_ij (libmbd `combine_C6`).
double combine_c6(double c6i, double c6j, double ai, double aj)
{
    return 2.0 * c6i * c6j / ((aj / ai) * c6i + (ai / aj) * c6j);
}

/// @brief Fermi damping f and df/dR (scalar radius).
void damping_fermi(double r, double s_vdw, double d, double& f, double& dfdR)
{
    const double eta = r / s_vdw;
    const double x = -d * (eta - 1.0);
    // Avoid overflow in exp for very short / long distances.
    if (x > 60.0)
    {
        f = 0.0;
        dfdR = 0.0;
        return;
    }
    if (x < -60.0)
    {
        f = 1.0;
        dfdR = 0.0;
        return;
    }
    const double e = std::exp(x);
    f = 1.0 / (1.0 + e);
    // df/dR = d * f * (1-f) / s_vdw
    dfdR = d * f * (1.0 - f) / s_vdw;
}

} // namespace

TsResult ts_pbe(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                const double cell_bohr[3], bool periodic, double rcut_bohr, double s_r, double d_fermi,
                const std::vector<double>& vol_ratio)
{
    const std::size_t n = Z.size();
    if (pos_bohr.size() != n)
        throw std::runtime_error("GPW TS: Z and pos size mismatch");
    if (!vol_ratio.empty() && vol_ratio.size() != n)
        throw std::runtime_error("GPW TS: vol_ratio size mismatch");

    std::vector<double> alpha(n);
    std::vector<double> c6(n);
    std::vector<double> rvdw(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        free_atom_params(Z[i], alpha[i], c6[i], rvdw[i]);
        const double v = vol_ratio.empty() ? 1.0 : vol_ratio[i];
        if (!(v > 0.0) || !std::isfinite(v))
            throw std::runtime_error("GPW TS: volume ratio must be positive finite");
        // α ∝ v, C6 ∝ v², R ∝ v^{1/3}
        alpha[i] *= v;
        c6[i] *= v * v;
        rvdw[i] *= std::cbrt(v);
    }

    return internal::sum_pairs<TsResult>(pos_bohr, cell_bohr, periodic, rcut_bohr, [&](std::size_t i, std::size_t j) {
        const double cij = combine_c6(c6[i], c6[j], alpha[i], alpha[j]);
        const double s_vdw = s_r * (rvdw[i] + rvdw[j]);
        return [cij, s_vdw, d_fermi](double r, double r2) {
            double f = 0.0;
            double dfdR = 0.0;
            damping_fermi(r, s_vdw, d_fermi, f, dfdR);
            const double inv_r6 = 1.0 / (r2 * r2 * r2);
            return internal::PairTerm{-cij * f * inv_r6, -cij * (dfdR * inv_r6 - 6.0 * f * inv_r6 / r)};
        };
    });
}

} // namespace ATV::cpu::gpw
