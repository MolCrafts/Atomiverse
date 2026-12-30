#include "atomiverse/cpu/vibration/ir_intensities.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::vib
{
std::vector<double> ir_intensities(const Frame& frame, std::span<const double> normal_modes,
                                   std::array<std::size_t, 2> mode_shape, std::span<const double> dipole_derivatives,
                                   std::array<std::size_t, 2> derivative_shape)
{
    const int n = frame.nlocal();
    constexpr auto limit = std::numeric_limits<int>::max();
    const auto [rows, modes] = mode_shape;
    if (n <= 0 || n > limit / 3 || modes > limit)
        throw std::invalid_argument("ir_intensities requires a nonempty frame and dimensions within BLAS limits");
    if (rows != 3 * static_cast<std::size_t>(n) || normal_modes.size() != rows * modes)
        throw std::invalid_argument("normal_modes must have shape (3N, p)");
    if (derivative_shape[0] != rows || derivative_shape[1] != 3 || dipole_derivatives.size() != 3 * rows)
        throw std::invalid_argument("dipole_derivatives must have shape (3N, 3)");
    if (!std::ranges::all_of(normal_modes, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("normal_modes must be finite");

    // B = D^T M^(-1/2) L. Scale the three columns of D once, leaving L in place.
    const auto numbers = frame.span(kAtom_atomic_number);
    std::vector<double> scaled(3 * rows);
    for (int atom = 0; atom < n; ++atom)
    {
        const double weight = 1.0 / std::sqrt(mass_amu(numbers[atom]));
        for (std::size_t j = 0; j < 9; ++j)
        {
            const auto index = 9 * static_cast<std::size_t>(atom) + j;
            if (!std::isfinite(dipole_derivatives[index]))
                throw std::invalid_argument("dipole_derivatives must be finite");
            scaled[index] = weight * dipole_derivatives[index];
        }
    }
    if (modes == 0)
        return {};
    const int p = static_cast<int>(modes);
    std::vector<double> slopes(3 * modes);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 3, p, 3 * n, 1.0, scaled.data(), 3, normal_modes.data(), p,
                0.0, slopes.data(), p);

    // Isotropic average (1/3), 1/(4 pi epsilon_0 c^2) = 1e-7 in SI (CODATA 2014), m to km.
    constexpr double factor =
        nist::PI * nist::AVOGADRO * nist::E_CHARGE * nist::E_CHARGE * 1e-7 / (3.0 * nist::ATOMIC_MASS * 1000.0);
    for (std::size_t k = 0; k < modes; ++k)
    {
        const double x = slopes[k];
        const double y = slopes[modes + k];
        const double z = slopes[2 * modes + k];
        slopes[k] = factor * (x * x + y * y + z * z);
    }
    slopes.resize(modes);
    return slopes;
}
} // namespace ATV::cpu::vib
