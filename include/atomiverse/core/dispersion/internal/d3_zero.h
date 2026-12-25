/// @file core/dispersion/internal/d3_zero.h
/// @brief Molecular two-body terms from simple-dftd3 1.7.0 damping/zero.f90.
#pragma once

namespace ATV::dispersion::internal {
struct D3ZeroPair {
    double q;                      ///< C8/C6 [Bohr²].
    double radius6_sq, radius8_sq; ///< (rs_n R0)² [Bohr²].

    struct Radial {
        double value; ///< -E/C6.
        double slope; ///< (d value/dr)/r, before the coordination derivative.
    };

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        Radial radial(double r2, double s6, double s8) const {
        const double x = radius6_sq / r2, y = radius8_sq / r2;
        const double x3 = x * x * x, y4 = y * y * y * y;
        const double f6 = 1 / (1 + 6 * x3 * x3 * x);
        const double f8 = 1 / (1 + 6 * y4 * y4);
        const double r6 = r2 * r2 * r2;
        const double t6 = s6 * f6 / r6, t8 = s8 * q * f8 / (r6 * r2);
        return {t6 + t8,
                (t6 * (14 * (1 - f6) - 6) + t8 * (16 * (1 - f8) - 8)) / r2};
    }
};
} // namespace ATV::dispersion::internal
