/// @file core/steele.h
/// @brief Steele wall math shared by the two FixWallLJ1043 components.
#pragma once
#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV::md::internal {

inline void validate_steele(int axis, int side, double epsilon, double sigma,
                            double cutoff) {
    if (axis < 0 || axis > 2)
        throw std::invalid_argument("FixWallLJ1043: axis must be 0, 1, or 2");
    if (!(side == -1 || side == 1))
        throw std::invalid_argument(
            "FixWallLJ1043: side must be -1 (lo) or +1 (hi)");
    if (!(epsilon > 0.0))
        throw std::invalid_argument("FixWallLJ1043: epsilon must be > 0");
    if (!(sigma > 0.0))
        throw std::invalid_argument("FixWallLJ1043: sigma must be > 0");
    if (!(cutoff > 0.0))
        throw std::invalid_argument("FixWallLJ1043: cutoff must be > 0");
}

[[noreturn]] inline void throw_steele_contact(int index, int dim, int sgn,
                                              double coord, double xi) {
    const char kAxisName[3] = {'x', 'y', 'z'};
    throw std::runtime_error(
        std::string("FixWallLJ1043: atom ") + std::to_string(index)
        + " is on or behind the wall (axis " + kAxisName[dim] + ", side "
        + (sgn < 0 ? "lo" : "hi") + ", wall_pos=" + std::to_string(coord)
        + ", coord=" + std::to_string(xi)
        + "). The 10-4-3 potential diverges as r->0+ and is undefined for "
          "r <= 0. Reduce the timestep or move the wall.");
}

// LAMMPS stable_22Jul2025, src/fix_wall_lj1043.cpp, precompute and wall_particle.
struct Steele {
    double coeff1_, coeff2_, coeff3_, coeff4_, coeff5_, coeff6_, coeff7_,
        offset_;
    Steele(double epsilon, double sigma, double cutoff) {
        constexpr double kTwoPi = 6.28318530717958647692528676655900576;
        const auto pow_pos = [](double x, int n) {
            double r = 1;
            for (int i = 0; i < n; ++i)
                r *= x;
            return r;
        };
        // Match LAMMPS FixWallLJ1043::precompute exactly.
        const double s = sigma;
        const double e = epsilon;
        const double sqrt2 = std::sqrt(2.0);
        coeff1_ = kTwoPi * 2.0 / 5.0 * e * pow_pos(s, 10);
        coeff2_ = kTwoPi * e * pow_pos(s, 4);
        coeff3_ = kTwoPi * sqrt2 / 3.0 * e * pow_pos(s, 3);
        coeff4_ = 0.61 / sqrt2 * s;
        coeff5_ = coeff1_ * 10.0;
        coeff6_ = coeff2_ * 4.0;
        coeff7_ = coeff3_ * 3.0;

        const double rc = cutoff;
        const double rinv = 1.0 / rc;
        const double r2inv = rinv * rinv;
        const double r4inv = r2inv * r2inv;
        // offset = coeff1/rc^10 - coeff2/rc^4 - coeff3/(rc+coeff4)^3
        const double rpc = rc + coeff4_;
        offset_ = coeff1_ * r4inv * r4inv * r2inv - coeff2_ * r4inv
                  - coeff3_ / (rpc * rpc * rpc);
    }
    struct Point {
        double force, energy;
    };
    // Caller has checked 0 < delta <= cutoff.
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        Point evaluate(double delta, int sgn, double cutoff) const {
        const double rinv = 1.0 / delta;
        const double r2inv = rinv * rinv;
        const double r4inv = r2inv * r2inv;
        const double r10inv = r4inv * r4inv * r2inv;
        const double rp = delta + coeff4_;
        const double rp_inv = 1.0 / rp;
        const double rp3_inv = rp_inv * rp_inv * rp_inv;
        const double rp4_inv = rp3_inv * rp_inv;

        // fwall = side * (coeff5/r^11 - coeff6/r^5 - coeff7/(r+c4)^4)
        const double fwall = static_cast<double>(sgn)
                             * (coeff5_ * r10inv * rinv - coeff6_ * r4inv * rinv
                                - coeff7_ * rp4_inv);

        return {-fwall, delta < cutoff ? coeff1_ * r10inv - coeff2_ * r4inv
                                             - coeff3_ * rp3_inv - offset_
                                       : 0.0};
    }
};
} // namespace ATV::md::internal
