/// @file core/wall_lj.h
/// @brief Fixed planar LJ walls, shared coefficient and contact math.
#pragma once
#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV::md::internal {

// LAMMPS stable_22Jul2025 src/fix_wall_lj{93,126}.cpp, precompute and
// wall_particle. P selects the repulsive power, hence also the attractive one.
template <int P>
struct WallLJ {
    static_assert(P == 9 || P == 12);
    static constexpr const char* name =
        P == 9 ? "fix_wall_lj93" : "fix_wall_lj126";
    int axis, side;
    double plane, cutoff;
    double a, b, pa, qb, offset = 0;

    WallLJ(int axis_, int side_, double plane_, double epsilon, double sigma,
           double cutoff_)
        : axis(axis_), side(side_), plane(plane_), cutoff(cutoff_) {
        if (axis < 0 || axis > 2 || (side != -1 && side != 1)
            || !std::isfinite(plane))
            throw std::invalid_argument(
                "LJ wall requires axis 0..2, side -1 or +1 and a finite plane");
        if (!(epsilon > 0 && sigma > 0 && cutoff > 0) || !std::isfinite(epsilon)
            || !std::isfinite(sigma) || !std::isfinite(cutoff))
            throw std::invalid_argument(
                "LJ wall requires positive finite epsilon, sigma and cutoff");
        const double s3 = sigma * sigma * sigma;
        const double s6 = s3 * s3;
        if constexpr (P == 9) {
            a = (2.0 / 15) * epsilon * s6 * s3;
            b = epsilon * s3;
        } else {
            a = 4 * epsilon * s6 * s6;
            b = 4 * epsilon * s6;
        }
        pa = P * a;
        qb = (P - 6) * b;
        offset = evaluate(cutoff).energy;
    }

    [[noreturn]] void throw_contact(int bad, double coordinate) const {
        throw std::runtime_error("Particle on or inside fix wall surface: atom "
                                 + std::to_string(bad) + " on axis "
                                 + "xyz"[axis] + ", plane "
                                 + std::to_string(plane) + ", coordinate "
                                 + std::to_string(coordinate));
    }

    struct Point {
        double energy, normal_force;
    };

    // Caller checks the open interval (0, cutoff). Return U and -dU/dd.
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        Point evaluate(double d) const {
        const double t = 1 / d, t2 = t * t, t6 = t2 * t2 * t2;
        const double tq = P == 9 ? t2 * t : t6;
        return {tq * (a * t6 - b) - offset, t * tq * (pa * t6 - qb)};
    }
};
} // namespace ATV::md::internal
