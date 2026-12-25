/// @file core/dynamics_math.h
/// @brief Scalar MD laws shared by host and device execution.
#pragma once

#include "atomiverse/core/precision.h"
#include <cmath>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_MD_HD __host__ __device__
#else
#define ATV_MD_HD
#endif

namespace ATV::md {

ATV_MD_HD inline BigInt degrees_of_freedom(BigInt atoms,
                                           BigInt constraints = 0) {
    const BigInt count = 3 * atoms - 3 - constraints;
    return count > 0 ? count : 0;
}

namespace internal {
// Combine both NH half-remaps before rounding at the coordinate scale.
// strain = expm1(dt * omega_dot), drift = dt * exp(dt * omega_dot / 2).
template <typename T>
ATV_MD_HD inline T nh_drift(T x, T v, T strain, T drift,
                            T* increment = nullptr) {
    // SHAKE also needs the displacement before rounding at bond scale.
    const T delta = std::fma(x, strain, v * drift);
    if (increment)
        *increment = delta;
    // Fixed axes use the same single rounding as the fixed-cell drift.
    if (strain == T(0))
        return std::fma(v, drift, x);
    return x + delta;
}

// Round the displacement before adding it to the coordinate. A second
// rounding at box scale would be amplified by 1/dt² in the reaction force.
template <typename T>
ATV_MD_HD inline T shake_predict(T x, T v, T force, T dt, T dtfsq_over_mass) {
    return x + std::fma(dtfsq_over_mass, force, dt * v);
}

// One SHAKE bond update. Return the pre-update relative residual so
// singular or infeasible bonds still reach the cluster convergence check.
template <typename T>
ATV_MD_HD inline T shake_update(T* xi, T* xj, const T* r, const T* ref, T d2,
                                T imi, T imj, T tolerance, bool isolated,
                                T& lambda, const T* increment = nullptr,
                                T cell_scale = 0) {
    // Fix the contraction order on host and device before cancellation.
    T sigma = std::fma(r[2], r[2], std::fma(r[1], r[1], r[0] * r[0])) - d2;
    const T error = std::abs(sigma) / d2;
    if (error <= tolerance)
        return error;

    const T dot = std::fma(r[2], ref[2], std::fma(r[1], ref[1], r[0] * ref[0]));
    const T inv_mass = imi + imj;
    const T b = T(2) * inv_mass * dot;
    if (std::abs(b) < T(1e-12))
        return error;

    // Coupled bonds take a Gauss-Seidel step. For an isolated bond
    // rationalize the smaller quadratic root to avoid cancellation.
    T g;
    if (isolated) {
        const T rr =
            std::fma(ref[2], ref[2], std::fma(ref[1], ref[1], ref[0] * ref[0]));
        // On a constrained bond, expand |ref + u|² - |ref|² before
        // adding u to ref. A box-scale rounding error would otherwise be
        // amplified by 1/dt² in the force. Only use this first trial when
        // it agrees to coordinate roundoff. Every convergence check uses
        // the actual minimum-image length, including the next iteration.
        if (increment) {
            T change = 0;
            for (int d = 0; d < 3; ++d)
                change = std::fma(increment[d], T(2) * ref[d] + increment[d],
                                  change);
            const T spacing = std::numeric_limits<T>::epsilon()
                              * (cell_scale + std::sqrt(d2));
            if (std::abs(change - sigma) <= T(4) * std::sqrt(d2) * spacing)
                sigma = change;
        }
        const T disc = b * b - T(4) * inv_mass * inv_mass * rr * sigma;
        if (disc < 0)
            return error;
        g = -T(2) * sigma / (b + std::copysign(std::sqrt(disc), b));
    } else {
        g = -sigma / b;
    }
    lambda += g;
    for (int d = 0; d < 3; ++d) {
        xi[d] += g * imi * ref[d];
        xj[d] -= g * imj * ref[d];
    }
    return error;
}
} // namespace internal

/// Frame stress stores extensive virial and kinetic contributions [eV].
template <typename T>
ATV_MD_HD inline T isotropic_pressure(const T* virial, const T* kinetic,
                                      T volume) {
    return (virial[0] + virial[1] + virial[2] + kinetic[0] + kinetic[1]
            + kinetic[2])
           / (T(3) * volume);
}

/// Update the kinetic pressure tensor after a diagonal velocity rescaling.
/// Voigt order is xx, yy, zz, xy, xz, yz.
template <typename T>
ATV_MD_HD inline void rescale_kinetic_stress(T* tensor, double x, double y,
                                             double z) {
    tensor[0] *= x * x;
    tensor[1] *= y * y;
    tensor[2] *= z * z;
    tensor[3] *= x * y;
    tensor[4] *= x * z;
    tensor[5] *= y * z;
}

/// Berendsen et al., JCP 81, 3684 (1984), doi:10.1063/1.448118.
/// Bound the volume factor before taking its cube root.
template <typename T>
ATV_MD_HD inline T berendsen_dilation(T pressure, T target, T dt, T damping,
                                      T bulk_modulus) {
    T volume_factor =
        T(1) - dt / (damping * bulk_modulus) * (target - pressure);
    volume_factor = volume_factor < T(0.5) ? T(0.5) : volume_factor;
    volume_factor = volume_factor > T(2) ? T(2) : volume_factor;
    return cbrt(volume_factor);
}

template <typename T>
ATV_MD_HD inline T ramp_target(T start, T stop, BigInt step, BigInt first,
                               BigInt last) {
    T fraction = T(0);
    if (last > first && step > first) {
        if (step >= last)
            fraction = T(1);
        else
            // Unsigned differences avoid signed overflow and retain short
            // intervals even after the absolute clock exceeds 2^53.
            fraction = T(std::uint64_t(step) - std::uint64_t(first))
                       / T(std::uint64_t(last) - std::uint64_t(first));
    }
    return start + fraction * (stop - start);
}

/// LAMMPS src/fix_nh.cpp, nhc_temp_integrate and nhc_press_integrate,
/// e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia Corporation.
/// Under Contract DE-AC04-94AL85000 the U.S. Government retains certain rights.
/// @param acceleration Outer-link accelerations carried across changes of target
/// temperature. At constant target their values can be reconstructed.
/// Martyna et al., JCP 97, 2635 (1992), doi:10.1063/1.463940.
/// The drag is applied at every backward link, never on the forward sweep.
ATV_MD_HD inline double nhc_half_step(double* position, double* velocity,
                                      const double* mass, int count,
                                      double& kinetic, double target_twice_ke,
                                      double kT, double half_dt, double drag,
                                      double* acceleration = nullptr) {
    const double quarter_dt = 0.5 * half_dt;
    const double eighth_dt = 0.5 * quarter_dt;
    const auto link_force = [&](int k) {
        if (k == 0) {
            if (acceleration && mass[0] == 0.0)
                return 0.0;
            return (2.0 * kinetic - target_twice_ke) / mass[0];
        }
        return (mass[k - 1] * velocity[k - 1] * velocity[k - 1] - kT) / mass[k];
    };
    for (int k = count - 1; k >= 0; --k) {
        const double factor =
            k + 1 < count ? exp(-velocity[k + 1] * eighth_dt) : 1.0;
        velocity[k] *= factor;
        const double force =
            (acceleration && k > 0) ? acceleration[k] : link_force(k);
        velocity[k] += force * quarter_dt;
        velocity[k] *= drag;
        velocity[k] *= factor;
    }
    const double scale = exp(-velocity[0] * half_dt);
    kinetic *= scale * scale;
    for (int k = 0; k < count; ++k)
        position[k] += velocity[k] * half_dt;
    for (int k = 0; k < count; ++k) {
        const double factor =
            k + 1 < count ? exp(-velocity[k + 1] * eighth_dt) : 1.0;
        velocity[k] *= factor;
        const double force = link_force(k);
        if (acceleration)
            acceleration[k] = force;
        velocity[k] += force * quarter_dt;
        velocity[k] *= factor;
    }
    return scale;
}

} // namespace ATV::md

#undef ATV_MD_HD
