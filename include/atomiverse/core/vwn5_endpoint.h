#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_VWN_HD __host__ __device__
#else
#define ATV_VWN_HD
#endif

namespace ATV::electronic::internal {

// VWN Padé channel at x = sqrt(r_s). A is in Hartree (libxc maple/vwn.mpl).
struct VwnChannel {
    double A, x0, b, c;

    ATV_VWN_HD double energy(double x) const {
        const double X = x * x + b * x + c;
        const double X0 = x0 * x0 + b * x0 + c;
        const double Q = sqrt(4.0 * c - b * b);
        const double angle = atan2(Q, 2.0 * x + b);
        return A * (log(x * x / X) + 2.0 * b / Q * angle
                    - b * x0 / X0
                          * (log((x - x0) * (x - x0) / X)
                             + 2.0 * (b + 2.0 * x0) / Q * angle));
    }

    ATV_VWN_HD double radial(double x) const {
        // (2x+b)^2 + Q^2 = 4X cancels Q in the arctan derivatives.
        const double X = x * x + b * x + c;
        const double X0 = x0 * x0 + b * x0 + c;
        const double dlog = 2.0 / (x - x0) - (2.0 * x + b) / X;
        return A * (2.0 / x - (2.0 * x + b) / X - b / X
                    - b * x0 / X0 * (dlog - (b + 2.0 * x0) / X));
    }

    ATV_VWN_HD double curvature(double x) const {
        const double X = x * x + b * x + c;
        const double X0 = x0 * x0 + b * x0 + c;
        const auto term = [&](double offset) {
            return -2 / ((x - offset) * (x - offset)) - 2 / X
                   + 2 * (x + b + offset) * (2 * x + b) / (X * X);
        };
        return A * (term(0) - b * x0 / X0 * term(x0));
    }
};

inline constexpr VwnChannel kVwnPara{0.0310907, -0.10498, 3.72744, 12.9352};

struct VwnSpin {
    double zeta, fz, dfz, fpp_zero;

    struct Channels {
        double para, ferro, spin;
    };

    // Energy per electron and both potentials. Only the signed continuation
    // needs the mixed derivative at the empty beta channel.
    template <bool lsda>
    ATV_VWN_HD static double correlation(double ra, double rb, double& alpha,
                                         double& beta, double* slope = nullptr) {
        constexpr double pi = 3.14159265358979323846;
        constexpr double floor = 1e-15; // libxc per-spin density threshold
        const double up = ra < floor ? floor : ra;
        const double down = rb < floor ? floor : rb;
        const double rho = up + down;
        const double x = sqrt(pow(3.0 / (4.0 * pi * rho), 1.0 / 3.0));
        const double z = (up - down) / rho;
        // Avoid cancellation in 1 ± z at an empty LSDA channel. Hybrid
        // functionals retain the original spin interpolation.
        const double za = lsda && ra == 0 ? 2 * up / rho : 1 + z;
        const double zb = lsda && rb == 0 ? 2 * down / rho : 1 - z;
        const double a13 = z == 0 ? 1 : cbrt(za);
        const double b13 = z == 0 ? 1 : cbrt(zb);
        constexpr double denom = 2 * (1.2599210498948732 - 1); // 2(cbrt(2)-1)
        const VwnSpin spin{z, (za * a13 + zb * b13 - 2) / denom,
                           (4.0 / 3.0) * (a13 - b13) / denom, 8 / (9 * denom)};
        constexpr auto p = kVwnPara;
        constexpr VwnChannel f{0.01554535, -0.32500, 7.06042, 18.0578};
        constexpr VwnChannel a{-1.0 / (6.0 * pi * pi), -0.0047584, 1.13107,
                               13.0045};
        const Channels energy{p.energy(x), f.energy(x), a.energy(x)};
        const Channels radial{p.radial(x), f.radial(x), a.radial(x)};
        const double epsilon = spin.interpolate(energy);
        const double dec_dx = spin.interpolate(radial);
        const double common = epsilon - x / 6.0 * dec_dx;
        const double angular = spin.angular_derivative(energy);
        alpha = common - (z - 1.0) * angular;
        beta = common - (z + 1.0) * angular;
        if (slope)
            *slope = spin.minority_slope(rho, x, zb, a13, b13, dec_dx, energy, radial,
                                    {p.curvature(x), f.curvature(x), a.curvature(x)});
        return epsilon;
    }

    ATV_VWN_HD double interpolate(Channels values) const {
        const auto [para, ferro, spin] = values;
        const double z4 = zeta * zeta * zeta * zeta;
        return para + spin * fz / fpp_zero * (1.0 - z4) + (ferro - para) * fz * z4;
    }

    ATV_VWN_HD double angular_derivative(Channels values) const {
        const auto [para, ferro, spin] = values;
        const double z4 = zeta * zeta * zeta * zeta;
        const double dz4 = 4 * zeta * zeta * zeta;
        return spin / fpp_zero * (dfz * (1 - z4) - fz * dz4)
               + (ferro - para) * (dfz * z4 + fz * dz4);
    }

    ATV_VWN_HD double minority_slope(
        double rho, double root, double tail, double root_a, double root_b,
        double dec_dx, Channels energy, Channels radial, Channels curvature) const {
        const double mixed = angular_derivative(radial);
        const double z4 = zeta * zeta * zeta * zeta;
        const double dz4 = 4 * zeta * zeta * zeta;
        const double radial2 = interpolate(curvature);
        const double weighted = fpp_zero / 2 * (tail / (root_a * root_a) + root_b);
        const double stiffness = energy.spin / fpp_zero;
        const double contrast = energy.ferro - energy.para - stiffness;
        const double angular = weighted * (stiffness + contrast * z4)
                               + tail * contrast * (2 * dfz * dz4 + 12 * fz * zeta * zeta);
        return (-root / 6 * (5 * dec_dx / 6 - root * radial2 / 6 - (1 + zeta) * mixed)
                - tail * root * mixed / 6 - (1 + zeta) * angular) / rho;
    }
};

// The positive part defines the vacuum test and the normalization of
// energy per electron. Keep the signed samples for the energy variation.
struct ProjectedSpinDensity {
    double alpha, beta;

    ATV_VWN_HD ProjectedSpinDensity(double a, double b)
        : alpha(a < 0 ? 0 : a), beta(b < 0 ? 0 : b) {}

    ATV_VWN_HD double total() const { return alpha + beta; }
    ATV_VWN_HD bool vacuum() const { return total() < 1e-12; }
};

struct LsdaPoint {
    double energy_density, vrho_alpha, vrho_beta;
};

// At least one channel must be above vacuum. Continue the energy linearly
// through an empty channel and differentiate that same energy in both spins.
ATV_VWN_HD inline LsdaPoint signed_lsda_point(double alpha, double beta) {
    const bool swap = alpha <= 0;
    const double a = swap ? beta : alpha;
    const double b = swap ? alpha : beta;
    const double occupied = b > 0 ? b : 0;
    double va, vb, slope;
    const double ec = VwnSpin::correlation<true>(
        a, occupied, va, vb, b < 0 ? &slope : nullptr);
    constexpr double cx = -0.7385587663820224 * 1.2599210498948732;
    const double ex_a = cx * cbrt(a), ex_b = cx * cbrt(occupied);
    double energy = (a + occupied) * ec + a * ex_a + occupied * ex_b;
    va += (4.0 / 3.0) * ex_a;
    vb += (4.0 / 3.0) * ex_b;
    if (b < 0) {
        energy += b * vb;
        va += b * slope;
    }
    return {energy, swap ? vb : va, swap ? va : vb};
}

}

#undef ATV_VWN_HD
