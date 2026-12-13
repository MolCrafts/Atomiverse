#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_VWN_HD __host__ __device__
#else
#define ATV_VWN_HD
#endif

namespace ATV::electronic::internal {

ATV_VWN_HD inline double vwn5_curvature(double root, double amplitude,
                                        double shift, double linear,
                                        double constant) {
    const double base = root * root + linear * root + constant;
    const double factor = -linear * shift / (shift * shift + linear * shift + constant);
    const auto term = [&](double offset) {
        return -2 / ((root - offset) * (root - offset)) - 2 / base
               + 2 * (root + linear + offset) * (2 * root + linear) / (base * base);
    };
    return amplitude * (term(0) + factor * term(shift));
}

struct VwnSpin {
    double zeta, fz, dfz, fpp_zero;

    ATV_VWN_HD double interpolate(double para, double ferro, double spin) const {
        const double z4 = zeta * zeta * zeta * zeta;
        return para + spin * fz / fpp_zero * (1.0 - z4) + (ferro - para) * fz * z4;
    }

    ATV_VWN_HD double angular_derivative(double para, double ferro, double spin) const {
        const double z4 = zeta * zeta * zeta * zeta;
        const double dz4 = 4 * zeta * zeta * zeta;
        return spin / fpp_zero * (dfz * (1 - z4) - fz * dz4)
               + (ferro - para) * (dfz * z4 + fz * dz4);
    }

    ATV_VWN_HD double minority_slope(
        double rho, double root, double tail, double root_a, double root_b,
        double dec_dx, double mixed, double energy_gap, double ac,
        double para, double ferro, double spin) const {
        const double z4 = zeta * zeta * zeta * zeta;
        const double dz4 = 4 * zeta * zeta * zeta;
        const double radial2 = para * (1 - fz * z4) + ferro * fz * z4
                               + spin * fz * (1 - z4) / fpp_zero;
        const double weighted = fpp_zero / 2 * (tail / (root_a * root_a) + root_b);
        const double stiffness = ac / fpp_zero;
        const double contrast = energy_gap - stiffness;
        const double angular = weighted * (stiffness + contrast * z4)
                               + tail * contrast * (2 * dfz * dz4 + 12 * fz * zeta * zeta);
        return (-root / 6 * (5 * dec_dx / 6 - root * radial2 / 6 - (1 + zeta) * mixed)
                - tail * root * mixed / 6 - (1 + zeta) * angular) / rho;
    }
};

}

#undef ATV_VWN_HD
