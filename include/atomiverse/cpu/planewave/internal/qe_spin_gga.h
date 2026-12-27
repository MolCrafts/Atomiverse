/// @file cpu/planewave/internal/qe_spin_gga.h
/// @brief Signed collinear MP1 grid samples in Hartree and Bohr.
#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu::pw::internal {
struct XcPointInput {
    double rho[2]{};
    double gradient[2][3]{};
};
struct XcPointOutput {
    AccReal energy = 0;
    AccReal potential[2]{};
    AccReal flux[2][3]{};
};

// QE 7.6 XClib/qe_funct_corr_lda_lsda.f90, pw_spin. These rounded
// PW92 coefficients and the exact endpoint differ from libxc's PW_MOD.
// Compute all radial terms once, even when gcc_spin caps the polarization.
inline XcPointOutput qe_spin_gga(const XcPointInput& input,
                                 electronic::PbeParameters params) {
    using namespace electronic::internal;
    XcPointOutput out;
    const double a = input.rho[0], b = input.rho[1], n = a + b;
    const double magnitude = std::abs(n);
    constexpr double small = 1e-10, threshold = 1e-6;
    if (magnitude <= small)
        return out;
    const double root = std::cbrt(magnitude);
    const double rs = 0.6203504908994 / root;
    const double r = std::sqrt(rs);
    struct Radial {
        double energy, potential;
    };
    const auto channel = [=](double A, double alpha, double b1, double b2,
                             double b3, double b4) {
        const double q = 2 * A * r * (b1 + r * (b2 + r * (b3 + r * b4)));
        const double dq =
            A * r * (b1 + r * (2 * b2 + r * (3 * b3 + r * 4 * b4)));
        const double l = std::log1p(1 / q);
        const double e = -2 * A * (1 + alpha * rs) * l;
        return Radial{e, e
                             + 2 * A / 3
                                   * (alpha * rs * l
                                      - (1 + alpha * rs) * dq / (q * (1 + q)))};
    };
    const auto p = channel(.031091, .21370, 7.5957, 3.5876, 1.6382, .49294);
    const auto f = channel(.015545, .20548, 14.1189, 6.1977, 3.3662, .62517);
    const auto stiffness =
        channel(.016887, .11125, 10.357, 3.6231, .88026, .49671);
    struct Correlation {
        double energy, potential[2], up, down;
    };
    const auto correlation = [=](double z) {
        const double up = std::cbrt(1 + z), down = std::cbrt(1 - z);
        double blend, derivative;
        spin_interpolation(1 + z, 1 - z, up, down, blend, derivative);
        const double z3 = z * z * z, z4 = z3 * z;
        const double alpha = -stiffness.energy / 1.709921;
        const double delta = f.energy - p.energy - alpha;
        const double e = p.energy + blend * (alpha + z4 * delta);
        const double dz =
            derivative * (alpha + z4 * delta) + 4 * z3 * blend * delta;
        const double v = p.potential
                         + blend
                               * ((f.potential - p.potential) * z4
                                  - stiffness.potential * (1 - z4) / 1.709921);
        return Correlation{e, {v + (1 - z) * dz, v - (1 + z) * dz}, up, down};
    };
    const double raw = (a - b) / magnitude;
    const double z = std::clamp(raw, -1., 1.);
    const auto local = correlation(z);
    const double ex = -kSlaterExchange * root;
    out.energy = n
                 * (local.energy
                    + 0.5 * ex * ((1 + z) * local.up + (1 - z) * local.down));
    out.potential[0] = local.potential[0] + 4. / 3 * ex * local.up;
    out.potential[1] = local.potential[1] + 4. / 3 * ex * local.down;
    if (n <= small)
        return out;

    // gcx_spin applies the enhancement to each original positive spin.
    double sigma[2]{}, total[3], norm = 0;
    for (int d = 0; d < 3; ++d) {
        const double x = input.gradient[0][d], y = input.gradient[1][d];
        sigma[0] += x * x;
        sigma[1] += y * y;
        total[d] = x + y;
        norm += total[d] * total[d];
    }
    for (int s = 0; s < 2; ++s) {
        const double rho = input.rho[s];
        if (rho <= small || std::sqrt(sigma[s]) <= small)
            continue;
        const double c = std::cbrt(rho);
        double e, v, g;
        gga_exchange_spin(rho, c, sigma[s], e, v, g, params);
        const double slater = -kSlaterExchange * kCubeRootTwo * c;
        out.energy += e - rho * slater;
        out.potential[s] += v - 4. / 3 * slater;
        for (int d = 0; d < 3; ++d)
            out.flux[s][d] = 2 * g * input.gradient[s][d];
    }

    // gcc_spin rejects exterior points before pbec_spin regularizes
    // physical endpoints (QE 7.6 XClib/qe_funct_corr_gga.f90).
    if (n <= threshold || std::sqrt(norm) <= threshold || std::abs(raw) > 1)
        return out;
    const double capped = std::clamp(z, threshold - 1, 1 - threshold);
    const auto c = capped == z ? local : correlation(capped);
    const double phi = .5 * (c.up * c.up + c.down * c.down),
                 phi3 = phi * phi * phi;
    const double dphi = (1 / c.up - 1 / c.down) / 3;
    constexpr double gamma = .031091;
    const double ks2 =
        1.128379167095513 * 1.128379167095513 * 1.919158292677513 / rs;
    const double t2 = norm / (4 * phi * phi * ks2 * n * n);
    const double expm = std::expm1(-c.energy / (gamma * phi3));
    const double u = params.beta * t2 / gamma, y = u / expm,
                 denom = 1 + y + y * y;
    const double x = (1 + y) / denom, q = y * y * (2 + y) / (denom * denom);
    const double h = gamma * phi3 * std::log1p(u * x);
    const double scale = params.beta * t2 * phi3 / (1 + u * x);
    const double de = scale * q * (1 + expm) / (gamma * phi3 * expm);
    const double dt = scale * (x - q);
    const double dz = (3 * (h + de * c.energy) - 2 * dt) * dphi / phi;
    out.energy += n * h;
    for (int s = 0; s < 2; ++s) {
        out.potential[s] += h - 7. / 3 * dt - de * (c.potential[s] - c.energy)
                            + dz * ((s == 0 ? 1 : -1) - capped);
        for (int d = 0; d < 3; ++d)
            out.flux[s][d] += 2 * n * dt / norm * total[d];
    }
    return out;
}
} // namespace ATV::cpu::pw::internal
