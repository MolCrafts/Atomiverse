#include "atomiverse/cpu/scf/internal/multicollinear_pbe.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/electronic/internal/pbe_low_density.h"

#include <algorithm>
#include <cmath>

namespace ATV::cpu::scf::internal
{
namespace
{
namespace xc = ATV::electronic::internal;
using Field = std::array<double, 4>;
constexpr auto pbe = ATV::electronic::kPbeParameters;

struct Projection
{
    double energy;
    Field charge, spin;
};

// For a projected spin field s, h = f + s.f_s. A dot denotes the
// derivative along s -> lambda s at lambda = 1, including grad s.
// h_t = f_t + dot(f_t), h_s = 2 f_s + dot(f_s). Each exchange channel
// has density r = (n +/- s)/2 and gradient g, so dot(r) = +/- s/2.
void exchange(Projection& h, const Field& t, const Field& s, double sign, double r, double root, double energy_scale)
{
    if (r <= xc::kSpinDensityFloor)
        return;
    const double half = 0.5 * sign;
    const double dr = half * s[0];
    const double relative = dr / r;
    Field g{};
    double sigma = 0;
    double dsigma = 0;
    for (int d = 1; d < 4; ++d)
    {
        g[d] = 0.5 * t[d] + half * s[d];
        sigma += g[d] * g[d];
        dsigma += sign * g[d] * s[d];
    }

    // f = r L F(x), L proportional to r^(1/3), x = mu |g|^2 / (4 k_F^2 r^2).
    constexpr double scale = pbe.mu * 0.016455307846020557507;
    const double lda = -xc::kSlaterExchange * xc::kCubeRootTwo * root;
    const double coefficient = scale * root / (r * r * r);
    const double x = coefficient * std::max(sigma, 1e-40);
    const double dx = coefficient * dsigma - (8. / 3) * x * relative;
    const double inv = 1 / (pbe.kappa + x);
    const double ratio = pbe.kappa * inv;
    const double enhancement = 1 + x * ratio;
    const double slope = ratio * ratio;
    const double vr = (4. / 3) * lda * (enhancement - 2 * x * slope);
    const double dvr = vr * relative / 3 + (4. / 3) * lda * slope * dx * (4 * x * inv - 1);
    const double vg = 2 * lda * r * coefficient * slope;
    const double dvg = vg * (-(4. / 3) * relative - 2 * dx * inv);
    h.energy += energy_scale * r * lda * enhancement + dr * vr + 0.5 * vg * dsigma;
    h.charge[0] += 0.5 * (vr + dvr);
    h.spin[0] += half * (2 * vr + dvr);
    for (int d = 1; d < 4; ++d)
    {
        const double v = vg * g[d];
        const double dv = dvg * g[d] + vg * half * s[d];
        h.charge[d] += 0.5 * (v + dv);
        h.spin[d] += half * (2 * v + dv);
    }
}

// PW92 radial functions and the spin-independent part of the squared
// reduced gradient are constant across the entire spin sphere.
struct Radial
{
    xc::Pw92Value paramagnetic, offset, gap;
    double gradient_scale, sigma, density, spin_root;
};

Radial radial_terms(double n, double sigma)
{
    const double root = std::cbrt(n);
    const double rs = 0.62035049089940001667 / root;
    const double sqrt_rs = std::sqrt(rs);
    const auto p = xc::pw92_log1p(rs, sqrt_rs, xc::kPW92_P);
    const auto ferro = xc::pw92_log1p(rs, sqrt_rs, xc::kPW92_F);
    const auto stiff = xc::pw92_log1p(rs, sqrt_rs, xc::kPW92_A);
    constexpr double stiffness = 0.58482236226346462073;
    const xc::Pw92Value offset{stiffness * stiff.g, stiffness * stiff.radial};
    return {p,
            offset,
            {ferro.g - p.g + offset.g, ferro.radial - p.radial + offset.radial},
            0.0393725328092147864 * root / (rs * n * n * n),
            sigma,
            n,
            root / xc::kCubeRootTwo};
}

// Correlation depends on the spin projection only through z = s/n.
// Primes below differentiate with respect to z at fixed n and grad n.
Projection correlation(const Radial& radial, const Field& t, double z, double tangent, double up, double down, double u,
                       double v)
{
    const double phi = 0.5 * (u * u + v * v);
    const double l = (1 / u - 1 / v) / (3 * phi);
    const double dl = -(1 / (up * u) + 1 / (down * v)) / (9 * phi) - l * l;
    constexpr double norm = 1 / xc::kSpinInterpolationDenominator;
    const double f = norm * (up * u + down * v - 2);
    const double df = (4. / 3) * norm * (u - v);
    const double ddf = (4. / 9) * norm * (1 / (u * u) + 1 / (v * v));
    const double z2 = z * z;
    const double z3 = z2 * z;
    const double z4 = z2 * z2;
    const double gap = radial.gap.g;
    const double blend = z4 * gap - radial.offset.g;
    const double ec = radial.paramagnetic.g + f * blend;
    const double dec = df * blend + 4 * f * z3 * gap;
    const double ddec = ddf * blend + (8 * df * z3 + 12 * f * z2) * gap;
    const double radial_blend = z4 * radial.gap.radial - radial.offset.radial;
    const double rs_ec = radial.paramagnetic.radial + f * radial_blend;
    const double drs_ec = df * radial_blend + 4 * f * z3 * radial.gap.radial;

    // Combine PW92 and the PBE correction in C = A log(1 - R/D),
    // A = gamma phi^3, y = ec/A, R = 1-exp(y), D = 1+q+q^2,
    // q = (beta/gamma) T / (exp(-y)-1), T proportional to |grad n|^2 n^(-7/3) phi^(-2).
    constexpr double gamma = 0.031090690869654895034;
    const double a = gamma * phi * phi * phi;
    const double y = ec / a;
    const double dy = dec / a - 3 * l * y;
    const double ddy = ddec / a - 6 * l * dy - (9 * l * l + 3 * dl) * y;
    const double b = std::expm1(-y);
    const double r = b / (1 + b);
    const double q_scale = (pbe.beta / gamma) * radial.gradient_scale / (phi * phi * b);
    const double q = q_scale * radial.sigma;
    const double log_slope = dy / r - 2 * l;
    const double inv = 1 / (1 + q + q * q);
    const double k = q * (1 + 2 * q) * inv;
    const double dk = (q * (1 + 4 * q) * inv - k * k) * log_slope;
    const double arg = r * inv;
    const double c = a * std::log1p(-arg);
    const double w = a * arg / (1 - arg);
    const double dw = w * (3 * l - (dy / b + k * log_slope) / (1 - arg));

    // C_y at fixed T and C_log(T) at fixed y, followed by their z derivatives.
    const double cy = w * (1 / b + k / r);
    const double dcy = dw * (1 / b + k / r) + w * (dy / (b * r) + dk / r + k * dy / (b * r));
    const double ct = w * k;
    const double dct = dw * k + w * dk;
    const double dc = 3 * l * c + cy * dy - 2 * l * ct;
    const double ddc = 3 * (dl * c + l * dc) + dcy * dy + cy * ddy - 2 * (dl * ct + l * dct);

    // h = n (C + z C'), dz/dn = -z/n. Differentiate q directly with
    // respect to sigma to keep the uniform-density limit regular.
    Projection h{};
    h.energy = t[0] * c + radial.density * tangent * dc;
    h.spin[0] = 2 * dc + tangent * ddc;
    const double radial_term = cy * rs_ec / a;
    const double dradial_term = (dcy * rs_ec + cy * drs_ec) / a - 3 * l * radial_term;
    h.charge[0] = c - z * (dc + tangent * ddc) - (radial_term + tangent * dradial_term + 7 * (ct + tangent * dct)) / 3;
    const double ks = q_scale * (1 + 2 * q) * inv;
    const double dks = ((1 + 4 * q) * q_scale * inv - ks * k) * log_slope;
    const double grad = 2 * radial.density * (w * ks + tangent * (dw * ks + w * dks));
    for (int d = 1; d < 4; ++d)
        h.charge[d] = grad * t[d];
    return h;
}
} // namespace

MulticollinearPbe::MulticollinearPbe(int spin_samples)
{
    const auto rule = lebedev_grid(spin_samples);
    directions_.reserve(rule.size() / 2);
    // Spin interchange makes h and the back-projected derivatives even.
    for (auto [x, y, z, weight] : rule)
    {
        if (z > 0 || (z == 0 && (y > 0 || (y == 0 && x > 0))))
            directions_.push_back({{x, y, z}, 2 * weight});
    }
}

MulticollinearPbe::Point MulticollinearPbe::evaluate(const Fields& fields) const
{
    Point result{};
    const auto& t = fields[0];
    const double n = t[0];
    if (n < xc::kSpinDensityFloor)
        return result;
    const double sigma = t[1] * t[1] + t[2] * t[2] + t[3] * t[3];
    const auto radial = radial_terms(n, sigma);
    for (const auto& [axis, weight] : directions_)
    {
        Field s{};
        for (int d = 0; d < 4; ++d)
            s[d] = axis[0] * fields[1][d] + axis[1] * fields[2][d] + axis[2] * fields[3][d];
        const double alpha = 0.5 * (n + s[0]);
        const double beta = 0.5 * (n - s[0]);
        // Only clipped projections change the total density entering the
        // partials. The energy per electron and the tangent still multiply
        // the original n and s, respectively.
        const double a = std::max(alpha, xc::kSpinDensityFloor);
        const double b = std::max(beta, xc::kSpinDensityFloor);
        const bool clipped = alpha != a || beta != b;
        const auto& data = clipped ? radial_terms(a + b, sigma) : radial;
        const double up = 2 * a / data.density;
        const double down = 2 * b / data.density;
        const double u = std::cbrt(up);
        const double v = std::cbrt(down);
        const double tangent = s[0] / data.density;
        const double z = clipped ? (a - b) / data.density : tangent;
        auto h = correlation(data, t, z, tangent, up, down, u, v);
        const double energy_scale = n / data.density;
        exchange(h, t, s, 1, alpha, data.spin_root * u, energy_scale);
        exchange(h, t, s, -1, beta, data.spin_root * v, energy_scale);
        result.energy_density += weight * h.energy;
        for (int d = 0; d < 4; ++d)
        {
            result.potential[0][d] += weight * h.charge[d];
            for (int i = 0; i < 3; ++i)
                result.potential[i + 1][d] += axis[i] * (weight * h.spin[d]);
        }
    }
    return result;
}
} // namespace ATV::cpu::scf::internal
