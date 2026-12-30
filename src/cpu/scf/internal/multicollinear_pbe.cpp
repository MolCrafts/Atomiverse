#include "atomiverse/cpu/scf/internal/multicollinear_pbe.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/electronic/internal/pbe_low_density.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
namespace xc = ATV::electronic::internal;
using Field = std::array<double, 4>;
constexpr auto pbe = ATV::electronic::kPbeParameters;

template <typename T>
struct Projection
{
    T energy;
    std::array<T, 4> charge, spin;
};

// For a projected spin field s, h = f + s.f_s. A dot denotes the
// derivative along s -> lambda s at lambda = 1, including grad s.
// h_t = f_t + dot(f_t), h_s = 2 f_s + dot(f_s). Each exchange channel
// has density r = (n +/- s)/2 and gradient g, so dot(r) = +/- s/2.
template <typename T>
void exchange(Projection<T>& h, const Field& t, const std::array<T, 4>& s, double sign, T r, T root,
              double energy_scale)
{
    if constexpr (std::is_same_v<T, double>)
    {
        if (r <= xc::kSpinDensityFloor)
            return;
    }
    const double half = 0.5 * sign;
    const T dr = half * s[0];
    const T relative = dr / r;
    std::array<T, 4> g{};
    T sigma(0.);
    T dsigma(0.);
    for (int d = 1; d < 4; ++d)
    {
        g[d] = 0.5 * t[d] + half * s[d];
        sigma += g[d] * g[d];
        dsigma += sign * g[d] * s[d];
    }

    // f = r L F(x), L proportional to r^(1/3), x = mu |g|^2 / (4 k_F^2 r^2).
    constexpr double scale = pbe.mu * 0.016455307846020557507;
    const T lda = -xc::kSlaterExchange * xc::kCubeRootTwo * root;
    const T coefficient = scale * root / (r * r * r);
    const T x = coefficient * xsimd::max(sigma, T(1e-40));
    const T dx = coefficient * dsigma - (8. / 3) * x * relative;
    const T inv = 1 / (pbe.kappa + x);
    const T ratio = pbe.kappa * inv;
    const T enhancement = 1 + x * ratio;
    const T slope = ratio * ratio;
    const T vr = (4. / 3) * lda * (enhancement - 2 * x * slope);
    const T dvr = vr * relative / 3 + (4. / 3) * lda * slope * dx * (4 * x * inv - 1);
    const T vg = 2 * lda * r * coefficient * slope;
    const T dvg = vg * (-(4. / 3) * relative - 2 * dx * inv);
    h.energy += energy_scale * r * lda * enhancement + dr * vr + 0.5 * vg * dsigma;
    h.charge[0] += 0.5 * (vr + dvr);
    h.spin[0] += half * (2 * vr + dvr);
    for (int d = 1; d < 4; ++d)
    {
        const T v = vg * g[d];
        const T dv = dvg * g[d] + vg * half * s[d];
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
template <typename T>
Projection<T> correlation(const Radial& radial, const Field& t, T z, T tangent, T up, T down, T u, T v)
{
    const T phi = 0.5 * (u * u + v * v);
    const T l = (1 / u - 1 / v) / (3 * phi);
    const T dl = -(1 / (up * u) + 1 / (down * v)) / (9 * phi) - l * l;
    constexpr double norm = 1 / xc::kSpinInterpolationDenominator;
    const T f = norm * (up * u + down * v - 2);
    const T df = (4. / 3) * norm * (u - v);
    const T ddf = (4. / 9) * norm * (1 / (u * u) + 1 / (v * v));
    const T z2 = z * z;
    const T z3 = z2 * z;
    const T z4 = z2 * z2;
    const double gap = radial.gap.g;
    const T blend = z4 * gap - radial.offset.g;
    const T ec = radial.paramagnetic.g + f * blend;
    const T dec = df * blend + 4 * f * z3 * gap;
    const T ddec = ddf * blend + (8 * df * z3 + 12 * f * z2) * gap;
    const T radial_blend = z4 * radial.gap.radial - radial.offset.radial;
    const T rs_ec = radial.paramagnetic.radial + f * radial_blend;
    const T drs_ec = df * radial_blend + 4 * f * z3 * radial.gap.radial;

    // Combine PW92 and the PBE correction in C = A log(1 - R/D),
    // A = gamma phi^3, y = ec/A, R = 1-exp(y), D = 1+q+q^2,
    // q = (beta/gamma) T / (exp(-y)-1), T proportional to |grad n|^2 n^(-7/3) phi^(-2).
    constexpr double gamma = 0.031090690869654895034;
    const T a = gamma * phi * phi * phi;
    const T y = ec / a;
    const T dy = dec / a - 3 * l * y;
    const T ddy = ddec / a - 6 * l * dy - (9 * l * l + 3 * dl) * y;
    const T b = xsimd::expm1(-y);
    const T r = b / (1 + b);
    const T q_scale = (pbe.beta / gamma) * radial.gradient_scale / (phi * phi * b);
    const T q = q_scale * radial.sigma;
    const T log_slope = dy / r - 2 * l;
    const T inv = 1 / (1 + q + q * q);
    const T k = q * (1 + 2 * q) * inv;
    const T dk = (q * (1 + 4 * q) * inv - k * k) * log_slope;
    const T arg = r * inv;
    const T c = a * xsimd::log1p(-arg);
    const T w = a * arg / (1 - arg);
    const T dw = w * (3 * l - (dy / b + k * log_slope) / (1 - arg));

    // C_y at fixed T and C_log(T) at fixed y, followed by their z derivatives.
    const T cy = w * (1 / b + k / r);
    const T dcy = dw * (1 / b + k / r) + w * (dy / (b * r) + dk / r + k * dy / (b * r));
    const T ct = w * k;
    const T dct = dw * k + w * dk;
    const T dc = 3 * l * c + cy * dy - 2 * l * ct;
    const T ddc = 3 * (dl * c + l * dc) + dcy * dy + cy * ddy - 2 * (dl * ct + l * dct);

    // h = n (C + z C'), dz/dn = -z/n. Differentiate q directly with
    // respect to sigma to keep the uniform-density limit regular.
    Projection<T> h{};
    h.spin.fill(T(0.));
    h.energy = t[0] * c + radial.density * tangent * dc;
    h.spin[0] = 2 * dc + tangent * ddc;
    const T radial_term = cy * rs_ec / a;
    const T dradial_term = (dcy * rs_ec + cy * drs_ec) / a - 3 * l * radial_term;
    h.charge[0] = c - z * (dc + tangent * ddc) - (radial_term + tangent * dradial_term + 7 * (ct + tangent * dct)) / 3;
    const T ks = q_scale * (1 + 2 * q) * inv;
    const T dks = ((1 + 4 * q) * q_scale * inv - ks * k) * log_slope;
    const T grad = 2 * radial.density * (w * ks + tangent * (dw * ks + w * dks));
    for (int d = 1; d < 4; ++d)
        h.charge[d] = grad * t[d];
    return h;
}
} // namespace

MulticollinearPbe::MulticollinearPbe(int spin_samples)
{
    const auto rule = lebedev_grid(spin_samples);
    for (auto& axis : axes_)
        axis.reserve(rule.size() / 2);
    weights_.reserve(rule.size() / 2);
    // Spin interchange makes h and the back-projected derivatives even.
    for (auto [x, y, z, weight] : rule)
    {
        if (z > 0 || (z == 0 && (y > 0 || (y == 0 && x > 0))))
        {
            axes_[0].push_back(x);
            axes_[1].push_back(y);
            axes_[2].push_back(z);
            weights_.push_back(2 * weight);
        }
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
    // Each lane integrates a different direction at the same spatial point.
    // A floored spin channel needs its own radial terms and exchange cutoff,
    // so evaluate the affected batch with the scalar form of the same equations.
    const auto accumulate = [&]<typename T>(const std::array<T, 3>& axis, T weight, T& energy, auto& potential) {
        std::array<T, 4> s{};
        for (int d = 0; d < 4; ++d)
            s[d] = axis[0] * fields[1][d] + axis[1] * fields[2][d] + axis[2] * fields[3][d];
        const T alpha = 0.5 * (n + s[0]);
        const T beta = 0.5 * (n - s[0]);
        T a = alpha;
        T b = beta;
        auto data = radial;
        T z = s[0] / n;
        if constexpr (std::is_same_v<T, double>)
        {
            a = std::max(alpha, xc::kSpinDensityFloor);
            b = std::max(beta, xc::kSpinDensityFloor);
            if (a != alpha || b != beta)
            {
                // Only the partials use the clipped total density. The energy
                // and tangent retain the original n and spin projection.
                data = radial_terms(a + b, sigma);
                z = (a - b) / data.density;
            }
        }
        else if (xsimd::any(xsimd::min(alpha, beta) <= T(xc::kSpinDensityFloor)))
        {
            return false;
        }
        const T up = 2 * a / data.density;
        const T down = 2 * b / data.density;
        const T u = xsimd::cbrt(up);
        const T v = xsimd::cbrt(down);
        const T tangent = s[0] / data.density;
        auto h = correlation(data, t, z, tangent, up, down, u, v);
        const double energy_scale = n / data.density;
        exchange(h, t, s, 1, alpha, data.spin_root * u, energy_scale);
        exchange(h, t, s, -1, beta, data.spin_root * v, energy_scale);
        energy += weight * h.energy;
        for (int d = 0; d < 4; ++d)
        {
            potential[0][d] += weight * h.charge[d];
            for (int i = 0; i < 3; ++i)
                potential[i + 1][d] += axis[i] * (weight * h.spin[d]);
        }
        return true;
    };

    using Batch = xsimd::batch<double>;
    Batch energy(0.);
    std::array<std::array<Batch, 4>, 4> potential;
    for (auto& row : potential)
        row.fill(Batch(0.));
    for (std::size_t first = 0; first < weights_.size(); first += Batch::size)
    {
        const auto count = std::min(Batch::size, weights_.size() - first);
        if (count == Batch::size)
        {
            const std::array axis{Batch::load_unaligned(axes_[0].data() + first),
                                  Batch::load_unaligned(axes_[1].data() + first),
                                  Batch::load_unaligned(axes_[2].data() + first)};
            if (accumulate(axis, Batch::load_unaligned(weights_.data() + first), energy, potential))
                continue;
        }
        for (std::size_t j = first; j < first + count; ++j)
        {
            accumulate(std::array{axes_[0][j], axes_[1][j], axes_[2][j]}, weights_[j], result.energy_density,
                       result.potential);
        }
    }
    // The reordered angular sums are checked to 1e-12 * max(1, |reference|).
    result.energy_density += xsimd::reduce_add(energy);
    for (int k = 0; k < 4; ++k)
    {
        for (int d = 0; d < 4; ++d)
            result.potential[k][d] += xsimd::reduce_add(potential[k][d]);
    }
    return result;
}
} // namespace ATV::cpu::scf::internal
