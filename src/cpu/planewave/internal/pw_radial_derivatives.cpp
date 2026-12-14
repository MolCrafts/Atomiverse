#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::pw::internal {
namespace {
constexpr AccReal pi = AccReal(3.141592653589793238462643383279502884);
void require_nonnegative_finite(AccReal value) {
    if (!(value >= 0) || !std::isfinite(value))
        throw std::invalid_argument("NC reciprocal jet: invalid momentum");
}
} // namespace

AccReal RadialTransformTable::operator()(AccReal radius) const {
    require_nonnegative_finite(radius);
    const AccReal coordinate = radius * scale_;
    if (coordinate >= samples_.size() - AccReal(8))
        throw std::out_of_range("NC radial table: momentum outside mesh");
    const auto center = static_cast<std::ptrdiff_t>(coordinate);
    const AccReal fraction = coordinate - center;
    if (fraction <= std::numeric_limits<AccReal>::epsilon())
        return samples_[center];
    static constexpr auto weights = [] {
        std::array<AccReal, 16> result{};
        result[0] = 1;
        for (int index = 1; index < 16; ++index)
            result[index] = -result[index - 1] * (16 - index) / index;
        return result;
    }();
    AccReal numerator = 0, denominator = 0;
    for (int offset = -7; offset <= 8; ++offset) {
        const auto index = center + offset;
        const AccReal sample = index < 0 ? parity_ * samples_[-index]
                                         : samples_[index];
        const AccReal weight = weights[offset + 7] / (fraction - offset);
        numerator += weight * sample;
        denominator += weight;
    }
    return numerator / denominator;
}

RegularizedBesselJet regularized_bessel_jet(int l, AccReal x) {
    if (l < 0 || l > 3)
        throw std::invalid_argument("NC reciprocal jet: scalar l<=3 only");
    require_nonnegative_finite(x);
    // k_l(x)=j_l(x)/x^l has an even Taylor series. For |x|<=1 its
    // successive-term ratio is <=1/[2(k+1)(2l+2k+3)] and decreases.
    // Accumulate value and k'_l(x)/x directly, without subtracting two
    // almost equal values or dividing a vanishing f_l by q^l.
    if (x <= AccReal(1)) {
        const AccReal leading = l == 0   ? 1
                                : l == 1 ? AccReal(1.0 / 3)
                                : l == 2 ? AccReal(1.0 / 15)
                                         : AccReal(1.0 / 105);
        AccReal value = leading;
        AccReal derivative_term = -leading / AccReal(2 * l + 3);
        AccReal derivative = derivative_term;
        AccReal term = leading;
        const AccReal x2 = x * x;
        for (int k = 1; k <= 32; ++k) {
            term *= -x2 / (AccReal(2 * k) * AccReal(2 * l + 2 * k + 1));
            value += term;
            if (k > 1) {
                derivative_term *=
                    -x2 / (AccReal(2 * (k - 1)) * AccReal(2 * l + 2 * k + 1));
                derivative += derivative_term;
            }
            // Bound both tails using their next ratios; at x<=1 and k>=2
            // a geometric factor <=2 bounds every remaining term.
            if (k >= 2
                && 2 * std::abs(term) <= std::numeric_limits<AccReal>::epsilon()
                                             * std::abs(value)
                && 2 * std::abs(derivative_term)
                       <= std::numeric_limits<AccReal>::epsilon()
                              * std::abs(derivative))
                break;
        }
        return {value, derivative};
    }
    const AccReal j0 = std::sin(x) / x;
    const AccReal j1 = (j0 - std::cos(x)) / x;
    if (l == 0)
        return {j0, -j1 / x};
    const AccReal j2 = 3 * j1 / x - j0;
    if (l == 1)
        return {j1 / x, -j2 / (x * x)};
    const AccReal j3 = 5 * j2 / x - j1;
    if (l == 2)
        return {j2 / (x * x), -j3 / (x * x * x)};
    const AccReal j4 = 7 * j3 / x - j2;
    return {j3 / (x * x * x), -j4 / (x * x * x * x)};
}

namespace {
std::size_t local_points(const NcPotentialData& data) {
    data.validate_radial_mesh();
    if (data.v_loc.size() != data.r.size())
        throw std::invalid_argument("NC reciprocal jet: local mesh mismatch");
    auto points = data.r.size();
    if (data.upf_mesh) {
        const auto beyond = std::upper_bound(data.r.begin(), data.r.end(), 10);
        if (beyond != data.r.end())
            points = static_cast<std::size_t>(beyond - data.r.begin()) + 1;
        if (points % 2 == 0)
            --points;
    }
    return points;
}

template <bool NeedDerivative>
LocalFourierJet local_integral(const NcPotentialData& data, AccReal g,
                               std::size_t points, bool zero) {
    std::vector<AccReal> value(points), derivative(NeedDerivative ? points : 0);
    const AccReal z = static_cast<AccReal>(data.z_val);
    for (std::size_t ir = 0; ir < points; ++ir) {
        const AccReal r = data.r[ir];
        if (zero) {
            value[ir] = r * (r * data.v_loc[ir] + z);
            continue;
        }
        const AccReal x = g * r;
        const AccReal a = r * (r * data.v_loc[ir] + z * std::erf(r));
        value[ir] = a * regularized_bessel_jet(0, x).value;
        if constexpr (NeedDerivative)
            derivative[ir] = -r * a * x * regularized_bessel_jet(1, x).value;
    }
    return {data.integrate_radial(value),
            NeedDerivative && !zero ? data.integrate_radial(derivative) : 0};
}

template <bool NeedDerivative>
LocalFourierJet local_fourier_transform(const NcPotentialData& data, AccReal g,
                                        AccReal omega,
                                        const RadialTransformTable& table = {}) {
    require_nonnegative_finite(g);
    if (!(omega > 0) || !std::isfinite(omega))
        throw std::invalid_argument("NC reciprocal jet: invalid volume");
    const bool zero = g * g < AccReal(1e-16);
    const auto integral = !NeedDerivative && !zero && !table.empty()
                              ? LocalFourierJet{table(g), 0}
                              : local_integral<NeedDerivative>(
                                    data, g, local_points(data), zero);
    const AccReal pref = 4 * pi / omega;
    if (zero)
        return {pref * integral.value, 0};
    const AccReal g2 = g * g;
    const AccReal screen = data.z_val * std::exp(-g2 / 4);
    AccReal slope = 0;
    if constexpr (NeedDerivative)
        slope = pref
                * (integral.slope
                   + screen * (AccReal(.5) / g + 2 / (g2 * g)));
    return {pref * (integral.value - screen / g2), slope};
}

template <bool NeedDerivative>
ProjectorRadialJet projector_radial_transform(const NcPotentialData& data,
                                              std::size_t projector,
                                              AccReal q) {
    require_nonnegative_finite(q);
    data.validate_radial_mesh();
    if (projector >= data.kb.size())
        throw std::invalid_argument("NC reciprocal jet: invalid projector");
    const auto& p = data.kb[projector];
    if (p.l < 0 || p.l > 3 || p.radial_points < 3
        || p.radial_points > p.beta.size() || p.beta.size() > data.r.size())
        throw std::invalid_argument("NC reciprocal jet: invalid radial prefix");
    std::vector<AccReal> value(p.radial_points),
        derivative(NeedDerivative ? p.radial_points : 0);
    for (std::size_t ir = 0; ir < p.radial_points; ++ir) {
        const AccReal r = data.r[ir];
        const auto bessel = regularized_bessel_jet(p.l, q * r);
        const AccReal weight = std::pow(r, p.l + 1) * p.beta[ir];
        value[ir] = weight * bessel.value;
        if constexpr (NeedDerivative)
            derivative[ir] = weight * r * r * bessel.slope_over_x;
    }
    AccReal slope_over_q = 0;
    if constexpr (NeedDerivative)
        slope_over_q = data.integrate_radial(derivative);
    return {data.integrate_radial(value), slope_over_q};
}
} // namespace

LocalFourierJet nc_vloc_fourier_jet(const NcPotentialData& data, AccReal g,
                                    AccReal omega) {
    return local_fourier_transform<true>(data, g, omega);
}
void tabulate_local_potential(RadialTransformTable& table,
                              const NcPotentialData& data,
                              std::span<const Vec3> modes) {
    const auto points = local_points(data);
    table.tabulate_density_grid(modes, data.r[points - 1], [&](AccReal radius) {
        return local_integral<false>(data, radius, points, false).value;
    });
}
AccReal nc_vloc_fourier_value(const NcPotentialData& data, AccReal g,
                              AccReal omega, const RadialTransformTable& table) {
    return local_fourier_transform<false>(data, g, omega, table).value;
}
ProjectorRadialJet nc_projector_radial_jet(const NcPotentialData& data,
                                           std::size_t projector, AccReal q) {
    return projector_radial_transform<true>(data, projector, q);
}
AccReal nc_projector_radial_value(const NcPotentialData& data,
                                  std::size_t projector, AccReal q) {
    const auto radial = projector_radial_transform<false>(data, projector, q);
    return std::pow(q, data.kb[projector].l) * radial.value;
}

ProjectorCartesianJet nc_projector_cartesian_jet(const NcPotentialData& data,
                                                 std::size_t projector,
                                                 const Vec3& q) {
    for (int k = 0; k < 3; ++k)
        if (!std::isfinite(q[k]))
            throw std::invalid_argument("NC reciprocal jet: nonfinite q");
    const AccReal norm = std::sqrt(q.norm_squared());
    const auto radial = nc_projector_radial_jet(data, projector, norm);
    return radial.cartesian(data.kb[projector].l, q);
}

ProjectorCartesianJet ProjectorRadialJet::cartesian(int angular,
                                                    const Vec3& momentum) const {
    if (angular < 0 || angular > 3)
        throw std::invalid_argument("NC reciprocal jet: invalid angular momentum");
    ProjectorCartesianJet out{2 * angular + 1};
    std::array<AccReal, 7> h{};
    std::array<std::array<AccReal, 3>, 7> dh{};
    const AccReal x = momentum[0], y = momentum[1], z = momentum[2];
    if (angular == 0) {
        h[0] = 1 / std::sqrt(4 * pi);
    } else if (angular == 1) {
        const AccReal c = std::sqrt(3 / (4 * pi));
        h[0] = c * y;
        h[1] = c * z;
        h[2] = c * x;
        dh[0][1] = dh[1][2] = dh[2][0] = c;
    } else if (angular == 2) {
        const AccReal c = std::sqrt(15 / (4 * pi));
        const AccReal d = std::sqrt(5 / (16 * pi));
        h = {c * x * y, c * y * z, d * (2 * z * z - x * x - y * y), c * x * z,
             c * (x * x - y * y) / 2};
        dh[0] = {c * y, c * x, 0};
        dh[1] = {0, c * z, c * y};
        dh[2] = {-2 * d * x, -2 * d * y, 4 * d * z};
        dh[3] = {c * z, 0, c * x};
        dh[4] = {c * x, -c * y, 0};
    } else {
        const auto sector = std::sqrt(35 / (32 * pi));
        const auto mixed = std::sqrt(105 / (4 * pi));
        const auto polar = std::sqrt(21 / (32 * pi));
        const auto axial = std::sqrt(7 / (16 * pi));
        const auto diff = x * x - y * y;
        const auto cone = 4 * z * z - x * x - y * y;
        h = {sector * y * (3 * x * x - y * y), mixed * x * y * z,
             polar * y * cone, axial * z * (2 * z * z - 3 * (x * x + y * y)),
             polar * x * cone, mixed * z * diff / 2, sector * x * (x * x - 3 * y * y)};
        dh[0] = {6 * sector * x * y, 3 * sector * diff, 0};
        dh[1] = {mixed * y * z, mixed * x * z, mixed * x * y};
        dh[2] = {-2 * polar * x * y, polar * (cone - 2 * y * y), 8 * polar * y * z};
        dh[3] = {-6 * axial * x * z, -6 * axial * y * z,
                 3 * axial * (2 * z * z - x * x - y * y)};
        dh[4] = {polar * (cone - 2 * x * x), -2 * polar * x * y, 8 * polar * x * z};
        dh[5] = {mixed * x * z, -mixed * y * z, mixed * diff / 2};
        dh[6] = {3 * sector * diff, -6 * sector * x * y, 0};
    }
    for (int m = 0; m < out.components; ++m) {
        out.value[m] = value * h[m];
        for (int k = 0; k < 3; ++k)
            out.gradient[m][k] =
                value * dh[m][k] + slope_over_q * momentum[k] * h[m];
    }
    return out;
}
} // namespace ATV::cpu::pw::internal
