#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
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

RegularizedBesselJet regularized_bessel_jet(int l, AccReal x) {
    if (l < 0 || l > 2)
        throw std::invalid_argument("NC reciprocal jet: scalar l<=2 only");
    require_nonnegative_finite(x);
    // k_l(x)=j_l(x)/x^l has an even Taylor series. For |x|<=1 its
    // successive-term ratio is <=1/[2(k+1)(2l+2k+3)] and decreases.
    // Accumulate value and k'_l(x)/x directly, without subtracting two
    // almost equal values or dividing a vanishing f_l by q^l.
    if (x <= AccReal(1)) {
        const AccReal leading = l == 0   ? 1
                                : l == 1 ? AccReal(1.0 / 3)
                                         : AccReal(1.0 / 15);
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
    return {j2 / (x * x), -j3 / (x * x * x)};
}

namespace {
void require_local(const NcPotentialData& data) {
    data.validate_radial_mesh();
    if (data.v_loc.size() != data.r.size())
        throw std::invalid_argument("NC reciprocal jet: local mesh mismatch");
}

void require_volume(AccReal omega) {
    if (!(omega > 0) || !std::isfinite(omega))
        throw std::invalid_argument("NC reciprocal jet: invalid volume");
}

// Finite G = 0 part: r [r V(r) + Z] without the erf screen (QE's αZ term).
LocalFourierJet local_zero(const NcPotentialData& data, AccReal omega) {
    std::vector<AccReal> value(data.r.size());
    const AccReal z = static_cast<AccReal>(data.z_val);
    for (std::size_t ir = 0; ir < data.r.size(); ++ir) {
        const AccReal r = data.r[ir];
        value[ir] = r * (r * data.v_loc[ir] + z);
    }
    return {4 * pi / omega * data.integrate_radial(value), 0};
}

// Short-range jet plus the analytic erf-Coulomb part, g > 0.
LocalFourierJet local_from_short_range(LocalFourierJet sr, AccReal z, AccReal g,
                                       AccReal omega, bool slope) {
    const AccReal pref = 4 * pi / omega;
    const AccReal g2 = g * g;
    const AccReal screen = z * std::exp(-g2 / 4);
    return {
        pref * (sr.value - screen / g2),
        !slope ? AccReal(0)
               : pref * (sr.slope + screen * (AccReal(.5) / g + 2 / (g2 * g)))};
}

template <bool NeedDerivative>
LocalFourierJet local_fourier_transform(const NcPotentialData& data, AccReal g,
                                        AccReal omega) {
    require_nonnegative_finite(g);
    require_volume(omega);
    require_local(data);
    if (g * g < AccReal(1e-16)) // same branch as current operator
        return local_zero(data, omega);
    return local_from_short_range(
        nc_vloc_short_range_jet(data, g, NeedDerivative),
        static_cast<AccReal>(data.z_val), g, omega, NeedDerivative);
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
    if (p.l < 0 || p.l > 2 || p.radial_points < 3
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

LocalFourierJet nc_vloc_short_range_jet(const NcPotentialData& data, AccReal g,
                                        bool slope) {
    require_nonnegative_finite(g);
    require_local(data);
    std::vector<AccReal> value(data.r.size()),
        derivative(slope ? data.r.size() : 0);
    const AccReal z = static_cast<AccReal>(data.z_val);
    for (std::size_t ir = 0; ir < data.r.size(); ++ir) {
        const AccReal r = data.r[ir];
        const AccReal x = g * r;
        const AccReal a = r * (r * data.v_loc[ir] + z * std::erf(r));
        value[ir] = a * regularized_bessel_jet(0, x).value;
        if (slope)
            derivative[ir] = -r * a * x * regularized_bessel_jet(1, x).value;
    }
    return {data.integrate_radial(value),
            slope ? data.integrate_radial(derivative) : AccReal(0)};
}

LocalFourierTable::LocalFourierTable(const NcPotentialData& data, AccReal omega,
                                     bool slopes)
    : data_(&data), omega_(omega),
      zero_((require_volume(omega), require_local(data),
             local_zero(data, omega))),
      slopes_(slopes), short_range_([this, slopes](AccReal g) {
          return nc_vloc_short_range_jet(*data_, g, slopes);
      }) {}

LocalFourierJet LocalFourierTable::operator()(AccReal g) {
    require_nonnegative_finite(g);
    if (g * g < AccReal(1e-16))
        return zero_;
    return local_from_short_range(short_range_(g),
                                  static_cast<AccReal>(data_->z_val), g, omega_,
                                  slopes_);
}

LocalFourierJet nc_vloc_fourier_jet(const NcPotentialData& data, AccReal g,
                                    AccReal omega) {
    return local_fourier_transform<true>(data, g, omega);
}
AccReal nc_vloc_fourier_value(const NcPotentialData& data, AccReal g,
                              AccReal omega) {
    return local_fourier_transform<false>(data, g, omega).value;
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

ProjectorCartesianJet
ProjectorRadialJet::cartesian(int angular, const Vec3& momentum) const {
    if (angular < 0 || angular > 2)
        throw std::invalid_argument(
            "NC reciprocal jet: invalid angular momentum");
    ProjectorCartesianJet out{2 * angular + 1};
    std::array<AccReal, 5> h{};
    std::array<std::array<AccReal, 3>, 5> dh{};
    const AccReal x = momentum[0], y = momentum[1], z = momentum[2];
    if (angular == 0) {
        h[0] = 1 / std::sqrt(4 * pi);
    } else if (angular == 1) {
        const AccReal c = std::sqrt(3 / (4 * pi));
        h[0] = c * y;
        h[1] = c * z;
        h[2] = c * x;
        dh[0][1] = dh[1][2] = dh[2][0] = c;
    } else {
        const AccReal c = std::sqrt(15 / (4 * pi));
        const AccReal d = std::sqrt(5 / (16 * pi));
        h = {c * x * y, c * y * z, d * (2 * z * z - x * x - y * y), c * x * z,
             c * (x * x - y * y) / 2};
        dh[0] = {c * y, c * x, 0};
        dh[1] = {0, c * z, c * y};
        dh[2] = {-2 * d * x, -2 * d * y, 4 * d * z};
        dh[3] = {c * z, 0, c * x};
        dh[4] = {c * x, -c * y, 0};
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
