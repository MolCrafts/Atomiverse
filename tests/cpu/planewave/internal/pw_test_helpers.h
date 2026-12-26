/// @file tests/cpu/planewave/internal/pw_test_helpers.h
/// @brief Synthetic NC radial data shared by the CPU plane-wave internal
///        tests: a counting NC provider and analytic Gaussian KB projectors.
#pragma once

#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/electronic/norm_conserving_potential.h"

#include <array>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace atv_test::planewave {

inline constexpr double kPi = 3.1415926535897932384626433832795;

/// (−i)^l by repeated multiplication: the KB projector phase, computed
/// independently of the production table in projector_harmonics.h.
inline std::complex<double> minus_i_power(int l) {
    std::complex<double> out{1, 0};
    for (int k = 0; k < l; ++k)
        out *= std::complex<double>{0, -1};
    return out;
}

/// Provider with a smooth local potential that counts its callbacks.
/// `incomplete` makes the local callback leave its output unwritten.
class SampledNc final : public ATV::electronic::NormConservingPotential {
  public:
    int atomic_number() const noexcept override { return z; }
    int valence() const noexcept override { return val; }
    ATV::electronic::NcProjectorSetView projectors() const override {
        ++projector_calls;
        return {radius, jacobian, projector, coupling, {}, {}, core};
    }
    int z = 2, val = 2;
    std::vector<ATV::AccReal> radius{0, .5, 1, 1.5, 2};
    std::vector<ATV::AccReal> jacobian{.5, .5, .5, .5, .5};
    std::vector<ATV::AccReal> beta{0, .5, 1};
    std::array<ATV::electronic::NcProjectorView, 1> projector{{{0, beta}}};
    std::vector<ATV::AccReal> coupling{.4};
    std::vector<ATV::AccReal> core; ///< Optional NLCC ρ_c(r) on `radius`.
    mutable int local_calls = 0;
    mutable int projector_calls = 0;
    bool incomplete = false;

  protected:
    void evaluate_local(std::span<const ATV::AccReal> r,
                        std::span<ATV::AccReal> v,
                        std::span<ATV::AccReal> dv) const override {
        ++local_calls;
        if (incomplete)
            return;
        for (std::size_t i = 0; i < r.size(); ++i) {
            const auto q = 1 + r[i] * r[i];
            v[i] = -val / std::sqrt(q);
            dv[i] = val * r[i] / std::pow(q, 1.5);
        }
    }
};

template <class Method>
void check_provider_lifetime() {
    auto provider = std::make_shared<const SampledNc>();
    const std::weak_ptr<const SampledNc> observer = provider;
    {
        const Method method({provider}, 12.0, 1);
        provider.reset();
        ASSERT_FALSE(observer.expired());
        ASSERT_EQ(method.potentials.size(), 1u);
        EXPECT_EQ(method.potentials.front().get(), observer.lock().get());
    }
    EXPECT_TRUE(observer.expired());
}

template <class Method>
void check_invalid_providers() {
    EXPECT_THROW(Method({}, 12.0, 1), std::invalid_argument);
    const auto provider = std::make_shared<const SampledNc>();
    EXPECT_THROW(Method({provider, nullptr}, 12.0, 1), std::invalid_argument);
}

/// Five Gaussian KB projectors, interleaved 2x2 p / 3x3 s blocks, on a
/// uniform 0.001 Bohr mesh to r=10 (tails below 5e-18).
struct GaussianKb {
    ATV::cpu::pw::internal::NcPotentialData upf;
    std::vector<double> alpha{0.6, 0.4, 1.2, 0.9, 1.7};
};

inline GaussianKb gaussian_kb() {
    GaussianKb data;
    constexpr int angular[] = {1, 0, 1, 0, 0}; // interleaved 2x2 p / 3x3 s
    constexpr int nr = 10001;
    constexpr double dr =
        0.001; // Bohr; Gaussian exponential tails at r=10 are below 5e-18.
    data.upf.r.resize(nr);
    data.upf.rab.assign(nr, dr);
    data.upf.kb.resize(5);
    for (int ir = 0; ir < nr; ++ir)
        data.upf.r[ir] = ir * dr;
    for (int ip = 0; ip < 5; ++ip) {
        auto& projector = data.upf.kb[ip];
        projector.l = angular[ip];
        projector.beta.resize(nr);
        projector.radial_points = nr;
        for (int ir = 0; ir < nr; ++ir) {
            const double r = data.upf.r[ir];
            // UPF beta=r*p(r), p(r)=r^l exp(-alpha*r^2).
            projector.beta[ir] = std::pow(r, angular[ip] + 1)
                                 * std::exp(-data.alpha[ip] * r * r);
        }
    }
    data.upf.d_ij = {1,    0,    0.35, 0,    0, 0,   1.5, 0,   0.2,
                     -0.1, 0.35, 0,    2.5,  0, 0,   0,   0.2, 0,
                     0.75, 0.3,  0,    -0.1, 0, 0.3, 1.05}; // Ha, symmetric blocks
    return data;
}

/// Closed Gaussian/Bessel integral, independent of the production quadrature:
/// integral r^(l+2) exp(-a*r^2) j_l(q*r) dr
/// = sqrt(pi)*q^l*exp(-q^2/(4a)) / (2^(l+2)*a^(l+3/2)).
inline double gaussian_radial(int l, double alpha, double q) {
    return std::sqrt(kPi) * std::pow(q, l) * std::exp(-q * q / (4 * alpha))
           / (std::pow(2.0, l + 2) * std::pow(alpha, l + 1.5));
}

/// Hydrogen-like NC data: erf-screened local potential (sigma=.4) and two
/// Gaussian projectors per s/p/d/f channel with full in-channel coupling,
/// on a uniform 0.005 Bohr mesh of 4001 points.
inline ATV::cpu::pw::internal::NcPotentialData gaussian_nc_data() {
    ATV::cpu::pw::internal::NcPotentialData data;
    data.atomic_number = 1;
    data.z_val = 1;
    data.l_max = 3;
    constexpr int n = 4001;
    constexpr double dr = .005, sigma = .4;
    data.r.resize(n);
    data.rab.assign(n, dr);
    data.v_loc.resize(n);
    for (int i = 0; i < n; ++i) {
        const double r = i * dr;
        data.r[i] = r;
        data.v_loc[i] = i ? -std::erf(r / (std::sqrt(2.) * sigma)) / r
                          : -std::sqrt(2. / kPi) / sigma;
    }
    for (int l = 0; l <= 3; ++l)
        for (double alpha : {.7, 1.1}) {
            ATV::cpu::pw::internal::NcPotentialData::KBProjector p;
            p.l = l;
            p.radial_points = n;
            p.beta.resize(n);
            for (int i = 0; i < n; ++i)
                p.beta[i] = std::pow(data.r[i], l + 1)
                            * std::exp(-alpha * data.r[i] * data.r[i]);
            data.kb.push_back(std::move(p));
        }
    data.d_ij.assign(64, 0);
    for (int l = 0; l <= 3; ++l) {
        const int p = 2 * l;
        data.d_ij[8 * p + p] = .7;
        data.d_ij[8 * (p + 1) + p + 1] = 1.1;
        data.d_ij[8 * p + p + 1] = data.d_ij[8 * (p + 1) + p] = -.21;
    }
    data.validate();
    return data;
}

} // namespace atv_test::planewave
