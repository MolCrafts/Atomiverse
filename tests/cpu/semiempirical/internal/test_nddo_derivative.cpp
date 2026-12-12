/// @file tests/cpu/semiempirical/internal/test_nddo_derivative.cpp
/// @brief Unit tests of cpu/semiempirical/internal/nddo_derivative.h: the
///        forward-mode `NDDODerivative` arithmetic and the analytic pair
///        derivatives `hcore_pair_derivative` / `two_center_integral_derivative`
///        against central differences of the value kernels, without any SCF
///        iteration. The whole-method energy/force pins remain regression gates.
#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/internal/nddo_derivative.h"
#include "atomiverse/semiempirical/rm1_parameters.h"

using namespace ATV::cpu::semiempirical;

namespace {

/// Every supported sp element (AM1 and RM1) paired with H and C, at a generic
/// position, the four polar axes and just off/on a near-degenerate axis.
/// `fn(pair, pi, pj, pos)` runs under a SCOPED_TRACE naming the case.
template <class Fn>
void for_each_sp_pair(Fn&& fn) {
    for (const auto method : {ATV::semiempirical::SemiEmpiricalMethod::AM1,
                              ATV::semiempirical::SemiEmpiricalMethod::RM1}) {
        for (int z = 1; z <= 100; ++z) {
            const auto* pi = ATV::semiempirical::nddo_parameter(method, z);
            if (!pi || pi->n_orbitals > 4 || pi->n_orbitals == 0)
                continue;
            for (int zj : {1, 6}) {
                const auto* pj = ATV::semiempirical::nddo_parameter(method, zj);
                NDDOSystem pair;
                pair.method = method;
                pair.atoms = {{zj, 0, pj->n_orbitals - 1, pj->n_orbitals,
                               pj->core_charge, pj},
                              {z, pj->n_orbitals,
                               pj->n_orbitals + pi->n_orbitals - 1,
                               pi->n_orbitals, pi->core_charge, pi}};
                pair.n_orbitals = pi->n_orbitals + pj->n_orbitals;
                for (const auto pos :
                     {std::array<double, 3>{0.73, -0.38, 1.17},
                      std::array<double, 3>{0, 0, 1.43},
                      std::array<double, 3>{0, 0, -1.43},
                      std::array<double, 3>{1.43, 0, 0},
                      std::array<double, 3>{0, 1.43, 0},
                      std::array<double, 3>{0.6, 0, 0.8 - 1e-8},
                      std::array<double, 3>{0.6, 0, 0.8 + 1e-8}}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "method=" << int(method) << " Z=" << z
                                 << "," << zj << " pos=" << pos[0] << ","
                                 << pos[1] << "," << pos[2]);
                    fn(pair, *pi, *pj, pos);
                }
            }
        }
    }
}

/// Pair with two 9-orbital atoms: outside the fixed sp capacity.
NDDOSystem make_spd_pair() {
    NDDOSystem pair;
    const auto* p = ATV::semiempirical::nddo_parameter(
        ATV::semiempirical::SemiEmpiricalMethod::AM1, 6);
    pair.atoms = {{6, 0, 8, 9, p->core_charge, p},
                  {6, 9, 17, 9, p->core_charge, p}};
    pair.n_orbitals = 18;
    return pair;
}

} // namespace

TEST(NDDODerivative, ArithmeticAppliesChainRule) {
    internal::NDDODerivative x{1.3, {1.0, 0.0, 0.0}};
    internal::NDDODerivative y{0.7, {0.0, 1.0, 0.0}};
    const auto f =
        internal::exp(x * y) / internal::sqrt(x) + internal::pow(y, 3);
    EXPECT_NEAR(f.value,
                std::exp(1.3 * 0.7) / std::sqrt(1.3) + std::pow(0.7, 3), 1e-14);
    EXPECT_NEAR(f.gradient[0],
                std::exp(1.3 * 0.7) / std::sqrt(1.3) * (0.7 - 0.5 / 1.3),
                1e-14);
    EXPECT_NEAR(f.gradient[1],
                std::exp(1.3 * 0.7) * std::sqrt(1.3) + 3 * 0.7 * 0.7, 1e-14);
    EXPECT_EQ(f.gradient[2], 0.0);
}

TEST(NddoDerivative, HcorePairDerivativeMatchesFiniteDifference) {
    constexpr double h = 1e-5;
    for_each_sp_pair([&](const NDDOSystem& pair,
                         const ATV::semiempirical::AM1Parameter&,
                         const ATV::semiempirical::AM1Parameter&,
                         const std::array<double, 3>& pos) {
        std::array<std::array<ATV::StorageReal, 2>, 3> xyz{};
        for (int d = 0; d < 3; ++d)
            xyz[d][1] = pos[d];
        const auto dh = internal::hcore_pair_derivative(pair, pos, {0, 0, 0});
        // Bounded outputs must initialize unused slots even when successive
        // calls change from p-containing to s-only pairs.
        const int packed = pair.n_orbitals * (pair.n_orbitals + 1) / 2;
        for (int d = 0; d < 3; ++d)
            for (int k = packed; k < 36; ++k)
                EXPECT_EQ(dh[d].packed_hcore[k], 0.0);
        for (int d = 0; d < 3; ++d) {
            xyz[d][1] = pos[d] + h;
            const auto hp = NDDOHCoreBuilder{}.build(
                pair, xyz[0].data(), xyz[1].data(), xyz[2].data());
            xyz[d][1] = pos[d] - h;
            const auto hm = NDDOHCoreBuilder{}.build(
                pair, xyz[0].data(), xyz[1].data(), xyz[2].data());
            xyz[d][1] = pos[d];
            EXPECT_NEAR(dh[d].nuclear_repulsion_ev,
                        (hp.nuclear_repulsion_ev - hm.nuclear_repulsion_ev)
                            / (2 * h),
                        2e-6);
            for (std::size_t k = 0; k < hp.packed_hcore.size(); ++k)
                EXPECT_NEAR(dh[d].packed_hcore[k],
                            (hp.packed_hcore[k] - hm.packed_hcore[k]) / (2 * h),
                            2e-6)
                    << "axis=" << d << " hcore=" << k;
        }
    });
}

TEST(NddoDerivative, TwoCenterIntegralDerivativeMatchesFiniteDifference) {
    constexpr double h = 1e-5;
    for_each_sp_pair([&](const NDDOSystem& pair,
                         const ATV::semiempirical::AM1Parameter& pi,
                         const ATV::semiempirical::AM1Parameter& pj,
                         const std::array<double, 3>& pos) {
        std::array<std::array<ATV::StorageReal, 2>, 3> xyz{};
        for (int d = 0; d < 3; ++d)
            xyz[d][1] = pos[d];
        const auto dw = internal::two_center_integral_derivative(
            pair, xyz[0].data(), xyz[1].data(), xyz[2].data(), 1, 0);
        // Unused slots stay zero when the pair shrinks from sp to s-only.
        const int pair_count_i = pi.n_orbitals * (pi.n_orbitals + 1) / 2;
        const int pair_count_j = pj.n_orbitals * (pj.n_orbitals + 1) / 2;
        for (int d = 0; d < 3; ++d)
            for (int k = pair_count_i * pair_count_j; k < 100; ++k)
                EXPECT_EQ(dw[d][k], 0.0);
        for (int d = 0; d < 3; ++d) {
            xyz[d][1] = pos[d] + h;
            NDDOTwoCenterIntegralBlock wp;
            build_two_center_integral_block(pair, xyz[0].data(), xyz[1].data(),
                                            xyz[2].data(), 1, 0, wp);
            xyz[d][1] = pos[d] - h;
            NDDOTwoCenterIntegralBlock wm;
            build_two_center_integral_block(pair, xyz[0].data(), xyz[1].data(),
                                            xyz[2].data(), 1, 0, wm);
            xyz[d][1] = pos[d];
            for (int k = 0; k < wp.n_pairs_i * wp.n_pairs_j; ++k)
                EXPECT_NEAR(dw[d][k], (wp.values[k] - wm.values[k]) / (2 * h),
                            2e-6)
                    << "axis=" << d << " eri=" << k;
        }
    });
}

TEST(NddoDerivative, HcorePairDerivativeRejectsPairOutsideSpCapacity) {
    NDDOSystem pair = make_spd_pair();
    EXPECT_THROW(internal::hcore_pair_derivative(pair, {1, 0, 0}, {0, 0, 0}),
                 std::runtime_error);
    pair.atoms.clear();
    EXPECT_THROW(internal::hcore_pair_derivative(pair, {1, 0, 0}, {0, 0, 0}),
                 std::runtime_error);
}

TEST(NddoDerivative, TwoCenterIntegralDerivativeRejectsPairOutsideSpCapacity) {
    const NDDOSystem pair = make_spd_pair();
    std::array<ATV::StorageReal, 2> x{0, 1}, y{}, z{};
    EXPECT_THROW(internal::two_center_integral_derivative(
                     pair, x.data(), y.data(), z.data(), 1, 0),
                 std::runtime_error);
}
