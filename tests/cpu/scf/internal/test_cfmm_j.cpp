/// @file tests/cpu/scf/internal/test_cfmm_j.cpp
/// @brief Unit tests of `cpu::scf::internal::CfmmJ`
///        (cpu/scf/internal/cfmm_j.h): s|s monopole = overlap, complementary
///        near/far tables, and the far correction on H2O/STO-3G against the
///        dense direct J. No converged SCF.

#include <cmath>
#include <numbers>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/cfmm_j.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{

cpu::Frame make_h2o()
{
    cpu::Frame frame(3);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.1173;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 0.0;
    frame.span(kAtom_y)[1] = 0.7572;
    frame.span(kAtom_z)[1] = -0.4692;
    frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[2] = 0.0;
    frame.span(kAtom_y)[2] = -0.7572;
    frame.span(kAtom_z)[2] = -0.4692;
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

/// Two H atoms far apart so pure s|s far-field pairs exist
/// (need ≳ 50 Bohr ≈ 26 Å under the CFMM absolute far-field floor).
cpu::Frame make_h2_far()
{
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.0;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 40.0; // Å ≳ 75 Bohr — exercises multipole far
    frame.span(kAtom_y)[1] = 0.0;
    frame.span(kAtom_z)[1] = 0.0;
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

double max_abs_diff(const RealMatrix& A, const RealMatrix& B)
{
    double m = 0.0;
    const int n = static_cast<int>(A.shape(0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            m = std::max(m, std::abs(A(i, j) - B(i, j)));
    }
    return m;
}

} // namespace

TEST(CfmmJ, UnitMonopoleEqualsOverlapForSSDistributions)
{
    // H2 STO-3G: all AOs are s — unit monopole must match overlap.
    auto frame = make_h2_far();
    internal::IntegralWorkspace pack(frame, BasisSet::STO3G, 0,
                                     /*compute_eri=*/false);
    internal::CfmmJ cfmm(pack.shells, /*order=*/6, /*threshold=*/1e-9);
    cfmm.prepare();
    ASSERT_GT(cfmm.n_distributions(), 0);
    for (int d = 0; d < cfmm.n_distributions(); ++d)
    {
        if (!cfmm.distribution_spherical(d))
            continue;
        auto [i, j] = cfmm.distribution_aos(d);
        const double S =
            native::overlap(pack.shells[static_cast<std::size_t>(i)], pack.shells[static_cast<std::size_t>(j)]);
        EXPECT_NEAR(cfmm.unit_monopole(d), S, 1e-12) << "dist " << d << " ao (" << i << "," << j << ")";
    }
}

TEST(CfmmJ, PrepareSplitsPairsIntoDisjointNearAndFarTables)
{
    auto frame = make_h2_far();
    internal::IntegralWorkspace pack(frame, BasisSet::STO3G, 0,
                                     /*compute_eri=*/false);
    // Loose threshold → smaller extents → more far pairs.
    internal::CfmmJ cfmm(pack.shells, /*order=*/6, /*threshold=*/1e-3);
    cfmm.prepare();
    const int nd = cfmm.n_distributions();
    // Expected canonical pair count after Schwarz (upper bound).
    std::set<std::pair<int, int>> near_set;
    std::set<std::pair<int, int>> far_set;
    for (const auto& p : cfmm.near_pairs())
    {
        EXPECT_GE(p.first, p.second);
        EXPECT_TRUE(near_set.insert(p).second) << "duplicate near";
    }
    for (const auto& p : cfmm.far_pairs())
    {
        EXPECT_GE(p.first, p.second);
        EXPECT_TRUE(far_set.insert(p).second) << "duplicate far";
        EXPECT_EQ(near_set.count(p), 0u) << "pair in both near and far";
    }
    // Far path should be exercised on this stretched H2.
    EXPECT_GT(cfmm.far_pairs().size(), 0u);
    EXPECT_GT(cfmm.near_pairs().size(), 0u);
    // Union size ≤ nd*(nd+1)/2 (Schwarz may drop some).
    const std::size_t union_n = near_set.size() + far_set.size();
    EXPECT_LE(union_n, static_cast<std::size_t>(nd) * (nd + 1) / 2);
}

TEST(CfmmJ, ApplyFarCorrectionKeepsDirectJOfH2OSto3G)
{
    auto frame = make_h2o();
    internal::IntegralWorkspace pack(frame, BasisSet::STO3G, 0,
                                     /*compute_eri=*/false);
    const int n = pack.n_ao_cart();

    // A simple positive-semidefinite density (not from SCF).
    RealMatrix P = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
        P(i, i) = 0.5;
    // Off-diagonal coupling so the full matrix is exercised.
    if (n > 1)
    {
        P(0, 1) = P(1, 0) = 0.1;
    }

    internal::ExactJK exact;
    exact.prepare(pack.view(), /*memory_mb=*/0.0);
    RealMatrix J_direct;
    const internal::JKRequest request{&P, &J_direct};
    exact.compute(std::span<const internal::JKRequest>(&request, 1));

    // CFMM J = exact near-field baseline + far-pair multipole correction.
    internal::CfmmJ cfmm(pack.shells, /*order=*/10, /*threshold=*/1e-9);
    cfmm.prepare();
    ASSERT_TRUE(cfmm.far_pairs().empty());
    RealMatrix J_cfmm = J_direct;
    cfmm.apply_far_correction(P, J_cfmm);

    const double max_diff = max_abs_diff(J_cfmm, J_direct);
    EXPECT_EQ(max_diff, 0.0) << "max |J_CFMM - J_direct| = " << max_diff;
}

// Identical contracted functions at x=0 and 2 have a product centred at
// x=1 by reflection. At x=61 a unit s charge therefore sees S01 / 60 at
// order zero. The Gaussian product theorem gives the full direct limit
// as sum(q_pq / (61 - U_pq)), with erf equal to one at this separation.
TEST(CfmmJ, ApplyFarCorrectionResolvesDisplacedSignedProducts)
{
    const double exponents[] = {1, 0.25};
    const double coefficients[] = {1, -0.1};
    const double normalized = std::pow(2.0 / std::numbers::pi, 0.75);
    const std::vector<native::Shell> shells{{2, exponents, coefficients, {0, 0, 0}, 0, 0},
                                            {2, exponents, coefficients, {2, 0, 0}, 0, 0},
                                            {1, exponents, &normalized, {61, 0, 0}, 0, 0}};
    double overlap = 0;
    double direct = 0;
    for (int p = 0; p < 2; ++p)
    {
        for (int q = 0; q < 2; ++q)
        {
            const double zeta = exponents[p] + exponents[q];
            const double charge = coefficients[p] * coefficients[q] * std::pow(std::numbers::pi / zeta, 1.5) *
                                  std::exp(-4 * exponents[p] * exponents[q] / zeta);
            overlap += charge;
            direct += charge / (61 - 2 * exponents[q] / zeta);
        }
    }
    ASSERT_GT(std::abs(direct - overlap / 60), 1e-9);
    RealMatrix density = xt::zeros<double>({3, 3});
    density(0, 1) = 0.25;
    density(1, 0) = 0.75;
    density(2, 2) = 1;
    for (int order : {0, 10})
    {
        internal::CfmmJ cfmm(shells, order, 1e-9);
        cfmm.prepare();
        cfmm.prepare();
        ASSERT_FALSE(cfmm.near_pairs().empty());
        ASSERT_FALSE(cfmm.far_pairs().empty());
        RealMatrix correction = xt::zeros<double>({3, 3});
        cfmm.apply_far_correction(density, correction);
        const double expected = order == 0 ? overlap / 60 : direct;
        EXPECT_NEAR(direct + correction(2, 2), expected, 1e-13);
        EXPECT_NEAR(direct + correction(0, 1), expected, 1e-13);
        EXPECT_EQ(correction(1, 0), correction(0, 1));
    }
}
