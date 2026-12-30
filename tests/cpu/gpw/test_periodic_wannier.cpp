/// @file tests/cpu/gpw/test_periodic_wannier.cpp
/// @brief Unit tests of cpu/gpw/periodic_wannier.h. No SCF.

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/gpw/internal/occupied_links.h"
#include "atomiverse/cpu/gpw/periodic_wannier.h"
#include "support/reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using namespace ATV::cpu::gpw;

TEST(PeriodicWannier, DiamondBctBondMidpointsLieHalfwayBetweenAtoms)
{
    const double a = 5.43;
    const double t = a / std::numbers::sqrt2;
    const double edges[3] = {t, t, a};
    const double atoms[4][3] = {{0, 0, 0}, {t / 2, t / 2, a / 2}, {t / 2, 0, a / 4}, {0, t / 2, 3 * a / 4}};
    for (const auto& m : diamond_bct_bond_midpoints(a))
    {
        int touching = 0;
        for (const auto& atom : atoms)
        {
            double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                const double x = m[d] - atom[d];
                r2 += std::pow(x - edges[d] * std::round(x / edges[d]), 2);
            }
            touching += static_cast<int>(std::abs(std::sqrt(r2) - a * std::numbers::sqrt3 / 8) < 1e-12);
        }
        EXPECT_EQ(touching, 2);
    }
    EXPECT_THROW(diamond_bct_bond_midpoints(-1), std::invalid_argument);
}

TEST(PeriodicWannier, SettersRejectValuesOutsideTheirRangeForGpw)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    PeriodicWannier wannier;
    EXPECT_THROW(wannier.set_k_points({{2, 1, 2}, false, false}), std::invalid_argument);
    EXPECT_THROW(wannier.set_k_points({{2, 2, 2}, false, true}), std::invalid_argument);
    EXPECT_THROW(wannier.set_max_iter(-1), std::invalid_argument);
    EXPECT_THROW(wannier.set_convergence(0), std::invalid_argument);
    EXPECT_THROW(wannier.set_convergence(nan), std::invalid_argument);
    EXPECT_THROW(wannier.set_step(0), std::invalid_argument);
    EXPECT_THROW(wannier.set_projection(ATV::cpu::electronic::GaussianProjection{0.0, {}}), std::invalid_argument);
    EXPECT_TRUE(wannier.projection().has_value());
    wannier.set_projection(std::nullopt);
    EXPECT_FALSE(wannier.projection().has_value());
}

TEST(PeriodicWannier, ComputeRejectsMetal)
{
    GpwDft method{{Kind{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                        GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                  50.0,
                  ATV::cpu::xc::XCType::PADE};
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac);
    ATV::cpu::Frame frame(2);
    EXPECT_THROW((void)PeriodicWannier{}.compute(method, frame), std::invalid_argument);
}

// CP2K 2026.2 (9e9476c), GPW PBE, atomic guess, analytic CORE_PPL, EPS_DEFAULT 1e-12,
// EPS_SCF 1e-10, one 400 Ry grid (75³ or 90³), full 2³ mesh at ±1/4, weights 1/8.
// gpw_wannier.npy holds the occupied eigenvectors of KS_CSR_WRITE against S_CSR_WRITE
// (REAL_SPACE F, THRESHOLD 1e-14), in k, AO, band, real/imag order. Undo wrapping by
// multiplying each AO row by exp(2πi k·T) for its cell translation T, divide by the
// contraction norm and choose each band's phase to make its first coefficient real.
// PySCF 2.15.1 ft_aopair_kpts at q=k'-k+G, ket k', contracted with the occupied
// vectors projected onto symmetric H pairs, supplied the links to Wannier90 3.1.0
// (num_iter=1000, conv_tol=1e-12, conv_window=8). Final State "WF centre and spread"
// gives centers [Å] and orbital spreads [Å²], "Omega Total" the sum [Å²].
TEST(PeriodicWannier, LocalizeOccupiedMatchesHydrogenCentersAndSpreads)
{
    using Point = std::array<double, 3>;
    using Coefficients = std::vector<std::array<double, 2>>;
    const auto frozen = atv_test::Reference::load<std::array<Coefficients, 2>>("gpw_wannier");
    const Point positions[] = {{2.8, 2.7, 2.3}, {3.5, 3.0, 2.6}, {5.1, 4.7, 5.1}, {5.3, 5.4, 5.3}};
    const Point trials[] = {{3.15, 2.85, 2.45}, {5.2, 5.05, 5.2}};
    const GaussianBasis basis(molrs::Element::H, "DZV-GTH-PADE");
    const GthPotential potential(molrs::Element::H, "GTH-PBE-q1");
    struct Case
    {
        int bands;
        bool uks;
        double side;
        std::vector<Point> centers;
        std::vector<double> spreads;
        double total;
    };
    // The singlet has identical alpha and beta manifolds, each with the RKS spatial orbital.
    const Case cases[] = {{1, false, 6, {{3.15, 2.85, 2.45}}, {0.73517274}, 0.735172738},
                          {1, true, 6, {{3.15, 2.85, 2.45}}, {0.73517274}, 0.735172738},
                          {2,
                           false,
                           7,
                           {{3.150511, 2.850346, 2.450442}, {5.199677, 5.049398, 5.199572}},
                           {0.74419899, 0.70211158},
                           1.446310571}};
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(testing::Message() << "bands=" << ref.bands << " UKS=" << ref.uks);
        std::vector<internal::GpwAtom> atoms;
        for (int i = 0; i < 2 * ref.bands; ++i)
        {
            Point pos = positions[i];
            for (double& x : pos)
                x *= ATV::units::kAngstromInBohr;
            atoms.emplace_back(pos.data(), basis, potential);
        }
        const double edge = ref.side * ATV::units::kAngstromInBohr;
        const internal::GpwGeometry geometry(std::move(atoms), {edge, edge, edge}, 400, 1e-12, true,
                                             internal::GpwGridTables::none);
        PeriodicWannier wannier;
        wannier.set_k_points({{2, 2, 2}, false, false});
        GpwResult bands;
        bands.converged = true;
        const auto& coefficients = frozen[ref.bands - 1];
        const auto points = ATV::cpu::electronic::sample_kpoints(wannier.k_points());
        bands.n_kpts = static_cast<int>(points.size());
        ASSERT_EQ(coefficients.size(), points.size() * geometry.ao.nb() * ref.bands);
        auto next = coefficients.begin();
        for (const auto& k : points)
        {
            bands.k_frac.push_back(std::to_array(k.frac));
            auto& c = bands.C_k.emplace_back(ATV::cpu::linalg::CplxMatrix::from_shape(
                {static_cast<std::size_t>(geometry.ao.nb()), static_cast<std::size_t>(ref.bands)}));
            for (auto& z : c)
            {
                z = {(*next)[0], (*next)[1]};
                ++next;
            }
        }
        if (ref.uks)
            bands.C_k_beta = bands.C_k;
        const auto down = ref.uks ? std::optional{ref.bands} : std::nullopt;
        const auto localize = [&] {
            return internal::localize_occupied(wannier, geometry, bands, ref.bands, down, 1e-12);
        };
        wannier.set_projection(std::nullopt);
        if (!ref.uks && ref.bands == 1)
        {
            wannier.set_max_iter(0);
            const auto initial = localize();
            EXPECT_TRUE(initial.converged);
            EXPECT_EQ(initial.iterations, 0);
            EXPECT_EQ(initial.total_spread, initial.total_spread_initial);
            wannier.set_max_iter(1);
            wannier.set_convergence(1e-14);
            const auto limited = localize();
            EXPECT_FALSE(limited.converged);
            EXPECT_EQ(limited.iterations, 1);
            EXPECT_EQ(initial.iterations, 0);
        }
        wannier.set_max_iter(1000);
        wannier.set_convergence(1e-9);
        for (bool projected : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "projected=" << projected);
            if (projected)
                wannier.set_projection(ATV::cpu::electronic::GaussianProjection{1.0, {trials, trials + ref.bands}});
            const auto result = localize();
            ASSERT_TRUE(result.scf_converged && result.converged);
            const int channels = ref.uks ? 2 : 1;
            EXPECT_EQ(result.n_wann_up, ref.uks ? 1 : 0);
            EXPECT_EQ(result.n_wann_dn, ref.uks ? 1 : 0);
            EXPECT_EQ(result.spin, (ref.uks ? std::vector<int>{0, 1} : std::vector<int>{}));
            ASSERT_EQ(result.n_wann, ref.bands * channels);
            ASSERT_EQ(result.centers.size(), ref.centers.size() * channels);
            ASSERT_EQ(result.spreads.size(), result.centers.size());
            EXPECT_NEAR(result.total_spread, std::accumulate(result.spreads.begin(), result.spreads.end(), 0.0), 1e-12);
            EXPECT_NEAR(result.total_spread, channels * ref.total, 1e-4);

            // Minimize the largest periodic distance over both possible two-band assignments.
            const auto distance = [&](int i, int j) {
                Point delta{};
                for (int d = 0; d < 3; ++d)
                    delta[d] = std::remainder(result.centers[i][d] - ref.centers[j][d], ref.side);
                return std::hypot(delta[0], delta[1], delta[2]);
            };
            const bool swap =
                ref.bands == 2 && std::max(distance(0, 1), distance(1, 0)) < std::max(distance(0, 0), distance(1, 1));
            for (int i = 0; i < result.n_wann; ++i)
            {
                const int j = swap ? 1 - i : i % ref.bands;
                EXPECT_LE(distance(i, j), 1e-4);
                EXPECT_NEAR(result.spreads[i], ref.spreads[j], 1e-4);
            }
        }
    }
}
