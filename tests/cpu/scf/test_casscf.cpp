/// @file tests/cpu/scf/test_casscf.cpp
/// @brief Generalized Fock elements used by the orbital step.
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;

TEST(CasscfIntegrals, TransformMatchesFullRotationWithRectangularCoefficients)
{
    auto g = xt::xtensor<double, 4>::from_shape({5, 5, 5, 5});
    auto C = xt::xtensor<double, 2>::from_shape({5, 4});
    xt::xtensor<double, 2> h = xt::eye<double>(5);
    for (std::size_t i = 0; i < g.size(); ++i)
        g.data()[i] = i < 25 ? 0.0 : std::cos(i + 0.3);
    internal::CasscfIntegrals mo(g, 4, 2);
    const auto* inactive = mo.inactive().data();
    ASSERT_NE(inactive, nullptr);
    for (int core : {0, 1, 2, 0})
    {
        for (std::size_t i = 0; i < C.size(); ++i)
            C.data()[i] = std::sin(i + 0.7 * core);
        mo.transform(h, C, core);
        EXPECT_EQ(mo.inactive().data(), inactive);
        const auto full = ao2mo_full(g, C, 4);
        const auto bare = mo_hcore(h, C, 4);
        double trace = 0;
        for (int i = 0; i < core; ++i)
            trace += bare(i, i);
        EXPECT_NEAR(mo.bare_core_trace(), trace, 1e-12);
        for (int p = 0; p < 4; ++p)
        {
            for (int q = 0; q < 4; ++q)
            {
                double expected = bare(p, q);
                for (int i = 0; i < core; ++i)
                    expected += 2 * full(p, q, i, i) - full(p, i, q, i);
                EXPECT_NEAR(mo.inactive()(p, q), expected, 1e-12);
                for (int u = 0; u < 2; ++u)
                {
                    for (int v = 0; v < 2; ++v)
                    {
                        EXPECT_NEAR(mo.coulomb()(p, q, u, v), full(p, q, core + u, core + v), 1e-12);
                        EXPECT_NEAR(mo.exchange()(p, q, u, v), full(p, core + u, q, core + v), 1e-12);
                    }
                }
            }
        }
    }
}

TEST(CasscfIntegrals, ConstructorExpandsCachedPairsInBothOrders)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 3;
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            ints.ERI(i, 1 - i, j, 1 - j) = 0.75;
            ints.ERI(i, 1 - i, 2, 2) = ints.ERI(2, 2, i, 1 - i) = 0.25;
        }
    }
    internal::ExactJK cache;
    cache.prepare(ints.view());
    internal::CasscfIntegrals dense(ints.ERI, 3, 2);
    internal::CasscfIntegrals packed({}, 3, 2, &cache, 3);
    xt::xtensor<double, 2> h = xt::eye<double>(3);
    xt::xtensor<double, 2> C = {{0.6, -0.8, 0.}, {0.8, 0.6, 0.}, {0., 0., 1.}};
    dense.transform(h, C, 1);
    packed.transform(h, C, 1);
    EXPECT_TRUE(packed.inactive() == dense.inactive());
    EXPECT_TRUE(packed.coulomb() == dense.coulomb());
    EXPECT_TRUE(packed.exchange() == dense.exchange());
}

TEST(CasscfCycle, CasciFillsUnequalSpinStringsForDiagonalOneBodyLevels)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-3., 0., 0., 0.}, {0., -2., 0., 0.}, {0., 0., -1., 0.}, {0., 0., 0., 1.}};
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    ints.V_nuc = 0.5;
    const RealVector levels = {-3., -2., -1., 1.};
    SlaterDeterminant det(xt::eye<double>(4), levels, {1., 1., 1., 0.}, 3, xt::eye<double>(4), levels, {1., 1., 0., 0.},
                          2);
    // Fill each spin independently. E = 2(-3-2)-1+0.5 with either one or two inactive pairs.
    const std::array occupations{2., 2., 1., 0.};
    for (const int core : {1, 2})
    {
        CasscfCycle cycle(ints.view(), det, 0., 4 - core, 5 - 2 * core);
        EXPECT_EQ(cycle.ncore, core);
        EXPECT_EQ(cycle.ci.ground.alphas.size(), core == 1 ? 3U : 2U);
        EXPECT_EQ(cycle.ci.ground.betas.size(), core == 1 ? 3U : 1U);
        cycle.casci();
        cycle.gradient();
        EXPECT_DOUBLE_EQ(cycle.e_cas, -10.5);
        const auto density = cycle.ao_density();
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
                EXPECT_DOUBLE_EQ(density(i, j), i == j ? occupations[i] : 0.);
        }
    }
}

TEST(CasscfCycle, ConstructorRejectsOpenShellForClosedShellConsumers)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1., 0.}, {1., 0.}, 1, xt::eye<double>(2), {-1., 0.}, {0., 0.}, 0);
    const std::array weights{1.};
    EXPECT_THROW(CasscfCycle(ints.view(), det, 0., 2, 1, nullptr, weights), std::invalid_argument);
    EXPECT_THROW(CasscfCycle(ints.view(), det, 0., 2, 1, CasscfCycle::Nevpt2Reference{{}, 1e-12}),
                 std::invalid_argument);
}

TEST(CasscfCycle, CasciReusesSetupStorageAndMatchesDenseGroundState)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-1.0, 0.1, 0.2}, {0.1, 0.0, 0.3}, {0.2, 0.3, 1.0}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    ints.ERI(0, 0, 0, 0) = 0.25;
    ints.V_nuc = 0.4;
    SlaterDeterminant det(xt::eye<double>(3), {-1., 0., 1.}, {1., 0., 0.}, 1);
    CasscfCycle cycle(ints.view(), det, 0., 2, 2);
    const auto* coefficients = cycle.ci.ground.c.data();
    const auto* orbitals = cycle.C.data();
    ASSERT_NE(coefficients, nullptr);
    for (int pass = 0; pass < 2; ++pass)
    {
        cycle.rotate();
        cycle.casci();
        cycle.gradient();
        EXPECT_EQ(cycle.ci.ground.c.data(), coefficients);
        EXPECT_EQ(cycle.C.data(), orbitals);
        auto expected = internal::dense_ci_solve(cycle.h_eff, cycle.g_act, ints.V_nuc, 1, 1);
        EXPECT_NEAR(cycle.e_cas, expected.energy, 1e-12);
        double overlap = 0;
        for (std::size_t i = 0; i < expected.c.size(); ++i)
            overlap += expected.c(i) * cycle.ci.ground.c(i);
        EXPECT_NEAR(std::abs(overlap), 1., 1e-12);
    }
}

TEST(CasscfCycle, CasciAccumulatesIndependentRootDensitiesInPlace)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-1., 0.}, {0., 1.}};
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    ints.V_nuc = 0.25;
    SlaterDeterminant det(xt::eye<double>(2), {-1., 1.}, {1., 0.}, 1);
    constexpr std::array weights{0.75, 0.25};
    CasscfCycle cycle(ints.view(), det, 0., 2, 2, nullptr, weights);
    auto* scratch = cycle.root.c.data();
    auto* density = cycle.active_density.data();
    cycle.casci();
    cycle.casci();
    EXPECT_EQ(scratch, cycle.root.c.data());
    EXPECT_EQ(density, cycle.active_density.data());
    EXPECT_EQ(cycle.root_energies, (std::vector<double>{-1.75, 0.25}));
    EXPECT_EQ(cycle.e_cas, -1.25);
    EXPECT_EQ(cycle.active_pair_density(0, 0, 0, 0), 1.5);
    EXPECT_EQ(cycle.active_pair_density(0, 0, 1, 1), 0.25);
    EXPECT_EQ(std::abs(cycle.ci.ground.c(0)), 1.);
}

TEST(CasscfCycle, ResidualUsesMaximumDerivativeForEqualSpinPopulations)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-1., 0.25}, {0.25, 1.}};
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1., 1.}, {1., 0.}, 1, xt::eye<double>(2), {-1., 1.}, {1., 0.}, 1);
    CasscfCycle cycle(ints.view(), det, 0., 1, 2);
    cycle.casci();
    cycle.gradient();
    // The only rotation mixes a doubly occupied orbital with an empty one.
    // E(theta) = 2 h_00(theta), hence |E'(0)| = 4 |h_01|, twice the packed norm.
    EXPECT_DOUBLE_EQ(cycle.orbital_gradient_norm, 0.5);
    EXPECT_DOUBLE_EQ(cycle.residual(), 1.0);
}

TEST(CasscfCycle, GradientPacksEnsembleFockAndPreservesAcceptedHistory)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-1., 0., 0.25}, {0., 0., 0.}, {0.25, 0., 1.}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    SlaterDeterminant det(xt::eye<double>(3), {-1., 0., 1.}, {1., 0., 0.}, 1);
    constexpr std::array weights{0.75, 0.25};
    CasscfCycle cycle(ints.view(), det, 0., 2, 2, nullptr, weights);
    cycle.casci();
    cycle.gradient();
    EXPECT_DOUBLE_EQ(cycle.residual(), 1.75 * 0.25);
    EXPECT_DOUBLE_EQ(std::abs(cycle.previous_gradient[0]), 2 * cycle.residual());
    cycle.e_cas += 1;
    cycle.active_density(0, 0) = 1;
    cycle.gradient();
    EXPECT_TRUE(cycle.rejected);
    EXPECT_EQ(cycle.accepted_density(0, 0), 1.75);
    EXPECT_TRUE(std::isinf(cycle.energy_change));
}

TEST(CasscfCycle, CasciAlignsTiedStatesWithAcceptedCoefficients)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-1., 0., 0.}, {0., 0., 0.}, {0., 0., 1.}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    SlaterDeterminant det(xt::eye<double>(3), {-1., 0., 1.}, {1., 0., 0.}, 1);
    constexpr std::array weights{0.75, 0.25};
    CasscfCycle cycle(ints.view(), det, 0., 2, 2, nullptr, weights);
    cycle.casci();
    cycle.gradient();
    const double c = std::sqrt(0.5);
    cycle.accepted_ci[5] = c;
    cycle.accepted_ci[6] = c;
    cycle.casci();
    EXPECT_NEAR(cycle.root.c(1), c, 1e-14);
    EXPECT_NEAR(cycle.root.c(2), c, 1e-14);
}

TEST(CasscfCycle, CasciHandlesOneDeterminantWithoutRotations)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = xt::ones<double>({1, 1});
    ints.ERI = xt::ones<double>({1, 1, 1, 1});
    SlaterDeterminant det(xt::eye<double>(1), {1.}, {1.}, 1);
    CasscfCycle cycle(ints.view(), det, 0., 1, 2);
    cycle.casci();
    EXPECT_DOUBLE_EQ(cycle.e_cas, 3.);
    EXPECT_DOUBLE_EQ(cycle.ci.ground.c(0), 1.);
}

TEST(Casscf, CasscfFockMatchesFullDeterminantDensityContraction)
{
    // Two active electrons with both single and double excitations.
    CiSolution active;
    active.alphas = active.betas = {1, 2};
    active.c = {0.8, 0.2, 0.2, -std::sqrt(0.28)};
    xt::xtensor<double, 2> one;
    xt::xtensor<double, 2> full_one;
    xt::xtensor<double, 4> two;
    xt::xtensor<double, 4> full_two;
    make_rdm12(active, 2, one, two);
    for (int core : {0, 2})
    {
        for (int external : {0, 2})
        {
            const int n = core + 2 + external;
            auto full = active;
            for (auto& bits : full.alphas)
                bits = (bits << core) | ((1u << core) - 1);
            full.betas = full.alphas;
            make_rdm12(full, n, full_one, full_two);
            const auto m = static_cast<std::size_t>(n);
            auto h = xt::xtensor<double, 2>::from_shape({m, m});
            auto g = xt::xtensor<double, 4>::from_shape({m, m, m, m});
            for (std::size_t i = 0; i < h.size(); ++i)
                h.data()[i] = std::cos(i + 1.0);
            for (std::size_t i = 0; i < g.size(); ++i)
                g.data()[i] = std::sin(i + 1.0);

            auto F = xt::xtensor<double, 2>::from_shape({m, m});
            F.fill(1.0);
            constexpr std::size_t width = internal::casscf_row_width(2);
            std::vector<double> integrals(m * width);
            std::vector<double> density(2 * width);
            internal::CasscfIntegrals mo(g, n, 2);
            mo.transform(h, xt::eye<double>(n), core);
            internal::casscf_fock(mo, one, two, core, integrals, density, F);
            auto complete = F;
            internal::casscf_fock(mo, one, two, core, integrals, density, complete, true);
            auto space = [core](int p) { return (p >= core) + (p >= core + 2); };
            for (int p = 0; p < n; ++p)
            {
                for (int q = 0; q < n; ++q)
                {
                    double expected = 0;
                    for (int r = 0; r < n; ++r)
                    {
                        expected += h(p, r) * full_one(r, q);
                        for (int s = 0; s < n; ++s)
                        {
                            for (int t = 0; t < n; ++t)
                                expected += g(p, r, s, t) * full_two(r, q, s, t);
                        }
                    }
                    EXPECT_NEAR(complete(p, q), expected, 1e-12);
                    if (p != q && space(p) == space(q))
                        continue;
                    EXPECT_NEAR(F(p, q), expected, 1e-12) << p << ", " << q;
                }
            }
        }
    }
}
TEST(Casscf, CasscfCoreActiveCurvatureMatchesRotatedFockDerivative)
{
    // Opposite-spin and same-spin pairs distinguish the two exchange terms.
    CiSolution ci;
    ci.alphas = ci.betas = {3, 5, 6};
    ci.c = {0.8, 0, 0, 0, -0.6, 0, 0, 0, 0};
    xt::xtensor<double, 2> one;
    xt::xtensor<double, 4> two;
    make_rdm12(ci, 3, one, two);
    xt::xtensor<double, 2> h = xt::eye<double>(4);
    auto g = xt::xtensor<double, 4>::from_shape({4, 4, 4, 4});
    for (int p = 0; p < 4; ++p)
    {
        for (int q = 0; q < 4; ++q)
        {
            for (int r = 0; r < 4; ++r)
            {
                for (int t = 0; t < 4; ++t)
                    g(p, q, r, t) = std::cos((p + 1) * (q + 1) + (r + 1) * (t + 1));
            }
        }
    }
    auto F = xt::xtensor<double, 2>::from_shape({4, 4});
    auto curvature = xt::xtensor<double, 2>::from_shape({1, 3});
    constexpr std::size_t width = internal::casscf_row_width(3);
    std::vector<double> integrals(4 * width);
    std::vector<double> density(3 * width);
    internal::CasscfIntegrals mo(g, 4, 3);
    mo.transform(h, xt::eye<double>(4), 1);
    internal::casscf_fock(mo, one, two, 1, integrals, density, F);
    internal::casscf_core_active_curvature(mo, one, two, F, 1, curvature);
    for (int q = 1; q < 4; ++q)
    {
        auto slope = [&](double theta) {
            xt::xtensor<double, 2> U = xt::eye<double>(4);
            U(0, 0) = U(q, q) = std::cos(theta);
            U(q, 0) = std::sin(theta);
            U(0, q) = -U(q, 0);
            mo.transform(h, U, 1);
            internal::casscf_fock(mo, one, two, 1, integrals, density, F);
            return 2 * (F(q, 0) - F(0, q));
        };
        constexpr double delta = 1e-5;
        EXPECT_NEAR(curvature(0, q - 1), (slope(delta) - slope(-delta)) / (2 * delta), 1e-8);
    }
}

TEST(CasscfCycle, CasciRetainsAllGradientIntegrals)
{
    internal::IntegralWorkspace ints;
    ints.Hcore = xt::eye<double>(3);
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    // Symmetric pair products, distinct under non-Coulomb permutations.
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            for (int k = 0; k < 3; ++k)
            {
                for (int l = 0; l < 3; ++l)
                    ints.ERI(i, j, k, l) = (1 + i + j) * (1 + k + l) * 0.01;
            }
        }
    }
    RealMatrix c = {{0.8, 0, -0.6}, {0, 1, 0}, {0.6, 0, 0.8}};
    SlaterDeterminant det(c, {-2, -1, 1}, {1, 1, 0}, 2);
    CasscfCycle cycle(ints.view(), det, 0, 1, 2, CasscfCycle::Nevpt2Reference{{}, 1e-12});
    const auto storage = [&] {
        return std::array{cycle.first.data(), cycle.second.data(), cycle.third.data(), cycle.ijkp.data(),
                          cycle.h_mo.data(),  cycle.h_eff.data(),  cycle.g_act.data()};
    };
    const auto initial = storage();
    cycle.casci();
    EXPECT_EQ(storage(), initial);
    cycle.casci();
    EXPECT_EQ(storage(), initial);
    EXPECT_NEAR(cycle.h_mo(0, 0), 1, 1e-14);
    std::vector<double> packed;
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            for (int r = 0; r < 3; ++r)
            {
                for (int s = 0; s <= r; ++s)
                    packed.push_back(ints.ERI(a, b, r, s));
            }
        }
    }
    CasscfCycle compact(ints.view(), det, 0, 1, 2, CasscfCycle::Nevpt2Reference{packed, 1e-12});
    compact.casci();
    EXPECT_LT(xt::amax(xt::abs(cycle.ijkp - compact.ijkp))(), 1e-14);
    auto full = ao2mo_full(ints.ERI, c, 3);
    for (int p = 0; p < 3; ++p)
    {
        for (int q = 0; q < 2; ++q)
        {
            for (int r = 0; r < 2; ++r)
            {
                for (int s = 0; s < 2; ++s)
                    EXPECT_NEAR(cycle.ijkp(r, s, q, p), full(p, q, r, s), 1e-14);
            }
        }
    }
}

// Two noninteracting electrons in orbital 0, coupled only to orbital 2.
struct OrbitalInput
{
    internal::IntegralWorkspace ints;
    SlaterDeterminant det{RealMatrix(xt::eye<double>(3)), {-2, -1, 1}, {1, 0, 0}, 1};

    OrbitalInput()
    {
        ints.Hcore = {{-2., 0., 0.1}, {0., -1., 0.}, {0.1, 0., 1.}};
        ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    }
};

TEST(CasscfCycle, ConstructorRejectsMoreWeightsThanDeterminants)
{
    OrbitalInput input;
    constexpr std::array excess{1., 0., 0., 0., 0.};
    EXPECT_THROW(CasscfCycle(input.ints.view(), input.det, 0., 2, 2, nullptr, excess), std::invalid_argument);
}

TEST(CasscfCycle, UnpackPairsRestoresEachSymmetricRow)
{
    std::array<double, 36> packed{};
    std::array<double, 54> expanded{};
    for (std::size_t i = 0; i < packed.size(); ++i)
        packed[i] = i + 1;
    CasscfCycle::unpack_pairs(packed.data(), expanded.data(), 6, 3);
    for (int row = 0; row < 6; ++row)
    {
        const std::array<int, 9> indices{0, 1, 3, 1, 2, 4, 3, 4, 5};
        for (int i = 0; i < 9; ++i)
            EXPECT_EQ(expanded[9 * row + i], packed[6 * row + indices[i]]);
    }
}

TEST(CasscfCycle, CasciReusesCiStorage)
{
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2, CasscfCycle::Nevpt2Reference{{}, 1e-12});
    const auto storage = [&] {
        return std::array{cycle.ci.matrix.data(), cycle.ci.ground.c.data(), cycle.ci.work.data(),
                          cycle.ci.eigenvalues.data()};
    };
    const auto initial = storage();
    for (auto* ptr : initial)
        ASSERT_NE(ptr, nullptr);
    for (int call = 0; call < 2; ++call)
    {
        cycle.casci();
        EXPECT_EQ(storage(), initial);
        EXPECT_NEAR(cycle.e_cas, -4., 1e-14);
    }
}

TEST(CasscfCycle, AoDensityCombinesCoreAndCorrelatedActiveColumns)
{
    OrbitalInput input;
    SlaterDeterminant det(RealMatrix(xt::eye<double>(3)), {-2, -1, 1}, {1, 1, 0}, 2);
    CasscfCycle cycle(input.ints.view(), det, 0, 2, 2);
    cycle.C = {{0.8, 0, -0.6}, {0, 1, 0}, {0.6, 0, 0.8}};
    cycle.active_density = {{1.5, 0.25}, {0.25, 0.5}};
    const auto* scratch = cycle.first.data();
    const auto P = cycle.ao_density();
    EXPECT_EQ(scratch, cycle.first.data());
    EXPECT_NEAR(P(0, 0), 1.46, 1e-14);
    EXPECT_NEAR(P(0, 1), -0.15, 1e-14);
    EXPECT_NEAR(P(1, 2), 0.2, 1e-14);
    EXPECT_NEAR(P(2, 0), 0.72, 1e-14);
    EXPECT_NEAR(P(0, 0) + P(1, 1) + P(2, 2), 4, 1e-14);

    constexpr std::array weights{0.75, 0.25};
    CasscfCycle ensemble(input.ints.view(), input.det, 0., 2, 2, nullptr, weights);
    ensemble.casci();
    const auto ao = ensemble.ao_density();
    EXPECT_EQ(ao(0, 0), 1.75);
    EXPECT_EQ(ao(1, 1), 0.25);
    EXPECT_EQ(ao(0, 1), 0.);
}

TEST(CasscfCycle, GradientFollowsResolvedNegativeSecantWithinLocalLimit)
{
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 1, 2);
    cycle.ci.ground.c(0) = 1;
    ASSERT_TRUE(cycle.mo.has_value());
    cycle.mo->transform(input.ints.Hcore, xt::eye<double>(3), 0);
    cycle.have_accepted = true;
    cycle.K(2, 0) = 0.01;
    cycle.K(0, 2) = -0.01;
    cycle.previous_gradient[1] = -0.41;
    const auto* storage = cycle.inverse_hessian.data();
    cycle.gradient();
    // Current negative derivative -4 h20 = -0.4, y = -0.01.
    EXPECT_EQ(storage, cycle.inverse_hessian.data());
    EXPECT_NEAR(cycle.inverse_hessian(1, 1), -1, 1e-13);
    EXPECT_NEAR(cycle.K(2, 0), 0.02, 1e-14);
    EXPECT_EQ(cycle.K(0, 2), -cycle.K(2, 0));
    EXPECT_EQ(cycle.K(1, 0), 0);
}

TEST(CasscfCycle, GradientRejectsUphillTrialEvenAtZeroResidual)
{
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 1, 2);
    cycle.ci.ground.c(0) = 1;
    ASSERT_TRUE(cycle.mo.has_value());
    cycle.mo->transform(xt::zeros<double>({3, 3}), xt::eye<double>(3), 0);
    cycle.have_accepted = true;
    cycle.accepted_energy = -4;
    cycle.e_cas = -3;
    cycle.K(2, 0) = 0.1;
    cycle.K(0, 2) = -0.1;
    cycle.gradient();
    EXPECT_TRUE(cycle.rejected);
    EXPECT_EQ(cycle.residual(), 0);
    EXPECT_EQ(cycle.accepted_energy, -4);
    EXPECT_EQ(cycle.K(2, 0), 0.05);
}

TEST(CasscfCycle, LowestCurvatureClassifiesStationaryOrbitals)
{
    // Two free electrons in one orbital: E(theta) = 2 (e_i cos^2 + e_k sin^2), so the
    // curvatures of an eigenorbital i are 4 (e_k - e_i).
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-2., 0., 0.}, {0., -1., 0.}, {0., 0., 1.}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    const RealMatrix ground = xt::eye<double>(3);
    const RealMatrix excited = {{0., 1., 0.}, {1., 0., 0.}, {0., 0., 1.}};
    for (const auto& [c, expected] : {std::pair{ground, 4.0}, std::pair{excited, -4.0}})
    {
        const SlaterDeterminant det(c, {-2, -1, 1}, {1, 0, 0}, 1);
        CasscfCycle cycle(ints.view(), det, 0, 1, 2);
        cycle.casci();
        cycle.gradient();
        ASSERT_EQ(cycle.residual(), 0);
        const double energy = cycle.e_cas;
        const auto orbitals = cycle.C;
        const auto curvature = cycle.lowest_curvature();
        ASSERT_TRUE(curvature.has_value());
        EXPECT_NEAR(*curvature, expected, 1e-5);
        // The cycle is back at the point it was asked about.
        EXPECT_EQ(cycle.C, orbitals);
        EXPECT_DOUBLE_EQ(cycle.e_cas, energy);
        EXPECT_EQ(cycle.residual(), 0);
    }
}

TEST(CasscfCycle, LowestCurvatureIsEmptyWithoutRotations)
{
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 3, 2);
    cycle.casci();
    cycle.gradient();
    EXPECT_FALSE(cycle.lowest_curvature().has_value());
}

TEST(CasscfCycle, GradientScalesEnsembleStepByOccupationAndOrbitalGap)
{
    OrbitalInput input;
    constexpr std::array weights{0.5, 0.5};
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2, CasscfCycle::Nevpt2Reference{{}, 1e-12}, weights);
    cycle.casci();
    cycle.gradient();
    ASSERT_TRUE(cycle.bfgs.has_value());
    // Equal mixture of a doubly occupied level and a single excitation:
    // n0 = 1.5, n1 = 0.5, n2 = 0. Curvatures are 2 (np-nq) (eq-ep).
    EXPECT_NEAR(cycle.bfgs->inverse(0, 0), 1. / 9, 1e-14);
    EXPECT_NEAR(cycle.bfgs->inverse(1, 1), 1. / 2, 1e-14);
}

TEST(CasscfCycle, GradientReusesDensityStorage)
{
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2, CasscfCycle::Nevpt2Reference{{}, 1e-12});
    cycle.h_mo = input.ints.Hcore;
    cycle.ijkp.fill(0.);
    cycle.ijkp(0, 0, 0, 1) = 0.125;
    cycle.ci.ground.c.fill(0.);
    cycle.ci.ground.c(0) = 1.;
    cycle.e_cas = -4.;
    const auto storage = [&] {
        return std::array{cycle.active_density.data(), cycle.active_pair_density.data(), cycle.density.data(),
                          cycle.pair_density.data(), cycle.fock.data()};
    };
    const auto initial = storage();
    for (auto* ptr : initial)
        ASSERT_NE(ptr, nullptr);
    for (int call = 0; call < 2; ++call)
    {
        cycle.gradient();
        EXPECT_EQ(storage(), initial);
        EXPECT_NEAR(cycle.density(0, 0), 2., 1e-14);
        EXPECT_NEAR(cycle.pair_density(0, 0, 0, 0), 2., 1e-14);
        EXPECT_NEAR(cycle.fock(1, 0), 2 * cycle.h_mo(1, 0) + 0.25, 1e-14);
        EXPECT_NEAR(cycle.K(2, 0), -1. / 30., 1e-14);
    }
}

TEST(CasscfCycle, RotateLowersEnergyInPlace)
{
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2, CasscfCycle::Nevpt2Reference{{}, 1e-12});
    const auto* initial = cycle.C.data();
    ASSERT_NE(initial, nullptr);
    cycle.rotate();
    EXPECT_EQ(cycle.C.data(), initial);
    // First BFGS step: -h20 / (h22 - h00).
    cycle.K(2, 0) = -1. / 30.;
    cycle.K(0, 2) = 1. / 30.;
    cycle.have_step = true;
    cycle.rotate();
    EXPECT_EQ(cycle.C.data(), initial);
    // With zero ERIs the closed-shell energy is exactly 2 c0^T H c0.
    double energy = 0.;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            energy += 2 * cycle.C(i, 0) * input.ints.Hcore(i, j) * cycle.C(j, 0);
    }
    EXPECT_LT(energy, -4.);
}
} // namespace
