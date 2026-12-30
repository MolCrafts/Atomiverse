/// @file tests/cpu/scf/internal/test_rhf_symmetry.cpp
/// @brief Finite-group projection and occupation tests, without an SCF loop.
#include "../mean_field_helpers.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/rhf_symmetry.h"
#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using cpu::scf::internal::IntegralWorkspace;
using cpu::scf::internal::RhfSymmetry;

cpu::Frame oxygen()
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.box = cpu::Box::cubic(40.);
    return f;
}

TEST(RhfSymmetry, PrepareAssignsCartesianCharactersAtFixedSite)
{
    // Character table from x, y, z reflection parity. The two s functions
    // are totally symmetric. All three p functions are occupied for Ne.
    auto f = oxygen();
    f.span(kAtom_atomic_number)[0] = 10;
    const IntegralWorkspace pack{f, BasisSet::STO3G};
    using Counts = RhfSymmetry::Counts;
    const std::map<std::string, Counts> expected{{"C1", {{"A", 10}}},
                                                 {"Ci", {{"Ag", 4}, {"Au", 6}}},
                                                 {"Cs", {{"A'", 8}, {"A\"", 2}}},
                                                 {"C2", {{"A", 6}, {"B", 4}}},
                                                 {"C2h", {{"Ag", 4}, {"Au", 2}, {"Bu", 4}}},
                                                 {"C2v", {{"A1", 6}, {"B1", 2}, {"B2", 2}}},
                                                 {"D2", {{"A", 4}, {"B1", 2}, {"B2", 2}, {"B3", 2}}},
                                                 {"D2h", {{"Ag", 4}, {"B1u", 2}, {"B2u", 2}, {"B3u", 2}}}};
    for (const auto& [group, counts] : expected)
    {
        RhfSymmetry symmetry(group, {});
        const auto x = symmetry.prepare(pack.view(), 1e-8);
        ASSERT_EQ(x.shape(1), 5U);
        RealMatrix c;
        RealVector e;
        symmetry.solve(pack.Hcore, e, c);
        EXPECT_EQ(symmetry.populations(), counts) << group;
    }
}

TEST(RhfSymmetry, SolveResolvesTiesAndReordersAfterCrossing)
{
    // Orthogonal model: two s and two of three p orbitals occupied.
    IntegralWorkspace p{oxygen(), BasisSet::STO3G};
    p.S = xt::eye<double>(5);
    RealMatrix f = xt::zeros<double>({5, 5});
    f(2, 2) = 4e-10;
    f(3, 3) = 1.;
    f(4, 4) = 1. + 4e-10;
    RhfSymmetry symmetry("C2v", {});
    symmetry.prepare(p.view(), 1e-8);
    RealVector e;
    RealMatrix c;
    symmetry.solve(f, e, c);
    EXPECT_EQ(symmetry.labels().back(), "B2");
    f(4, 4) = 1. + 6e-10;
    symmetry.solve(f, e, c);
    EXPECT_EQ(symmetry.labels().back(), "A1");
    EXPECT_DOUBLE_EQ(e(3), 1.);
    EXPECT_DOUBLE_EQ(std::abs(c(3, 3)), 1.);
}

TEST(RhfSymmetry, PrepareExcludesZeroRankFromFixedCapacity)
{
    IntegralWorkspace p{oxygen(), BasisSet::STO3G};
    p.S = xt::eye<double>(5);
    p.S(2, 2) = 1e-10;
    RhfSymmetry free("C2v", {});
    EXPECT_EQ(free.prepare(p.view(), 1e-8).shape(1), 4U);
    RhfSymmetry fixed("C2v", {{"B1", 0}});
    EXPECT_THROW(fixed.prepare(p.view(), 1e-8), std::invalid_argument);
}

TEST(RhfSymmetry, ProjectorSelectsDxyByParity)
{
    // Only xy changes sign under both vertical mirrors in this spd basis.
    const IntegralWorkspace p{oxygen(), BasisSet::Pople631Gs};
    RhfSymmetry symmetry("C2v", {{"A2", 2}});
    symmetry.prepare(p.view(), 1e-8);
    RealVector e;
    RealMatrix c;
    symmetry.solve(p.Hcore, e, c);
    const auto projection = symmetry.projector("A2", true, c, p.S);
    for (int i = 0; i < p.n_basis; ++i)
    {
        EXPECT_NEAR(projection(i, i), p.shells[i].l == 2 && p.shells[i].cart == 1 ? 1. : 0., 1e-12);
    }
}

TEST(RhfSymmetry, PrepareRotatesSphericalDOrbitals)
{
    auto frame = atv_test::scf::make_h2o();
    for (int i = 0; i < 3; ++i)
    {
        const double y = frame.span(kAtom_y)[i];
        frame.span(kAtom_y)[i] = .8 * y;
        frame.span(kAtom_x)[i] = .6 * y;
    }
    const IntegralWorkspace p{frame, BasisSet::Def2SVP};
    RhfSymmetry symmetry("C2v", {});
    const auto x = symmetry.prepare(p.view(), 1e-8);
    ASSERT_EQ(x.shape(1), 24U);
    const auto metric = xt::linalg::dot(xt::transpose(x), xt::linalg::dot(p.S, x));
    EXPECT_LT(xt::amax(xt::abs(metric - xt::eye<double>(24)))(), 1e-12);
}

TEST(RhfSymmetry, CheckSeedRejectsOddDensity)
{
    const IntegralWorkspace p{oxygen(), BasisSet::STO3G};
    RhfSymmetry symmetry("Ci", {});
    symmetry.prepare(p.view(), 1e-8);
    RealMatrix seed = xt::eye<double>(5);
    seed(0, 2) = seed(2, 0) = .1;
    EXPECT_THROW(symmetry.check_seed(seed, p.S), std::invalid_argument);
}
} // namespace
