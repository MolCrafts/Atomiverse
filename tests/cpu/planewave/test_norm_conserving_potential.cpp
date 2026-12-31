/// @file tests/cpu/planewave/test_norm_conserving_potential.cpp
/// @brief Unit tests of the built-in NC providers `cpu::pw::GthPseudopotential`
///        and `cpu::pw::UpfPseudopotential`
///        (cpu/planewave/norm_conserving_potential.h): construction guards and
///        the radial local potential they evaluate.
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "support/data_path.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace ATV;

TEST(CoulombIon, ConstructorRejectsNonElements)
{
    EXPECT_THROW(cpu::pw::CoulombIon{0}, std::invalid_argument);
    EXPECT_THROW(cpu::pw::CoulombIon{119}, std::invalid_argument);
}

TEST(CoulombIon, LocalRReturnsPointChargePotentialAndDerivative)
{
    const cpu::pw::CoulombIon ion(2);
    const std::array<AccReal, 2> r{0.5, 4};
    std::array<AccReal, 2> v;
    std::array<AccReal, 2> dv;
    ion.local_r(r, v, dv);
    // Coulomb's law in atomic units, V = -2/r and V' = 2/r².
    EXPECT_EQ(v, (std::array<AccReal, 2>{-4, -.5}));
    EXPECT_EQ(dv, (std::array<AccReal, 2>{8, .125}));
}

TEST(CoulombIon, LocalRRejectsOriginBeforeWritingEitherOutput)
{
    const cpu::pw::CoulombIon ion(1);
    const std::array<AccReal, 2> r{.25, 0};
    std::array<AccReal, 2> v{1, 2};
    std::array<AccReal, 2> dv{3, 4};
    EXPECT_THROW(ion.local_r(r, v, dv), std::invalid_argument);
    EXPECT_EQ(v, (std::array<AccReal, 2>{1, 2}));
    EXPECT_EQ(dv, (std::array<AccReal, 2>{3, 4}));
}

TEST(GthPseudopotential, ConstructorRejectsEmptyName)
{
    EXPECT_THROW((void)cpu::pw::GthPseudopotential(molrs::Element::H, ""), std::invalid_argument);
}

TEST(GthPseudopotential, LocalRMatchesAnalyticOriginTailAndDerivative)
{
    cpu::pw::GthPseudopotential potential(molrs::Element::Si, "GTH-PBE-q4");
    const std::array<AccReal, 6> r{0, 1e-8, 0.13, 0.44, 1.2, 20};
    std::array<AccReal, 6> v;
    std::array<AccReal, 6> dv;
    potential.local_r(r, v, dv);
    // Krack's GTH-PBE Si parameters: rloc=.44, C1=-6.26928833.
    EXPECT_NEAR(v[0], -4 * std::sqrt(2 / M_PI) / .44 - 6.26928833, 1e-12);
    EXPECT_EQ(dv[0], 0);
    EXPECT_NEAR(v.back(), -4.0 / r.back(), 1e-15);
    EXPECT_NEAR(dv.back(), 4.0 / (r.back() * r.back()), 1e-15);
    for (std::size_t i = 2; i + 1 < r.size(); ++i)
    {
        const std::array<AccReal, 2> displaced{r[i] - 1e-6, r[i] + 1e-6};
        std::array<AccReal, 2> vp;
        std::array<AccReal, 2> dp;
        potential.local_r(displaced, vp, dp);
        EXPECT_NEAR(dv[i], (vp[1] - vp[0]) / 2e-6, 2e-8);
    }
}

TEST(UpfPseudopotential, ConstructorRejectsEmptyPath)
{
    EXPECT_THROW((void)cpu::pw::UpfPseudopotential(""), std::invalid_argument);
}

TEST(UpfPseudopotential, ConstructorAcceptsSubnormalSamples)
{
    // The first projector table of this file holds 3.207666806032292E-314.
    const cpu::pw::UpfPseudopotential potential(atv_test::data_path("pw/C.pbe-hgh.UPF").string());
    EXPECT_EQ(potential.atomic_number(), 6);
}

TEST(UpfPseudopotential, LocalRInterpolatesTableWithMatchingDerivativeAndTail)
{
    const auto path = atv_test::data_path("pw/Si_lda_nc.upf");
    cpu::pw::UpfPseudopotential potential(path.string());
    EXPECT_EQ(potential.atomic_number(), 14);
    EXPECT_EQ(potential.valence(), 4);
    const auto view = potential.projectors();
    for (AccReal r : {static_cast<AccReal>(.31), static_cast<AccReal>(.75), static_cast<AccReal>(1.15)})
    {
        const std::array<AccReal, 3> points{r - 1e-7, r, r + 1e-7};
        std::array<AccReal, 3> vp;
        std::array<AccReal, 3> dp;
        potential.local_r(points, vp, dp);
        EXPECT_NEAR(dp[1], (vp[2] - vp[0]) / 2e-7, 2e-7);
    }
    const AccReal r = view.radius.back();
    const std::array<AccReal, 3> boundary{r - 1e-7, r, r + 1e-7};
    std::array<AccReal, 3> vb;
    std::array<AccReal, 3> db;
    potential.local_r(boundary, vb, db);
    EXPECT_NEAR(db[1], (vb[2] - vb[0]) / 2e-7, 2e-7);
    const AccReal h = r - view.radius[view.radius.size() - 2];
    const std::array<AccReal, 1> tail{r + 2 * h};
    std::array<AccReal, 1> vt;
    std::array<AccReal, 1> dt;
    potential.local_r(tail, vt, dt);
    EXPECT_DOUBLE_EQ(vt[0], -AccReal(potential.valence()) / tail[0]);
}
