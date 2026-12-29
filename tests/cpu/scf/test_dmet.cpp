#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/dmet.h"
#include "atomiverse/cpu/scf/rhf.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace
{
using ATV::cpu::scf::RealMatrix;
using namespace ATV::cpu::scf::internal;

TEST(DMET, CalcEnergyRejectsMultipoleCoulombBeforeSolving)
{
    ATV::cpu::scf::RHF rhf{ATV::cpu::scf::BasisSet::STO3G};
    rhf.set_coulomb(ATV::cpu::scf::Coulomb::CFMM);
    ATV::cpu::Frame frame;
    try
    {
        ATV::cpu::scf::DMET{rhf}.calc_energy(frame);
        FAIL() << "DMET must reject CFMM before reading the geometry";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("direct Coulomb"), std::string::npos);
    }
}

TEST(DMET, CalcEnergyRejectsEmptyGeometryBeforeSolving)
{
    ATV::cpu::scf::RHF rhf{ATV::cpu::scf::BasisSet::STO3G};
    ATV::cpu::Frame frame;
    EXPECT_THROW(ATV::cpu::scf::DMET{rhf}.calc_energy(frame), std::invalid_argument);
}

TEST(Dmet, SchmidtSpaceSeparatesCoreBathAndEmptyRows)
{
    // Q_E Q_E^T has occupations 1, 1/2, 0. The third occupied orbital lies entirely on the fragment.
    const double s = std::sqrt(0.5);
    const RealMatrix q = {{0, s, 0}, {1, 0, 0}, {0, 0, 1}, {0, s, 0}, {0, 0, 0}};
    const auto space = schmidt_space(q, std::array{2, 0});
    ASSERT_EQ(space.core, 1);
    ASSERT_EQ(space.active, 3);
    const auto& c = space.columns;
    EXPECT_NEAR(std::abs(c(1, 0)), 1, 1e-14);
    EXPECT_DOUBLE_EQ(c(2, 1), 1);
    EXPECT_DOUBLE_EQ(c(0, 2), 1);
    EXPECT_NEAR(std::abs(c(3, 3)), 1, 1e-14);
    for (int p = 0; p < 4; ++p)
    {
        for (int r = 0; r < 4; ++r)
        {
            double overlap = 0;
            for (int i = 0; i < 5; ++i)
                overlap += c(i, p) * c(i, r);
            EXPECT_NEAR(overlap, p == r ? 1 : 0, 1e-14);
        }
    }
}

TEST(Dmet, SchmidtSpaceThresholdsSquaredWeights)
{
    for (double w : {5e-13, 2e-12, 1 - 2e-12, 1 - 5e-13})
    {
        const RealMatrix q = {{std::sqrt(1 - w)}, {std::sqrt(w)}};
        const auto space = schmidt_space(q, std::array{0});
        EXPECT_EQ(space.core, w >= 1 - 1e-12 ? 1 : 0);
        EXPECT_EQ(space.active, w > 1e-12 && w < 1 - 1e-12 ? 2 : 1);
    }
}

TEST(Dmet, SchmidtSpaceKeepsWholeFragmentWithoutEnvironment)
{
    const auto space = schmidt_space(RealMatrix{{1.0}, {0.0}}, std::array{1, 0});
    EXPECT_EQ(space.core, 0);
    EXPECT_EQ(space.active, 2);
    EXPECT_DOUBLE_EQ(space.columns(1, 0), 1);
    EXPECT_DOUBLE_EQ(space.columns(0, 1), 1);
}

TEST(Dmet, HubbardImpurityProjectsInteractionAndFullCoreField)
{
    // The symmetric core and antisymmetric bath each have density 1/2 on both environment sites.
    const double s = std::sqrt(0.5);
    const SchmidtSpace space{{{0, 1, 0}, {s, 0, s}, {s, 0, -s}}, 1, 2};
    const auto model = hubbard_impurity(space, {{0, -1, 0}, {-1, 0, 0}, {0, 0, 0}}, 4);
    EXPECT_NEAR(model.bare(0, 1), -s, 1e-14);
    EXPECT_NEAR(model.effective(1, 1), 2, 1e-14);
    EXPECT_DOUBLE_EQ(model.effective(0, 0), 0);
    EXPECT_DOUBLE_EQ(model.eri(0, 0, 0, 0), 4);
    EXPECT_NEAR(model.eri(1, 1, 1, 1), 2, 1e-14);
    EXPECT_DOUBLE_EQ(model.eri(0, 0, 1, 1), 0);
}

TEST(Dmet, ShareSplitsCoreFieldAndExcludesBathRows)
{
    // A doubly occupied bonding orbital gives gamma_pq=1 and Gamma_pqrs=1/2.
    const Impurity model{{{-3, -1}, {-1, -5}}, {{-1, -1}, {-1, -3}}, xt::ones<double>({2, 2, 2, 2})};
    // First row contributes (-2-1) + 8*(1/2)*(1/2).
    EXPECT_DOUBLE_EQ(model.share(1, {{1, 1}, {1, 1}}, 0.5 * xt::ones<double>({2, 2, 2, 2})), -1);
}
} // namespace
