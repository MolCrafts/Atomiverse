/// @file tests/cpu/scf/test_uks.cpp
/// @brief Unit tests of cpu/scf/uks.h: grid default and promotion validation.
#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/uks.h"
#include "atomiverse/cpu/units/frame.h"

using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::MomStyle;
using ATV::cpu::scf::RKS;
using ATV::cpu::scf::UKS;
using ATV::cpu::xc::XCType;

TEST(UKS, DeltaScfRejectsInvalidPromotionAndRestoresStateOnGroundError)
{
    ATV::cpu::Frame frame(1);
    UKS method{BasisSet::STO3G, 1, 0};
    const ATV::cpu::linalg::RealMatrix c = {{1., 0.}, {0., 1.}};
    const ATV::cpu::linalg::RealVector eps = {-0.5, 0.5};
    const ATV::cpu::linalg::RealVector full = {1., 0.};
    const ATV::cpu::linalg::RealVector none = {0., 0.};
    using Spin = ATV::cpu::scf::SlaterDeterminant::Spin;
    EXPECT_THROW(method.delta_scf(frame, 0, 1, static_cast<Spin>(2)), std::invalid_argument);
    EXPECT_THROW(method.delta_scf(frame, 0, 1, Spin::beta), std::invalid_argument);
    UKS cation{BasisSet::STO3G, 5, 4, XCType::LSDA, 1};
    EXPECT_THROW(cation.delta_scf(frame, 4, 5, Spin::beta), std::invalid_argument);
    EXPECT_THROW(cation.delta_scf(frame, 3, 3, Spin::beta), std::invalid_argument);
    EXPECT_THROW(cation.delta_scf(frame, 3, 4, Spin::alpha), std::invalid_argument);
    method.set_mom(MomStyle::MOM, {c, eps, full, 1, c, eps, none, 0});
    EXPECT_THROW(method.delta_scf(frame, -1, 1), std::invalid_argument);
    EXPECT_THROW(method.delta_scf(frame, 1, 2), std::invalid_argument);
    EXPECT_THROW(method.delta_scf(frame, 0, 0), std::invalid_argument);
    frame.meta.get(ATV::kEnergy) = 42;
    frame.span(ATV::kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(method.delta_scf(frame, 0, 1), std::invalid_argument);
    EXPECT_EQ(method.mom(), MomStyle::MOM);
    EXPECT_FALSE(method.has_result());
    EXPECT_DOUBLE_EQ(frame.meta.get(ATV::kEnergy), 42);
}

// Without open shells both methods solve the same equations on the same grid.
TEST(UKS, CalcEnergyOfAClosedShellEqualsRks)
{
    ATV::cpu::Frame frame(2);
    ATV::units::annotate(frame, "metal");
    frame.box = ATV::cpu::Box::cubic(20.0);
    const int z[] = {3, 1};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = z[i];
        frame.span(ATV::kAtom_x)[i] = frame.span(ATV::kAtom_y)[i] = 0;
        frame.span(ATV::kAtom_z)[i] = 1.6 * i;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
    }
    RKS restricted{BasisSet::STO3G, XCType::LSDA};
    UKS unrestricted{BasisSet::STO3G, 2, 2, XCType::LSDA};
    restricted.set_convergence(1e-10);
    unrestricted.set_convergence(1e-10);
    unrestricted.set_max_iter(200);
    restricted.calc_energy(frame);
    unrestricted.calc_energy(frame);
    ASSERT_EQ(unrestricted.grid_level(), ATV::cpu::scf::GridLevel::Fine);
    ASSERT_TRUE(restricted.converged() && unrestricted.converged());
    EXPECT_NEAR(unrestricted.energy(), restricted.energy(), 1e-8);
}
