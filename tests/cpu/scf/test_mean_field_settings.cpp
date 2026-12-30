/// @file tests/cpu/scf/test_mean_field_settings.cpp
/// @brief Unit tests of `MeanFieldMethod`: the setters and the convergence thresholds (src/cpu/scf/mean_field_settings.cpp).

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "cpu/scf/mean_field_helpers.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using atv_test::scf::make_h2_frame;

TEST(MeanFieldMethod, SetMomAcceptsEmptyBetaChannel)
{
    UHF method{BasisSet::STO3G, 1, 0};
    const RealMatrix C = {{1., 0.}, {0., 1.}};
    const RealVector eps = {-0.5, 0.5};
    const SlaterDeterminant det(C, eps, RealVector{0., 1.}, 1, C, eps, RealVector{0., 0.}, 0);
    EXPECT_NO_THROW(method.set_mom(MomStyle::MOM, det));
    EXPECT_EQ(method.mom(), MomStyle::MOM);
}

TEST(MeanFieldMethod, SettersRejectValuesOutOfRange)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(rhf.set_convergence(0), std::invalid_argument);
    EXPECT_THROW(rhf.set_convergence(nan), std::invalid_argument);
    EXPECT_THROW(rhf.set_convergence(1e-9, 0.0), std::invalid_argument);
    EXPECT_THROW(rhf.set_convergence(1e-9, {}, -1.0), std::invalid_argument);
    EXPECT_THROW(rhf.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(rhf.set_diis(-1), std::invalid_argument);
    EXPECT_THROW(rhf.set_damping(1.5), std::invalid_argument);
    EXPECT_THROW(rhf.set_damping(nan), std::invalid_argument);
    EXPECT_THROW(rhf.set_grid(75, 0), std::invalid_argument);
    EXPECT_THROW(rhf.set_ghost_atoms({-1}), std::invalid_argument);
    EXPECT_THROW(rhf.set_point_charges({{0.0, 0.0, nan, 0.5}}), std::invalid_argument);
    // A refused call leaves the settings as they were.
    EXPECT_EQ(rhf.max_iter(), RHF{BasisSet::STO3G}.max_iter());
    EXPECT_TRUE(rhf.point_charges().empty());
}

TEST(MeanFieldMethod, SetGridRejectsUntabulatedShellsWithoutChangingCounts)
{
    UKS method{BasisSet::STO3G, 5, 4, cpu::xc::XCType::LSDA, 1};
    method.set_grid(99, 770);
    for (int angular : {1, 700, 771})
    {
        EXPECT_THROW(method.set_grid(50, angular), std::invalid_argument);
        EXPECT_EQ(method.grid_level(), GridLevel::SG0);
        EXPECT_EQ(method.n_radial(), 99);
        EXPECT_EQ(method.n_angular(), 770);
    }
}

TEST(MeanFieldMethod, ResidualToleranceFollowsEnergyTolerance)
{
    RHF rhf{BasisSet::STO3G};
    rhf.set_convergence(1e-10);
    EXPECT_DOUBLE_EQ(rhf.residual_tol(), 1e-5);
    rhf.set_convergence(1e-10, 1e-7);
    EXPECT_DOUBLE_EQ(rhf.residual_tol(), 1e-7);
}

// A method that has already solved uses the new grid like a fresh one.
TEST(MeanFieldMethod, SetGridAfterSolveChangesNextSolve)
{
    const auto frame = make_h2_frame();
    RKS reused{BasisSet::STO3G, cpu::xc::XCType::LSDA};
    reused.set_convergence(1e-12);
    reused.calc_energy(frame);
    const double fine = reused.energy();
    reused.set_grid(20, 50);
    reused.calc_energy(frame);
    RKS fresh{BasisSet::STO3G, cpu::xc::XCType::LSDA};
    fresh.set_convergence(1e-12);
    fresh.set_grid(20, 50);
    fresh.calc_energy(frame);
    EXPECT_NEAR(reused.energy(), fresh.energy(), 1e-11);
    EXPECT_GT(std::abs(fine - fresh.energy()), 1e-9);
}

TEST(MeanFieldMethod, SetVv10RequiresWb97mKohnSham)
{
    const auto wb97m = cpu::xc::XCType::WB97M;
    RKS rks{BasisSet::STO3G, wb97m};
    UKS uks{BasisSet::STO3G, 1, 1, wb97m};
    EXPECT_FALSE(rks.vv10());
    EXPECT_NO_THROW(rks.set_vv10(true));
    EXPECT_NO_THROW(uks.set_vv10(true));
    EXPECT_TRUE(rks.vv10() && uks.vv10());
    RKS pbe{BasisSet::STO3G, cpu::xc::XCType::PBE};
    RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(pbe.set_vv10(true), std::invalid_argument);
    EXPECT_THROW(rhf.set_vv10(true), std::invalid_argument);
    EXPECT_NO_THROW(pbe.set_vv10(false));
}
