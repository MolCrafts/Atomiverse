#include "atomiverse/cpu/scf/gks.h"
#include "cpu/scf/driver_plan_helpers.h"
#include <gtest/gtest.h>

namespace
{
using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::GKS;
using ATV::scf::Phase;

TEST(GKS, ConstructorRequiresPositiveToleranceAndCap)
{
    EXPECT_THROW(GKS(BasisSet::STO3G, 0, 0.), std::invalid_argument);
    EXPECT_THROW(GKS(BasisSet::STO3G, 0, 1e-11, 0), std::invalid_argument);
}
TEST(GKS, ConstructorBuildsSpinorStages)
{
    GKS method(BasisSet::STO3G);
    EXPECT_EQ(method.default_budget(), 200);
    EXPECT_DOUBLE_EQ(method.tol(), 1e-11);
    atv_test::scf::expect_plan_has_one_stage_per_phase(
        method, std::array{Phase::fock, Phase::mix, Phase::diagonalize, Phase::density, Phase::check},
        std::array{"gks_fock", "gks_mix", "gks_diagonalize", "gks_density", "gks_check"}, "gks_converged");
}
TEST(GKS, SetInitialDensityRejectsNonHermitianAndNonfiniteInput)
{
    GKS method(BasisSet::STO3G);
    ATV::cpu::linalg::CplxMatrix p({2, 2});
    p.fill(0.);
    p(0, 1) = 1.;
    EXPECT_THROW(method.set_initial_density(p), std::invalid_argument);
    p(0, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(method.set_initial_density(p), std::invalid_argument);
}
TEST(GKS, CalcForcesReportsUnsupported)
{
    GKS method(BasisSet::STO3G);
    ATV::cpu::Frame frame(1);
    EXPECT_FALSE(method.provides_force());
    EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
}
} // namespace
