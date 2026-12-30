#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/mean_field_energy.h"

namespace ATV::cpu::scf::internal
{

TEST(MeanFieldEnergy, MeanFieldEnergyAtDensityRetainsSmallRestrictedKsTerms)
{
    // The middle diagonal survives cancellation across blocks and the tail.
    RealMatrix P = xt::zeros<double>({9, 9});
    RealMatrix H = P;
    RealMatrix J = P;
    P(0, 0) = P(4, 4) = P(8, 8) = 2;
    H(0, 0) = J(0, 0) = 0x1p54;
    H(4, 4) = 1;
    J(4, 4) = 3;
    H(8, 8) = J(8, 8) = -0x1p54;
    const auto energy = mean_field_energy_at_density(true, false, H, {}, {}, J, P, P, -0.5, -0.25, 1, 0, 0);
    EXPECT_DOUBLE_EQ(energy.one_electron, 2);
    EXPECT_DOUBLE_EQ(energy.coulomb, 3);
    EXPECT_DOUBLE_EQ(energy.total, 5.25);
}

TEST(MeanFieldEnergy, MeanFieldEnergyAtDensityRetainsDiffuseTermsInHalfTrace)
{
    const RealMatrix p = {{1., 1.}, {1., 1.}};
    const RealMatrix f = {{-1024., 0x1p-45}, {0x1p-45, 1024.}};
    const auto energy = mean_field_energy_at_density(true, true, f, f, {}, {}, p, {}, 0., 0., 0., 0., 0.);
    EXPECT_EQ(energy.total, 0x1p-44);
}

TEST(MeanFieldEnergy, MeanFieldEnergyAtDensityRetainsDiffuseTermsAcrossSpinTraces)
{
    const RealMatrix p = {{1., 1.}, {1., 1.}};
    const RealMatrix h = {{-1024., 0x1p-45}, {0x1p-45, 1024.}};
    const RealMatrix f = xt::zeros<double>({2, 2});
    // Each spin contributes two small off-diagonal terms to the core trace.
    const auto energy = mean_field_energy_at_density(false, true, h, f, f, {}, p, p, 0., 0., 0., 0., 0.);
    EXPECT_EQ(energy.one_electron, 0x1p-43);
    EXPECT_EQ(energy.total, 0x1p-44);
}

} // namespace ATV::cpu::scf::internal
