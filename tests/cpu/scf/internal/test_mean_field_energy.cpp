#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include <gtest/gtest.h>

TEST(MeanFieldEnergy, MeanFieldEnergyAtDensityRetainsDiffuseTermsInHalfTrace) {
    using namespace ATV::cpu::scf;
    const RealMatrix p = {{1., 1.}, {1., 1.}};
    const RealMatrix f = {{-1024., 0x1p-45}, {0x1p-45, 1024.}};
    const auto energy = internal::mean_field_energy_at_density(
        true, true, f, f, {}, {}, p, {}, p, {}, 0., 0., 0., 0., 0.);
    EXPECT_EQ(energy.total, 0x1p-44);
}
