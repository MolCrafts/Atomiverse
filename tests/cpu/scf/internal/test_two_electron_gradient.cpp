#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "fixed_density_helpers.h"

TEST(TwoElectronGradient, AccumulateTwoElectronGradientPairsRepeatedCenters) {
    using namespace ATV::cpu::scf;
    const atv_test::FixedHeH heh;
    const internal::IntegralWorkspace p{
        heh.frame, BasisSet::STO3G, 1, false, {}, {}, false, true};
    const xt::xtensor<double, 2> spin =
        heh.occupied * xt::transpose(heh.occupied);
    xt::xtensor<double, 2> gradient = xt::zeros<double>({2, 3});
    accumulate_two_electron_gradient(gradient, p, 2. * spin, spin, spin,
                                     MeanFieldType::HF, SpinType::Restricted,
                                     ATV::cpu::xc::XCType::LSDA);
    EXPECT_NEAR(gradient(0, 0), 0.23588766238130277, 1e-13);
    EXPECT_NEAR(gradient(1, 0), -0.23588766238130293, 1e-13);
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(gradient(0, d) + gradient(1, d), 0., 1e-15);
    for (int a = 0; a < 2; ++a)
        EXPECT_NEAR(gradient(a, 1), 0., 1e-15);
}
