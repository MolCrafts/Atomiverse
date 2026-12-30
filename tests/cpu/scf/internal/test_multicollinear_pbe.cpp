#include "atomiverse/cpu/scf/internal/multicollinear_pbe.h"
#include "support/reference.h"
#include <gtest/gtest.h>

namespace
{
using ATV::cpu::scf::internal::MulticollinearPbe;

TEST(MulticollinearPbe, ConstructorRejectsUnsupportedAngularRule)
{
    EXPECT_THROW(MulticollinearPbe(771), std::invalid_argument);
}

TEST(MulticollinearPbe, EvaluateMatchesSpinProjectedEnergyAndCartesianPartials)
{
    // PySCF 2.15.1 / LibXC 7.2.2 / mcfun 0.3.0. NumInt2C.mcfun_eval_xc_adapter
    // GGA_X_PBE,GGA_C_PBE, deriv=1, xctype=GGA. Each record stores the full
    // spin_samples, input rho[4,4], n*eps and v[4,4] in atomic units.
    // Nonparallel gradients, zero m with finite grad m, uniform, dilute,
    // nearly empty minority. The 6-point rule isolates the three axis pairs.
    atv_test::Reference in("multicollinear_pbe");
    for (int count : {770, 6, 50})
    {
        const MulticollinearPbe functional(count);
        for (int i = 0; i < 5; ++i)
        {
            SCOPED_TRACE(::testing::Message() << "samples=" << count << " case=" << i);
            int samples = 0;
            MulticollinearPbe::Fields fields{};
            MulticollinearPbe::Fields potential{};
            double energy = 0;
            in(samples, fields, energy, potential);
            ASSERT_EQ(samples, count);
            const auto result = functional.evaluate(fields);
            EXPECT_NEAR(result.energy_density, energy, 1e-12 * std::max(1., std::abs(energy)));
            for (int k = 0; k < 4; ++k)
            {
                for (int d = 0; d < 4; ++d)
                {
                    const double ref = potential[k][d];
                    EXPECT_NEAR(result.potential[k][d], ref, 1e-12 * std::max(1., std::abs(ref))) << k << "," << d;
                }
            }
        }
    }
}

TEST(MulticollinearPbe, EvaluateUnpolarizedPointHasNoMagneticResponse)
{
    // PySCF 2.15.1 / LibXC 7.2.2 / mcfun 0.3.0, same adapter as above.
    // All spin gradients vanish here, unlike the second record of each rule.
    MulticollinearPbe::Fields fields{};
    fields[0] = {0.43, 0.06, -0.02, 0.04};
    const auto point = MulticollinearPbe(770).evaluate(fields);
    EXPECT_NEAR(point.energy_density, -0.2673830377341259, 1e-12);
    MulticollinearPbe::Fields expected{};
    expected[0] = {-0.8155654362060014, -7.327721081057186e-06, 2.442573693685771e-06, -4.885147387371542e-06};
    for (int k = 0; k < 4; ++k)
    {
        for (int d = 0; d < 4; ++d)
            EXPECT_NEAR(point.potential[k][d], expected[k][d], 1e-12) << k << "," << d;
    }
}

TEST(MulticollinearPbe, EvaluateSaturatedAxisIncludesMinorityResponse)
{
    // Same adapter and versions as above, six directions, mz = n.
    // The +/-z pair samples an empty spin channel at the density floor.
    MulticollinearPbe::Fields fields{};
    fields[0] = {0.43, 0.06, -0.02, 0.04};
    fields[3] = fields[0];
    const auto point = MulticollinearPbe(6).evaluate(fields);
    EXPECT_NEAR(point.energy_density, -0.8222511563750781, 1e-12);
    EXPECT_NEAR(point.potential[0][0], 81407758708173.17, 81407758708173.17 * 1e-12);
    EXPECT_NEAR(point.potential[0][1], -10.509719005252364, 10.509719005252364 * 1e-12);
    EXPECT_NEAR(point.potential[3][1], -0.0003795849452826287, 1e-12);
}

TEST(MulticollinearPbe, EvaluateVacuumHasZeroEnergyAndPotential)
{
    const auto vacuum = MulticollinearPbe(50).evaluate({});
    EXPECT_EQ(vacuum.energy_density, 0.);
    EXPECT_EQ(vacuum.potential, MulticollinearPbe::Fields{});
}
} // namespace
