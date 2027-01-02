/// @file integration/lowdin_ecp.cpp
/// @brief Retained RHF populations of neutral gold hydride.
#include <gtest/gtest.h>

#include <vector>

#include "atomiverse/cpu/observe/lowdin.h"
#include "cpu/scf/mean_field_helpers.h"

namespace
{
using namespace ATV;

TEST(Lowdin, LowdinChargeUsesSolvedCoreAfterReselectingEcp)
{
    auto frame = atv_test::scf::make_h2_frame(1.524);
    frame.span(kAtom_atomic_number)[0] = 79;
    frame.span(kAtom_mass)[0] = 196.97;
    cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2SVP, 0, 1e-12, 200};
    const auto observer = rhf.result_handle();
    rhf.set_ecp("def2-ECP");
    rhf.calc_energy(frame);
    ASSERT_TRUE(rhf.converged());
    ASSERT_EQ(rhf.determinant().n_electrons_total(), 20);

    // PySCF 2.15.1 ordinary Löwdin, RHF/def2-SVP with def2-ECP, AuH at 1.524 Å.
    // The residual threshold is 1e-6. The trace conserves charge to roundoff.
    rhf.set_ecp("");
    const auto charge = cpu::lowdin_charge(rhf.result_handle(), frame);
    ASSERT_EQ(charge.size(), 2u);
    EXPECT_NEAR(charge[0], 0.135546962260, 1e-6);
    EXPECT_NEAR(charge[1], -0.135546962260, 1e-6);
    EXPECT_NEAR(charge[0] + charge[1], 0., 1e-10);
    EXPECT_EQ(cpu::lowdin_charge(observer, frame), charge);
    EXPECT_EQ(cpu::lowdin_spin(observer, frame), (std::vector<double>{0., 0.}));

    // A pre-bound observer follows the next solve back to all-electron H2.
    auto hydrogen = atv_test::scf::make_h2_frame();
    rhf.calc_energy(hydrogen);
    ASSERT_TRUE(rhf.converged());
    ASSERT_TRUE(observer.ecp);
    EXPECT_TRUE(observer.ecp->empty());
    const auto all_electron = cpu::lowdin_charge(observer, hydrogen);
    ASSERT_EQ(all_electron.size(), 2u);
    EXPECT_NEAR(all_electron[0], 0., 1e-10);
    EXPECT_NEAR(all_electron[1], 0., 1e-10);
}
} // namespace
