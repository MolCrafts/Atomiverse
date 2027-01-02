/// @file tests/cpu/semiempirical/internal/test_nddo_spin.cpp
/// @brief UHF spin diagnostics from fixed independent projectors.
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_spin.h"
#include "support/reference.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(NddoSpin, NddoSpinMatchesRadicalDoubletsAndTriplet)
{
    // OpenMOPAC 23.2.5, b8e7e3a61c:tools/tb_oracle/inputs/mopac/uhf-23.2.5/
    // inputs/{ch3,nh2,ch2}.mop: AM1 UHF 1SCF GRADIENTS XYZ AUX(PRECISION=9)
    // PRECISE SCFCRT=1.D-12 DISP. In the same order, nddo_spin.npy holds
    // ALPHA_DENSITY_MATRIX then BETA_DENSITY_MATRIX from outputs/*.aux.txt.
    // NUM_ALPHA_ELECTRONS, NUM_BETA_ELECTRONS, TOTAL_SPIN and AO_SPINS
    // grouped by AO_ATOMINDEX below. Only species determine the AO ranges.
    atv_test::Reference in("nddo_spin");
    const auto check = [&](int heavy, int multiplicity, int alpha_count, int beta_count, double squared,
                           const std::vector<double>& expected) {
        SCOPED_TRACE(testing::Message() << "Z=" << heavy << " multiplicity=" << multiplicity);
        cpu::Frame frame(static_cast<LocalInt>(expected.size()));
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_atomic_number)[i] = i == 0 ? heavy : 1;
        const NDDOSystem system(frame, 0, multiplicity);
        std::vector<double> alpha;
        std::vector<double> beta;
        in(alpha, beta);
        ASSERT_EQ(alpha.size(), packed_index(system.n_orbitals, 0));
        ASSERT_EQ(beta.size(), alpha.size());
        ATV::semiempirical::NDDOResult result;
        ATV::cpu::semiempirical::internal::nddo_spin(system, alpha, beta, result);
        EXPECT_EQ(result.n_alpha, alpha_count);
        EXPECT_EQ(result.n_beta, beta_count);
        ASSERT_TRUE(result.spin_squared);
        EXPECT_NEAR(*result.spin_squared, squared, 1e-7);
        const auto& spins = result.spin_populations;
        ASSERT_EQ(spins.size(), expected.size());
        for (std::size_t a = 0; a < spins.size(); ++a)
            EXPECT_NEAR(spins[a], expected[a], 1e-7) << a;
        EXPECT_NEAR(std::accumulate(spins.begin(), spins.end(), 0.0), alpha_count - beta_count, 1e-9);
    };
    check(6, 2, 4, 3, 0.761490635286715,
          {0.06416764717021 + 0.06784000591122 + 0.08185231880223 + 0.96763621515033, -0.05896099599053,
           -0.06172388553257, -0.06081130551088});
    check(7, 2, 4, 3, 0.754127087560282,
          {0.02561364864530 + 0.10289436120855 + 0.01346662476060 + 0.93663430420895, -0.03861217295981,
           -0.03999676586358});
    check(6, 3, 4, 2, 2.01372446841437,
          {0.20194673399744 + 0.18679926845873 + 0.75598114397236 + 0.94100113321327, -0.04228990553647,
           -0.04343837410533});
}
} // namespace
