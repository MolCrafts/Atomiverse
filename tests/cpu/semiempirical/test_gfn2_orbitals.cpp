/// @file tests/cpu/semiempirical/test_gfn2_orbitals.cpp
/// @brief GFN2 orbital energies, occupations and frontier gap.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, LastOrbitalEnergiesMatchNeutralWaterAndItsCation)
{
    // xtb 6.8.0 water.xyz --gfn 2 --chrg Q --uhf Q --etemp T --acc 0.0005
    // --iterations 250 --norestart --parallel 1 --json. Coordinates below in Angstrom.
    // xtbout.json reports levels and gap in eV and occupations in e to eight
    // decimals. Use the 1e-4 eV and 1e-5 e acceptance limits at 1e-8 e SCC.
    auto frame = qm::make_water();
    frame.span(kAtom_x)[1] = 0.9572;
    frame.span(kAtom_x)[2] = -0.239;
    frame.span(kAtom_y)[2] = 0.927;
    const auto check = [&](int charge, double temperature, const std::array<double, 6>& levels,
                           const std::array<double, 6>& occupations, double gap) {
        GFN2 method{charge, charge + 1, DftbBoundary::cluster, 0., temperature};
        method.set_convergence(1e-8);
        method.set_max_iter(250);
        auto positions = frame;
        positions.box = cpu::Box{};
        cpu::FramePairs pairs(positions, 2., cpu::NeighborListMode::Full);
        auto& ctx = pairs.context().runtime;
        method.build({ctx, frame});
        method.launch({ctx, frame, 0, 0, false});
        ASSERT_EQ(method.last_orbital_energies().size(), levels.size());
        EXPECT_TRUE(std::ranges::equal(method.last_alpha_orbital_energies(), method.last_orbital_energies()));
        EXPECT_TRUE(std::ranges::equal(method.last_beta_orbital_energies(), method.last_orbital_energies()));
        ASSERT_EQ(method.last_occupations().size(), occupations.size());
        for (std::size_t i = 0; i < levels.size(); ++i)
        {
            EXPECT_NEAR(method.last_orbital_energies()[i], levels[i], 1e-4);
            EXPECT_NEAR(method.last_occupations()[i], occupations[i], 1e-5);
        }
        EXPECT_NEAR(method.last_homo_lumo_gap(), gap, 1e-4);
        EXPECT_DOUBLE_EQ(method.last_alpha_homo_lumo_gap(), method.last_homo_lumo_gap());
        const std::size_t beta = charge == 0 ? 4 : 3;
        EXPECT_NEAR(method.last_beta_homo_lumo_gap(), levels[beta] - levels[beta - 1], 1e-4);
    };
    check(0, 10000., {-18.55221423, -15.41585016, -14.00788352, -12.17891769, 2.47655738, 6.70992630},
          {1.99999977, 1.99999111, 1.99995443, 1.99961951, 0.00043201, 0.00000318}, 14.65547506);
    check(1, 0., {-29.95438820, -27.03877538, -25.91634928, -24.51467449, -7.11406421, -2.59952346},
          {2., 2., 2., 1., 0., 0.}, 17.40061027);
}

TEST(GFN2, LastHomoLumoGapRequiresBothFrontierLevels)
{
    auto frame = qm::make_h2();
    for (int charge : {2, -2})
    {
        GFN2 method{charge};
        auto positions = frame;
        positions.box = cpu::Box{};
        cpu::FramePairs pairs(positions, 2., cpu::NeighborListMode::Full);
        auto& ctx = pairs.context().runtime;
        method.build({ctx, frame});
        method.launch({ctx, frame, 0, 0, false});
        EXPECT_EQ(method.last_orbital_energies().size(), 2U);
        EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));
    }
}
