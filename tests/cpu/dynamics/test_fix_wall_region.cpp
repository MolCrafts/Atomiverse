#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::md::FixWallRegion;

TEST(FixWallRegion, LaunchAddsOnlyRequestedOwnedContributions)
{
    // LAMMPS 2025-07-22 update 4, units lj, sphere 10 10 10 3.5 side in,
    // wall/region harmonic 2.5 1 2, atom (11,8,12), run 0. f_w, f_w[1:3],
    // gather_atoms f and volume times compute pressure NULL fix, rounded.
    constexpr std::array force{-2.5, 5., -5.};
    constexpr std::array virial{5. / 12, 5. / 3, 5. / 3, -5. / 6, 5. / 6, -5. / 3};
    const std::array keys{kAtom_fx, kAtom_fy, kAtom_fz};
    cpu::Context ctx;
    FixWallRegion wall({10, 10, 10}, 3.5, "in", 2.5, 2);
    for (bool forces : {false, true})
        for (bool stress : {false, true})
        {
            cpu::Frame f(2);
            f.set_nlocal(1);
            f.set_nghost(1);
            f.span(kAtom_x)[0] = 11;
            f.span(kAtom_y)[0] = 8;
            f.span(kAtom_z)[0] = 12;
            f.span(kAtom_x)[1] = 18;
            for (auto key : keys)
                f.span(key)[0] = 2;
            f.meta.get(kEnergy) = 1;
            auto& w = f.meta.get(kStress);
            for (int k = 0; k < 6; ++k)
                w[k] = 3;
            wall.launch({ctx, f, 0, 0, forces, stress});
            EXPECT_DOUBLE_EQ(wall.last_energy(), 5.625);
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 6.625);
            for (int k = 0; k < 3; ++k)
            {
                EXPECT_NEAR(wall.last_reaction()[k], -force[k], 1e-10);
                EXPECT_NEAR(f.span(keys[k])[0], 2 + (forces ? force[k] : 0), 1e-10);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(w[k], 3 + (stress ? virial[k] : 0), 1e-10);
        }
}
} // namespace
