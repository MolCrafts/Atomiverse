#include "atomiverse/cpu/potentials/bond_harmonic_restrain.h"

#include <gtest/gtest.h>
#include <limits>

using namespace ATV;

namespace
{
struct BondHarmonicRestrain : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::BondHarmonicRestrain bond{{2.}};

    void SetUp() override
    {
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 2);
        f.add_bond(0, 1, 0);
        f.span(kAtom_x)[0] = 3;
        f.span(kAtom_x)[1] = 4.25;
        for (int i : {0, 1})
        {
            f.span(kAtom_y)[i] = 4;
            f.span(kAtom_z)[i] = 5;
        }
    }
};

TEST_F(BondHarmonicRestrain, LaunchHonoursIndependentForceAndStressRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style harmonic/restrain,
    // type 1 K=2. run 0 at r=1.25 then 2.25, thermo_modify norm no. pe=ebond=2,
    // gather_atoms fx=(4,-4), compute pressure NULL bond times volume gives xx=-9.
    bond.build({ctx, f});
    f.span(kAtom_x)[1] = 5.25;
    for (bool force : {false, true})
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(0);
            f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_EQ(f.meta.get(kEnergy), 3);
            EXPECT_EQ(f.meta.get(kEnergyBond), 4);
            EXPECT_EQ(f.span(kAtom_fx)[0], force ? 4 : 0);
            EXPECT_EQ(f.span(kAtom_fx)[1], force ? -4 : 0);
            EXPECT_EQ(f.meta.get(kStress)[0], stress ? -9 : 0);
        }
}
} // namespace
