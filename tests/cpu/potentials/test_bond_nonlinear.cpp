#include "atomiverse/cpu/potentials/bond_nonlinear.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;

namespace
{
struct BondNonlinear : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::BondNonlinear bond{{3.5}, {1.25}, {0.75}};

    void SetUp() override
    {
        ctx.units = units::UnitSystem::lj();
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 2);
        f.add_bond(0, 1, 0);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_x)[i] = 3 + i;
            f.span(kAtom_y)[i] = 4;
            f.span(kAtom_z)[i] = 5;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }

    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondNonlinear, LaunchHonorsIndependentForceAndStressRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style nonlinear,
    // bond_coeff 1 3.5 1.25 0.75, fixture geometry, thermo_modify norm no, run 0.
    // pe = ebond = 0.4375, fx = ±3.9375, pressure NULL bond xx * vol = 3.9375.
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(0);
            f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_EQ(f.meta.get(kEnergy), 1.4375);
            EXPECT_EQ(f.meta.get(kEnergyBond), 2.4375);
            EXPECT_EQ(f.span(kAtom_fx)[0], force ? -3.9375 : 0);
            EXPECT_EQ(f.span(kAtom_fx)[1], force ? 3.9375 : 0);
            EXPECT_EQ(f.meta.get(kStress)[0], stress ? 3.9375 : 0);
        }
    }
}
} // namespace
