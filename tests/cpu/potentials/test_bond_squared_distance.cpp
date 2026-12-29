#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "force_determinism_helpers.h"

#include <gtest/gtest.h>

using namespace ATV;

namespace
{
struct BondSquaredDistance : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{3};
    cpu::BondSquaredDistance bond{{2., 3.5}, {0.75, 1.25}};

    void SetUp() override
    {
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        f.add_bond(1, 2, 1);
        constexpr double xyz[][3] = {{0.25, 1.125, 2.25}, {11.5, 1.625, 1.875}, {10.875, 1.375, 2.375}};
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_x)[i] = xyz[i][0];
            f.span(kAtom_y)[i] = xyz[i][1];
            f.span(kAtom_z)[i] = xyz[i][2];
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }

    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondSquaredDistance, LaunchImagesPeriodicBondsWithIndependentRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style gromos.
    // Fixture geometry and coefficients above, bond types shifted to 1,2.
    // run 0, thermo_modify norm no, pe, ebond, gather_atoms f and pressure NULL bond times volume.
    constexpr double forces[][3] = {
        {-2.34375, 1.5625, -1.171875}, {9.86328125, 1.4453125, -4.84375}, {-7.51953125, -3.0078125, 6.015625}};
    constexpr double virial[] = {2.94189453125, -0.029296875, 2.568359375, 3.0517578125, -4.638671875, -0.91796875};
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(0);
            for (int i = 0; i < 3; ++i)
                f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_NEAR(f.meta.get(kEnergy), 1 + 2.8900146484375, 1e-12);
            EXPECT_NEAR(f.meta.get(kEnergyBond), 2 + 2.8900146484375, 1e-12);
            for (int i = 0; i < 3; ++i)
            {
                EXPECT_NEAR(f.span(kAtom_fx)[i], force ? forces[i][0] : 0, force ? 1e-12 : 0);
                EXPECT_NEAR(f.span(kAtom_fy)[i], force ? forces[i][1] : 0, force ? 1e-12 : 0);
                EXPECT_NEAR(f.span(kAtom_fz)[i], force ? forces[i][2] : 0, force ? 1e-12 : 0);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(f.meta.get(kStress)[k], stress ? virial[k] : 0, stress ? 1e-12 : 0);
        }
    }
}
} // namespace
