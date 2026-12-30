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
    {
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
}

TEST_F(BondHarmonicRestrain, ConstructorRejectsMissingAndNonfiniteStiffness)
{
    EXPECT_THROW(cpu::BondHarmonicRestrain({}), std::invalid_argument);
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        EXPECT_THROW(cpu::BondHarmonicRestrain({2., bad}), std::invalid_argument);
}

TEST_F(BondHarmonicRestrain, BuildRejectsInvalidTopologyBeforeCapture)
{
    f.span(kAtom_num_bond)[0] = -1;
    EXPECT_THROW(bond.build({ctx, f}), std::runtime_error);
    f.span(kAtom_num_bond)[0] = 1;
    f.span(kAtom_bond_type)(0, 0) = 1;
    EXPECT_THROW(bond.build({ctx, f}), std::runtime_error);
    f.span(kAtom_bond_type)(0, 0) = 0;
    f.span(kAtom_bond_atom)(0, 0) = 3;
    EXPECT_THROW(bond.build({ctx, f}), std::runtime_error);
    f.span(kAtom_bond_atom)(0, 0) = 1;
    f.span(kAtom_x)[1] = 5;
    bond.build({ctx, f});
    bond.launch({ctx, f});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
}

TEST_F(BondHarmonicRestrain, LaunchRetriesARejectedTopologyRevision)
{
    bond.build({ctx, f});
    f.span(kAtom_x)[1] = 5.25;
    f.span(kAtom_bond_type)(0, 0) = -1;
    f.rebuild_tag_index(0, 2);
    EXPECT_THROW(bond.launch({ctx, f}), std::runtime_error);
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
    f.span(kAtom_bond_type)(0, 0) = 0;
    bond.launch({ctx, f});
    EXPECT_EQ(f.meta.get(kEnergyBond), 2);
}

TEST_F(BondHarmonicRestrain, LaunchReimagesTheOriginalCartesianDisplacement)
{
    f.span(kAtom_x)[1] = 11;
    bond.build({ctx, f});
    // Reference separation 8 wraps to 4 in the original box and to 2 after contraction.
    f.span(kAtom_x)[1] = 6;
    f.box.set_cell(Mat3::diagonal(10, 13, 14));
    bond.launch({ctx, f});
    EXPECT_EQ(f.meta.get(kEnergyBond), 2);
    EXPECT_EQ(f.span(kAtom_fx)[1], -4);
}

TEST_F(BondHarmonicRestrain, LaunchStretchesInitiallyCoincidentEndpoints)
{
    f.span(kAtom_x)[1] = 3;
    bond.build({ctx, f});
    f.span(kAtom_x)[1] = 4.5;
    bond.launch({ctx, f});
    // U = 2 r², F = -4 r.
    EXPECT_EQ(f.meta.get(kEnergyBond), 4.5);
    EXPECT_EQ(f.span(kAtom_fx)[1], -6);
}

TEST_F(BondHarmonicRestrain, BuildRejectsChangedUnitsAndNewIdentities)
{
    bond.build({ctx, f});
    bond.destroy({ctx, f});
    ctx.units = units::from_style("metal");
    EXPECT_THROW(bond.build({ctx, f}), std::runtime_error);
    ctx.units = units::from_style("lj");
    ctx.units.bind_reference({"reduced", 1., 1., 1.});
    EXPECT_THROW(bond.build({ctx, f}), std::runtime_error);
    ctx.units = units::from_style("lj");
    cpu::Frame extra(3);
    extra.rebuild_tag_index(0, 3);
    extra.add_bond(0, 1, 0);
    EXPECT_THROW(bond.build({ctx, extra}), std::runtime_error);
    f.span(kAtom_tag)[0] = 9;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    EXPECT_THROW(bond.build({ctx, f}), std::runtime_error);
}
} // namespace
