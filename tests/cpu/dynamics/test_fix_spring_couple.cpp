#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "support/reference.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>

namespace
{
using namespace ATV;

struct FixSpringCouple : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::md::FixSpringCouple spring{2, 1, 2, {0, std::nullopt, 0}, 1};
    void SetUp() override
    {
        f.box = cpu::Box::cubic(10);
        f.block("atoms").insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        for (int i = 0; i < 2; ++i)
        {
            f.span(cpu::kAtomGroupMask)[i] = i + 1;
            f.span(kAtom_mass)[i] = i + 1;
        }
        f.span(kAtom_x)[1] = 3;
        spring.build({ctx, f});
    }
};
TEST_F(FixSpringCouple, ConstructorRejectsInvalidParameters)
{
    const double inf = std::numeric_limits<double>::infinity();
    using Spring = cpu::md::FixSpringCouple;
    EXPECT_THROW((Spring{1, 1, 1, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 3, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 0, 2, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {0, inf}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {0}, -1}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {0}, inf}), std::invalid_argument);
    EXPECT_THROW((Spring{0, 1, 2, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{inf, 1, 2, {0}}), std::invalid_argument);
}

TEST_F(FixSpringCouple, BuildRejectsInvalidGroupColumn)
{
    auto& atoms = f.block("atoms");
    atoms.restride("group_mask", 2);
    f.span(cpu::kAtomGroupMask)(0, 1) = 2;
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.erase("group_mask");
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.insert("group_mask", {ColDType::Storage, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.erase("group_mask");
    atoms.insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, 0, kDynamicFieldId});
    f.span(cpu::kAtomGroupMask)[0] = 1;
    f.span(cpu::kAtomGroupMask)[1] = 2;
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}

TEST_F(FixSpringCouple, BuildRejectsUnsetGroupMask)
{
    f.block("atoms").mark_unset("group_mask");
    try
    {
        spring.build({ctx, f});
        FAIL() << "An unset mask must not select the stored groups";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("supply atoms.group_mask"), std::string::npos);
    }
}

TEST_F(FixSpringCouple, BuildRejectsInvalidMass)
{
    for (double m : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_mass)[0] = m;
        EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    }
    f.span(kAtom_mass)[0] = 1;
    f.block("atoms").mark_unset("mass");
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}

TEST_F(FixSpringCouple, BuildRejectsRespa)
{
    md::Respa respa({2});
    ctx.md.respa = &respa;
    EXPECT_THROW(spring.build({ctx, f}), std::runtime_error);
}

TEST_F(FixSpringCouple, InitializeForcesAccumulatesWithoutVirial)
{
    f.span(kAtom_fx)[0] = 7;
    f.meta.get(kEnergy) = 3;
    f.meta.get(kStress)[0] = 9;
    const auto stress = f.meta.get(kStress);
    spring.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_fx)[0], 11);
    EXPECT_EQ(f.span(kAtom_fx)[1], -4);
    EXPECT_EQ(f.meta.get(kEnergy), 7);
    EXPECT_EQ(f.meta.get(kStress), stress);
}

TEST_F(FixSpringCouple, InitializeForcesRefreshesGroupsBeforeNextHalfKick)
{
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(10);
    frame.block("atoms").insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = 1 + 2 * i;
    }
    frame.span(cpu::kAtomGroupMask)[0] = 1;
    frame.span(cpu::kAtomGroupMask)[1] = 2;
    cpu::md::FixSpringCouple bias(1, 1, 2, {0, std::nullopt, std::nullopt}, 2);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{0.25});
    sim.on(md::Phase::post_force).add_ref(bias, bias.default_bindings().front().order);
    sim.run(frame, 1);

    // Moving B from x=3 to x=5 gives an initial load of 2. Each selected atom
    // drifts by dt², leaving a load of 1.875 for the second half kick.
    frame.span(cpu::kAtomGroupMask)[1] = 0;
    frame.span(cpu::kAtomGroupMask)[2] = 2;
    sim.run(frame, 1);
    EXPECT_EQ(frame.span(kAtom_x)[0], 1.0625);
    EXPECT_EQ(frame.span(kAtom_x)[1], 3);
    EXPECT_EQ(frame.span(kAtom_x)[2], 4.9375);
    EXPECT_EQ(frame.span(kAtom_vx)[0], 0.484375);
    EXPECT_EQ(frame.span(kAtom_vx)[1], 0);
    EXPECT_EQ(frame.span(kAtom_vx)[2], -0.484375);
    EXPECT_EQ(bias.com_a()[0], 1.0625);
    EXPECT_EQ(bias.com_b()[0], 4.9375);
    EXPECT_EQ(bias.force()[0], 1.875);
    EXPECT_EQ(bias.reaction()[0], -1.875);
    EXPECT_EQ(bias.signed_force(), 1.875);
    EXPECT_EQ(bias.last_energy(), 1.7578125);
}

// LAMMPS 22 Jul 2025, units lj, atom_style atomic, periodic cells below.
// A id 1 2, B id 2 3 (prism) or 3 4 (cube), pair_style zero 3, skin 0.003,
// fix nve, dt 0.002, fix c A spring couple B 2.5 0.5 NULL -1 r0,
// fix_modify c energy yes, thermo_modify norm no. Columns are pe = f_c,
// f_c[1:4], compute com A and B, then image, x, v, f in ascending tag order.
struct SpringPin
{
    using Triple = std::array<double, 3>;
    double energy;
    Triple force;
    double signed_force;
    Triple com_a, com_b;
    std::array<Triple, 4> image, x, v, f;

    void read(atv_test::Reference& in) { in(energy, force, signed_force, com_a, com_b, image, x, v, f); }

    void check(const cpu::Frame& frame, const cpu::md::FixSpringCouple& bias) const
    {
        SCOPED_TRACE(frame.meta.get(kStep));
        const auto check_load = [](double actual, double expected) {
            EXPECT_TRUE(std::isfinite(actual));
            EXPECT_NEAR(actual, expected, expected == 0 ? 1e-10 : 1e-8 * std::abs(expected));
        };
        const auto check_state = [](double actual, double expected) {
            EXPECT_TRUE(std::isfinite(actual));
            EXPECT_NEAR(actual, expected, 1e-8 * std::max(1., std::abs(expected)));
        };
        check_load(frame.meta.get(kEnergy), energy);
        check_load(bias.last_energy(), energy);
        check_load(bias.signed_force(), signed_force);
        ASSERT_EQ(frame.nlocal(), 4);
        const auto& index = frame.meta.get(cpu::kTagIndex);
        const std::array pos{kAtom_x, kAtom_y, kAtom_z};
        const std::array vel{kAtom_vx, kAtom_vy, kAtom_vz};
        const std::array loads{kAtom_fx, kAtom_fy, kAtom_fz};
        for (int d = 0; d < 3; ++d)
        {
            SCOPED_TRACE(d);
            check_state(bias.com_a()[d], com_a[d]);
            check_state(bias.com_b()[d], com_b[d]);
            check_load(bias.force()[d], force[d]);
            check_load(bias.reaction()[d], -force[d]);
            double net = 0;
            for (int i = 0; i < 4; ++i)
            {
                SCOPED_TRACE(i);
                const int row = index.at(i + 1);
                ASSERT_GE(row, 0);
                ASSERT_LT(row, frame.nlocal());
                ASSERT_EQ(frame.span(kAtom_tag)[row], i + 1);
                EXPECT_EQ(frame.span(kAtom_image)(row, d), image[i][d]);
                check_state(frame.span(pos[d])[row], x[i][d]);
                check_state(frame.span(vel[d])[row], v[i][d]);
                check_load(frame.span(loads[d])[row], f[i][d]);
                net += frame.span(loads[d])[row];
            }
            EXPECT_NEAR(net, 0, 1e-10);
        }
    }
};

TEST_F(FixSpringCouple, LaunchMatchesLammpsAcrossSplitAndContinuousVerletSteps)
{
    using Steps = std::array<SpringPin, 3>;
    const auto pins = atv_test::Reference::load<std::array<std::array<Steps, 2>, 2>>("spring_couple");
    for (bool crossing : {false, true})
    {
        auto cell = Mat3::cubic(16);
        if (!crossing)
        {
            cell(0, 1) = 2;
            cell(0, 2) = 1;
            cell(1, 2) = -1;
        }
        cpu::Frame initial(4);
        initial.box.set_cell(cell);
        initial.block("atoms").insert("group_mask",
                                      {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        // Start in reverse tag order so that row offsets cannot stand in for atom identities.
        const int types[] = {1, 3, 2, 1};
        const int masks[] = {crossing ? 2 : 0, 2, crossing ? 1 : 3, 1};
        const double xyz[][3] = {{9, 9, 9}, {7, 6, 5}, {4, 5, 3}, {crossing ? 15.999 : 2., 2, 2}};
        for (int i = 0; i < 4; ++i)
        {
            initial.span(kAtom_tag)[i] = 4 - i;
            initial.span(kAtom_type)[i] = types[i];
            initial.span(kAtom_mass)[i] = types[i];
            initial.span(cpu::kAtomGroupMask)[i] = masks[i];
            initial.span(kAtom_x)[i] = xyz[i][0];
            initial.span(kAtom_y)[i] = xyz[i][1];
            initial.span(kAtom_z)[i] = xyz[i][2];
        }
        initial.span(kAtom_vx)[3] = crossing ? 2 : 0;
        initial.span(kAtom_image)(1, 1) = crossing ? 0 : 1;

        for (int r0 : {1, 9})
        {
            const auto& steps = pins[crossing ? 1 : 0][r0 == 9 ? 1 : 0];
            for (bool split : {true, false})
            {
                cpu::Frame frame(initial);
                frame.rebuild_tag_index(0, 4);
                cpu::md::FixSpringCouple bias(2.5, 1, 2, {0.5, std::nullopt, -1}, r0);
                cpu::md::MD sim;
                sim.set_units("lj");
                sim.set_integrator(cpu::md::VelocityVerlet{0.002});
                sim.set_neighbor(cpu::NeighborList<>{3, 0.003});
                sim.on(md::Phase::post_force).add_ref(bias, bias.default_bindings().front().order);
                SCOPED_TRACE(testing::Message() << "crossing=" << crossing << " r0=" << r0 << " split=" << split);
                if (split)
                {
                    sim.run(frame, 0);
                    steps[0].check(frame, bias);
                    sim.run(frame, 1);
                    steps[1].check(frame, bias);
                }
                sim.run(frame, split ? 1 : 2);
                steps[2].check(frame, bias);
            }
        }
    }
}

TEST_F(FixSpringCouple, LaunchClampsCoincidentDistance)
{
    f.span(kAtom_x)[1] = 0;
    spring.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(spring.last_energy(), (1 - 1e-10) * (1 - 1e-10));
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(spring.signed_force(), 0);
}

TEST_F(FixSpringCouple, LaunchRespectsEnergyOnly)
{
    spring.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(spring.last_energy(), 4);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(FixSpringCouple, LaunchRejectsInvalidSelection)
{
    f.meta.get(kEnergy) = 5;
    f.span(kAtom_fx)[0] = 2;
    auto mask = f.span(cpu::kAtomGroupMask);
    for (int bad : {0, -1})
    {
        mask[1] = bad;
        EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
    mask[1] = 2;
    f.span(kAtom_mass)[1] = 0;
    EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 5);
    EXPECT_EQ(f.span(kAtom_fx)[0], 2);
}

TEST_F(FixSpringCouple, LaunchKeepsSubfloorDisplacement)
{
    constexpr double distance = 0x1p-35;
    f.span(kAtom_x)[1] = distance;
    spring.launch({ctx, f, 0, 0});
    const double expected = 2 * (1e-10 - 1) * distance / 1e-10;
    EXPECT_DOUBLE_EQ(spring.last_energy(), (1 - 1e-10) * (1 - 1e-10));
    EXPECT_DOUBLE_EQ(spring.signed_force(), expected);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -expected);
}

TEST_F(FixSpringCouple, LaunchAtEquilibrium)
{
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_y)[1] = 6;
    spring.launch({ctx, f, 0, 0});
    EXPECT_EQ(spring.last_energy(), 0);
    EXPECT_EQ(spring.signed_force(), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(FixSpringCouple, LaunchTracksMassAndMaskAfterPermutation)
{
    f.rebuild_tag_index(0, 2);
    const TagInt order[] = {1, 0};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    EXPECT_EQ(f.span(cpu::kAtomGroupMask)[0], 2);
    // Share the atom at x=3. With mass 3 against 1, C_A=2.25 and C_B=3.
    f.span(cpu::kAtomGroupMask)[0] = 3;
    f.span(kAtom_mass)[0] = 3;
    spring.launch({ctx, f, 0, 0});
    EXPECT_EQ(spring.com_a()[0], 2.25);
    EXPECT_EQ(spring.com_b()[0], 3);
    EXPECT_EQ(spring.signed_force(), -0.5);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0.125);
    EXPECT_EQ(f.span(kAtom_fx)[1], -0.125);
}

TEST_F(FixSpringCouple, LaunchCancelsSharedLoadsBeforeAccumulation)
{
    f.span(cpu::kAtomGroupMask)[0] = 3;
    f.span(cpu::kAtomGroupMask)[1] = 3;
    f.span(kAtom_fx)[0] = 1;
    cpu::md::FixSpringCouple offset(1e18, 1, 2, {1, 0, 0});
    offset.build({ctx, f});
    offset.launch({ctx, f, 0, 0});
    EXPECT_EQ(offset.force()[0], -1e18);
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0);
}
} // namespace
