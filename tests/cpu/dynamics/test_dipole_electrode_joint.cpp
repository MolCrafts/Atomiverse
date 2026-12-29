/// @file tests/cpu/dynamics/test_dipole_electrode_joint.cpp
/// @brief Unit tests of `cpu::md::DipoleElectrodeJoint`
///        (cpu/dynamics/dipole_electrode_joint.h): constructor
///        and build checks and what one `launch()` solves and writes.
#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"
#include "atomiverse/cpu/frame/frame.h"
#include "cpu/neighbor/all_pairs_list.h"

using namespace ATV;
using md::ElectrodeNeutrality;

namespace
{

/// Minimal parallel-plate + two electrolyte ions (R=0).
cpu::Frame toy_cell()
{
    cpu::Frame f(4);
    const double z[4] = {2.0, 18.0, 8.0, 12.0};
    const double q0[4] = {0.0, 0.0, 1.0, -1.0};
    const int typ[4] = {1, 2, 3, 4};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_charge)[i] = q0[i];
        f.span(kAtom_type)[i] = typ[i];
        f.span(kAtom_mass)[i] = (typ[i] < 3) ? 12.0 : 1.0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    f.box = cpu::Box::orthorhombic(10.0, 10.0, 20.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

} // namespace

TEST(DipoleElectrodeJoint, LaunchMatchesConstPotBOWithoutPolarizability)
{
    auto f_joint = toy_cell();
    auto f_bo = toy_cell();

    cpu::md::DipoleElectrodeJoint joint(
        /*eta=*/2.0, /*alpha_by_type=*/{0.0, 0.0, 0.0, 0.0, 0.0});
    joint.add_electrode(1, 0.0);
    joint.add_electrode(2, 1.0);
    joint.set_electroneutrality(true);
    joint.set_convergence(1e-12);

    cpu::md::ConstPotBO bo(2.0);
    bo.add_electrode(1, 0.0);
    bo.add_electrode(2, 1.0);
    bo.set_neutrality(ElectrodeNeutrality::Electrodes);

    cpu::Context ctx;
    joint.build({ctx, f_joint});
    joint.launch({ctx, f_joint, 0, 0});
    bo.build({ctx, f_bo});
    bo.launch({ctx, f_bo, 0, 0});

    EXPECT_TRUE(joint.last_joint_converged());
    EXPECT_NEAR(joint.total_charge(0), bo.total_charge(0), 1e-10);
    EXPECT_NEAR(joint.total_charge(1), bo.total_charge(1), 1e-10);
    EXPECT_LE(joint.neutrality_residual(), 1e-10);
    // All dipoles zero
    for (double m : joint.last_mu())
        EXPECT_NEAR(m, 0.0, 1e-14);
}

TEST(DipoleElectrodeJoint, LaunchConvergesJointChargesAndDipoles)
{
    auto f = toy_cell();
    cpu::md::DipoleElectrodeJoint joint(2.0,
                                        /*alpha_by_type=*/{0.0, 0.0, 0.0, 1.0, 1.5});
    joint.add_electrode(1, 0.0);
    joint.add_electrode(2, 1.0);
    joint.set_thole(0.39);
    joint.set_electroneutrality(true);
    joint.set_convergence(1e-12);

    cpu::Context ctx;
    joint.build({ctx, f});
    joint.launch({ctx, f, 0, 0});

    EXPECT_TRUE(joint.last_joint_converged());
    EXPECT_GT(joint.last_joint_iters(), 1);
    EXPECT_LE(joint.neutrality_residual(), 1e-10);
    EXPECT_NEAR(joint.total_charge(0) + joint.total_charge(1), 0.0, 1e-10);
    // Frame write-back of electrode Q
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[0]), joint.total_charge(0), 1e-14);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[1]), joint.total_charge(1), 1e-14);
    // Electrolyte charges preserved
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[2]), 1.0, 1e-14);
    EXPECT_NEAR(static_cast<double>(f.span(kAtom_charge)[3]), -1.0, 1e-14);
    // Non-zero μ_z on polarizable ions; transverse ~0 by symmetry
    const auto& mu = joint.last_mu();
    ASSERT_EQ(mu.size(), 12u);
    EXPECT_NEAR(mu[3 * 2 + 0], 0.0, 1e-10);
    EXPECT_NEAR(mu[3 * 2 + 1], 0.0, 1e-10);
    EXPECT_GT(std::fabs(mu[3 * 2 + 2]), 1e-4);
    EXPECT_NEAR(mu[3 * 3 + 0], 0.0, 1e-10);
    EXPECT_NEAR(mu[3 * 3 + 1], 0.0, 1e-10);
    EXPECT_GT(std::fabs(mu[3 * 3 + 2]), 1e-4);
}

// A driver sorts the rows in space. The moments keep the order of the tags, in
// both solvers.
TEST(DipoleElectrodeJoint, LastMuIsInTagOrder)
{
    for (const bool periodic : {false, true})
    {
        auto sorted = toy_cell();
        auto reversed = toy_cell();
        for (int i = 0; i < 4; ++i)
        {
            const int j = 3 - i;
            reversed.span(kAtom_tag)[i] = sorted.span(kAtom_tag)[j];
            reversed.span(kAtom_type)[i] = sorted.span(kAtom_type)[j];
            reversed.span(kAtom_mass)[i] = sorted.span(kAtom_mass)[j];
            reversed.span(kAtom_charge)[i] = sorted.span(kAtom_charge)[j];
            reversed.span(kAtom_z)[i] = sorted.span(kAtom_z)[j];
        }
        const auto solve = [&](cpu::Frame& f) {
            cpu::Context ctx;
            ctx.units = units::from_style("metal");
            std::optional<cpu::md::DipoleElectrodeJoint> joint;
            if (periodic)
            {
                joint.emplace(2, std::vector<double>{0, 0, 0, 1, 1.5}, .3, 25, 1e-21);
            }
            else
            {
                joint.emplace(2.0, std::vector<double>{0, 0, 0, 1, 1.5});
                joint->set_convergence(1e-12);
            }
            joint->add_electrode(1, 0);
            joint->add_electrode(2, 1);
            joint->build({ctx, f});
            joint->launch({ctx, f, 0, 0});
            return std::vector<double>(joint->last_mu());
        };
        const auto expected = solve(sorted);
        const auto got = solve(reversed);
        ASSERT_EQ(got.size(), 12u);
        EXPECT_GT(std::fabs(expected[8]), 1e-3);
        for (std::size_t k = 0; k < got.size(); ++k)
            EXPECT_NEAR(got[k], expected[k], 1e-10) << "periodic " << periodic << ", component " << k;
    }
}

TEST(DipoleElectrodeJoint, LaunchPolarizabilityShiftsElectrodeCharge)
{
    auto f0 = toy_cell();
    auto f1 = toy_cell();

    cpu::md::DipoleElectrodeJoint j0(2.0, {0.0, 0.0, 0.0, 0.0, 0.0});
    j0.add_electrode(1, 0.0);
    j0.add_electrode(2, 1.0);
    j0.set_electroneutrality(true);
    j0.set_convergence(1e-12);

    cpu::md::DipoleElectrodeJoint j1(2.0, {0.0, 0.0, 0.0, 1.0, 1.5});
    j1.add_electrode(1, 0.0);
    j1.add_electrode(2, 1.0);
    j1.set_thole(0.39);
    j1.set_electroneutrality(true);
    j1.set_convergence(1e-12);

    cpu::Context ctx;
    j0.build({ctx, f0});
    j0.launch({ctx, f0, 0, 0});
    j1.build({ctx, f1});
    j1.launch({ctx, f1, 0, 0});

    const double q0 = j0.total_charge(1);
    const double q1 = j1.total_charge(1);
    ASSERT_GT(std::fabs(q0), 1e-12);
    const double rel = std::fabs(q1 - q0) / std::fabs(q0);
    EXPECT_GE(rel, 1e-6);
}

TEST(DipoleElectrodeJoint, BuildRejectsMissingElectrode)
{
    EXPECT_THROW(
        {
            cpu::md::DipoleElectrodeJoint j(2.0, {0.0, 1.0});
            cpu::Frame f = toy_cell();
            cpu::Context ctx;
            j.build({ctx, f});
        },
        std::runtime_error);
}

TEST(DipoleElectrodeJoint, ConstructorRejectsNegativeEta)
{
    EXPECT_THROW(cpu::md::DipoleElectrodeJoint(-1.0, {0.0}), std::invalid_argument);
}

TEST(DipoleElectrodeJoint, UpdatesOwnedChargesIsDeclared)
{
    cpu::md::DipoleElectrodeJoint c(2.0, std::vector<double>{0.0, 0.0, 1.0});
    EXPECT_TRUE(c.updates_owned_charges());
}

TEST(DipoleElectrodeJoint, LaunchProjectsPeriodicChargeAndDipoles)
{
    auto f = toy_cell();
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::md::DipoleElectrodeJoint joint(2, {0, 0, 0, 1, 1.5}, .3, 25, 1e-21);
    joint.add_electrode(1, 0);
    joint.add_electrode(2, 1);
    joint.build({ctx, f});
    joint.launch({ctx, f, 0, 0});
    // Conducting periodic scalar pin.
    EXPECT_NEAR(joint.total_charge(1), .06717861781082564, 1e-12);
    EXPECT_NEAR(joint.last_mu()[8], .0664529252837237, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fz)[2], 1.022993677574729, 1e-12);
    f.span(kAtom_charge)[3] = -.5;
    joint.launch({ctx, f, 0, 1});
    EXPECT_NEAR(joint.total_charge(0) + joint.total_charge(1), -.5, 1e-12);
    EXPECT_LE(joint.neutrality_residual(), 1e-12);
    EXPECT_LE(joint.dipole_residual(), 1e-12);
    EXPECT_LE(joint.charge_residual(), 1e-12);
}
TEST(DipoleElectrodeJoint, BuildRejectsPeriodicPolarizableElectrode)
{
    auto f = toy_cell();
    cpu::Context ctx;
    cpu::md::DipoleElectrodeJoint joint(2, {0, 1}, .3, 25, 1e-21);
    joint.add_electrode(1, 0);
    EXPECT_THROW(joint.build({ctx, f}), std::invalid_argument);
}

TEST(DipoleElectrodeJoint, SetConvergenceDerivesTheDipoleTolerance)
{
    cpu::md::DipoleElectrodeJoint joint(2.0, {0.0, 1.0});
    joint.set_convergence(1e-9);
    EXPECT_EQ(joint.dipole_tol(), 1e-9);
    joint.set_convergence(1e-9, 1e-11);
    EXPECT_EQ(joint.tol(), 1e-9);
    EXPECT_EQ(joint.dipole_tol(), 1e-11);
    EXPECT_THROW(joint.set_convergence(0.0), std::invalid_argument);
    EXPECT_THROW(joint.set_convergence(1e-9, std::nan("")), std::invalid_argument);
    EXPECT_THROW(joint.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(joint.set_thole(-0.1), std::invalid_argument);
}

TEST(DipoleElectrodeJoint, SettersRejectFiniteCellOptionsInPeriodicMode)
{
    cpu::md::DipoleElectrodeJoint joint(2, {0, 0, 0, 1, 1.5}, .3, 25, 1e-21);
    EXPECT_THROW(joint.set_electroneutrality(false), std::invalid_argument);
    EXPECT_THROW(joint.set_xy_image_range(1), std::invalid_argument);
}

TEST(DipoleElectrodeJoint, ConstructorRejectsInvalidSlabSplit)
{
    using Joint = cpu::md::DipoleElectrodeJoint;
    constexpr auto slab = Joint::Boundary::slab;
    EXPECT_THROW(Joint(1.5, {}, 0., 5., 1e-20, slab), std::invalid_argument);
    EXPECT_THROW(Joint(1.5, {}, 1.4, std::nan(""), 1e-20, slab), std::invalid_argument);
    EXPECT_THROW(Joint(1.5, {}, 1.4, 5., 1., slab), std::invalid_argument);
}

TEST(DipoleElectrodeJoint, AsNeighborConsumerRequiresHalfListOnlyForSlab)
{
    using Joint = cpu::md::DipoleElectrodeJoint;
    Joint slab(1.5, {}, 1.4, 5., 1e-20, Joint::Boundary::slab);
    ASSERT_NE(slab.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(slab.neighbor_cutoff(), 5.);
    EXPECT_EQ(slab.neighbor_list_mode(), cpu::NeighborListMode::Half);
    EXPECT_TRUE(slab.provides_force());
    EXPECT_EQ(Joint(1.5, {}, 1.4, 5., 1e-20).as_neighbor_consumer(), nullptr);
    EXPECT_EQ(Joint(1.5, {}).as_neighbor_consumer(), nullptr);
}

TEST(DipoleElectrodeJoint, LaunchResolvesSlabColumnsOnceWithStableRows)
{
    using Joint = cpu::md::DipoleElectrodeJoint;
    auto f = toy_cell();
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    Joint slab(1.5, {}, 1.4, 5., 1e-20, Joint::Boundary::slab);
    slab.add_electrode(1, 0.);
    slab.add_electrode(2, 1.);
    slab.build({ctx, f});
    slab.launch({ctx, f, 0, 0});

    // Once the electrode rows are cached, only xyz, charge, type, image, tag and fxyz are needed.
    f.begin_resolution_window(10);
    slab.launch({ctx, f, 0, 1});
    EXPECT_NO_THROW(f.end_resolution_window("joint slab"));
}

TEST(DipoleElectrodeJoint, SettersRejectFiniteCellOptionsInSlabMode)
{
    using Joint = cpu::md::DipoleElectrodeJoint;
    Joint slab(1.5, {}, 1.4, 5., 1e-20, Joint::Boundary::slab);
    EXPECT_THROW(slab.set_electroneutrality(false), std::invalid_argument);
    EXPECT_THROW(slab.set_xy_image_range(1), std::invalid_argument);
}

TEST(DipoleElectrodeJoint, BuildRequiresPeriodicSlabPlane)
{
    using Joint = cpu::md::DipoleElectrodeJoint;
    Joint slab(1.5, {}, 1.4, 5., 1e-20, Joint::Boundary::slab);
    slab.add_electrode(1, 0.);
    auto f = toy_cell();
    cpu::Context ctx;
    f.box = cpu::Box(f.box.cell(), {false, true, true});
    EXPECT_THROW(slab.build({ctx, f}), std::invalid_argument);
    f.box = cpu::Box(f.box.cell(), {true, true, false});
    EXPECT_NO_THROW(slab.build({ctx, f}));
}
