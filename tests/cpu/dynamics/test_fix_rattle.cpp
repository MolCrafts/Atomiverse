/// @file tests/cpu/dynamics/test_fix_rattle.cpp
/// @brief Unit tests of `cpu::md::FixRattle` (cpu/dynamics/fix_rattle.h):
///        per-cluster SHAKE position stage and RATTLE velocity stage on
///        GAFF-style X-H clusters (CH3 groups, an O-H bond), constraint
///        counting, the reaction virial of `initialize_forces()`, one
///        constrained rotor step, and the XSHAKE / VP / V forward-comm packs.
///
/// The rotor checks shared with `FixShake` and `FixLincs` live in
/// `constraint_virial_helpers.h`.
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/neighbor/pair_list.h"

#include "cpu/dynamics/constraint_virial_helpers.h"

using namespace ATV;

namespace dyn_test = atv_test::dynamics;

namespace
{

constexpr double kBox = 20.0;
constexpr double kCH = 1.09;
constexpr double kOH = 0.96;

/// Methyl A (rows 0-3), methyl B straddling the x boundary (rows 4-7),
/// hydroxyl O-H (rows 8-9). Bond type 0 = C-H, 1 = O-H.
cpu::Frame make_clusters()
{
    cpu::Frame f(10);
    const double t = kCH / std::numbers::sqrt3;
    const double xyz[10][3] = {{5.0, 5.0, 5.0},
                               {5.0 + t, 5.0 + t, 5.0 + t},
                               {5.0 + t, 5.0 - t, 5.0 - t},
                               {5.0 - t, 5.0 + t, 5.0 - t},
                               {19.8, 9.0, 9.0},
                               {19.8 + t - kBox, 9.0 + t, 9.0 + t},
                               {19.8 + t - kBox, 9.0 - t, 9.0 - t},
                               {19.8 - t, 9.0 + t, 9.0 - t},
                               {12.0, 14.0, 3.0},
                               {12.0 + kOH, 14.0, 3.0}};
    const double mass[10] = {12.011, 1.008, 1.008, 1.008, 12.011, 1.008, 1.008, 1.008, 15.999, 1.008};
    for (int i = 0; i < 10; ++i)
    {
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
        f.span(kAtom_mass)[i] = mass[i];
        f.span(kAtom_type)[i] = 0;
    }
    f.box = cpu::Box::cubic(kBox);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 10);
    for (int c : {0, 4})
    {
        for (int h = 1; h <= 3; ++h)
            f.add_bond(c, c + h, 0);
    }
    f.add_bond(8, 9, 1);
    return f;
}

double bond(const cpu::Frame& f, int i, int j, double* r = nullptr)
{
    double d[3] = {f.span(kAtom_x)[i] - f.span(kAtom_x)[j], f.span(kAtom_y)[i] - f.span(kAtom_y)[j],
                   f.span(kAtom_z)[i] - f.span(kAtom_z)[j]};
    for (double& v : d)
        v -= kBox * std::nearbyint(v / kBox);
    if (r)
    {
        for (int k = 0; k < 3; ++k)
            r[k] = d[k];
    }
    return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

const int kBonds[7][2] = {{0, 1}, {0, 2}, {0, 3}, {4, 5}, {4, 6}, {4, 7}, {8, 9}};

cpu::md::FixRattle make_rattle(double tol = 1e-10)
{
    cpu::md::FixRattle rattle(2.0, tol, 200);
    rattle.constrain_bond(0, kCH);
    rattle.constrain_bond(1, kOH);
    return rattle;
}

void drift(cpu::Frame& f)
{
    // An unconstrained step: every atom moves differently.
    for (int i = 0; i < 10; ++i)
    {
        f.span(kAtom_x)[i] += 0.013 * std::sin(1.7 * i);
        f.span(kAtom_y)[i] += 0.011 * std::cos(2.3 * i);
        f.span(kAtom_z)[i] -= 0.009 * std::sin(0.7 * i + 1.0);
    }
}

/// One atom at x = 9 Å moving at vx = 0.4 Å/fs in a 10 Å box (pack goldens:
/// LAMMPS `fix_rattle.cpp:652-678`, checkout `78a7ddf`).
cpu::Frame one_atom_box()
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 9.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_vx)[0] = 0.4;
    f.span(kAtom_vy)[0] = 0.0;
    f.span(kAtom_vz)[0] = 0.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_type)[0] = 0;
    f.box = cpu::Box::cubic(10.0);
    return f;
}

void bind_frame(cpu::md::FixRattle& rattle, cpu::Frame& frame, ATV::md::Phase phase)
{
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, ATV::slot_of(phase), 0};
    rattle.launch(lc);
}

} // namespace

TEST(FixRattle, NConstraintsCountsOneConstraintPerHeldBond)
{
    auto f = make_clusters();
    auto rattle = make_rattle();
    cpu::Context ctx;
    EXPECT_EQ(rattle.n_constraints(ctx, f), 7);
}

TEST(FixRattle, BuildRejectsSharedAtomAcrossObservers)
{
    auto f = make_clusters();
    f.add_bond(3, 8, 2);
    cpu::Context ctx;
    ctx.md.setup_only = true;
    cpu::md::FixRattle methyl(2.0);
    cpu::md::FixRattle hydroxyl(2.0);
    cpu::md::FixRattle bridge(2.0);
    methyl.constrain_bond(0, kCH);
    hydroxyl.constrain_bond(1, kOH);
    bridge.constrain_bond(2, bond(f, 3, 8));
    methyl.build({ctx, f});
    hydroxyl.build({ctx, f});
    EXPECT_THROW(bridge.build({ctx, f}), std::invalid_argument);
}

TEST(FixRattle, BuildPreservesIncomingVelocityForFirstDrift)
{
    auto f = make_clusters();
    auto rattle = make_rattle();
    cpu::Context ctx;
    f.span(kAtom_vx)[9] = 0.1;
    rattle.build({ctx, f});
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[8], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[9], 0.1);
}

TEST(FixRattle, BuildProjectsInitialStateWithoutDriftImpulse)
{
    auto f = make_clusters();
    auto rattle = make_rattle(1e-12);
    cpu::Context ctx;
    ctx.md.setup_only = true;
    f.span(kAtom_x)[9] += 0.002;
    f.span(kAtom_vx)[9] = 0.1;
    f.span(kAtom_vy)[9] = -0.3;
    rattle.build({ctx, f});
    const double share = 1.008 / (15.999 + 1.008);
    EXPECT_NEAR(f.span(kAtom_x)[8], 12.0 + share * 0.002, 1e-12);
    EXPECT_NEAR(bond(f, 8, 9), kOH, 1e-12);
    for (int i : {8, 9})
        EXPECT_NEAR(f.span(kAtom_vx)[i], share * 0.1, 1e-12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vy)[9], -0.3);
}

TEST(FixRattle, LaunchFinalIntegrateRejectsNonfiniteResidual)
{
    // One invalid methyl arm among satisfied rows, then the isolated O-H row.
    for (int atom : {1, 2, 3, 9})
    {
        auto f = make_clusters();
        auto rattle = make_rattle();
        cpu::Context ctx;
        rattle.build({ctx, f});
        f.span(kAtom_vx)[atom] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(rattle.launch({ctx, f, slot_of(md::Phase::final_integrate), 0}), std::runtime_error);
    }
}

TEST(FixRattle, LaunchFinalIntegrateSolvesSharedEndpointInOneCorrection)
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(kBox);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_mass)[i] = i + 1;
        f.span(kAtom_x)[i] = i + 1;
    }
    f.rebuild_tag_index(0, 3);
    f.add_bond(0, 1, 0);
    f.add_bond(1, 2, 0);
    cpu::Context ctx;
    cpu::md::FixRattle fix(1., 1e-12, 2);
    fix.constrain_bond(0, 1.);
    fix.build({ctx, f});
    f.span(kAtom_vx)[2] = 1;
    fix.launch({ctx, f, slot_of(md::Phase::final_integrate), 0});
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(f.span(kAtom_vx)[i], 0.5, 1e-12);
    EXPECT_EQ(fix.last_velocity_iters(), 1);
}

TEST(FixRattle, LaunchFinalIntegrateProjectsShuffledPeriodicPath)
{
    constexpr int n = 601;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(512.);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_mass)[i] = 1 + i % 3;
        f.span(kAtom_x)[i] = std::fmod(500. + 0.8 * i, 512.);
        f.span(kAtom_y)[i] = 0.6 * (i % 2);
        f.span(kAtom_vx)[i] = 0.125;
    }
    f.rebuild_tag_index(0, n);
    // Permute all 600 edges and reverse alternate endpoint pairs.
    for (int k = 0; k < n - 1; ++k)
    {
        const int i = 37 * k % (n - 1);
        f.add_bond(i + k % 2, i + 1 - k % 2, 0);
    }
    cpu::Context ctx;
    cpu::md::FixRattle fix(1., 1e-12, 2);
    fix.constrain_bond(0, 1.);
    fix.build({ctx, f});
    // Add M^-1 J^T lambda to a rigid translation.
    for (int i = 0; i < n - 1; ++i)
    {
        const double lambda = 0.01 * (1 + i % 5);
        for (int j : {i, i + 1})
        {
            const double g = (j == i ? -lambda : lambda) / f.span(kAtom_mass)[j];
            f.span(kAtom_vx)[j] += 0.8 * g;
            f.span(kAtom_vy)[j] += (i % 2 ? -0.6 : 0.6) * g;
        }
    }
    fix.launch({ctx, f, slot_of(md::Phase::final_integrate), 0});
    EXPECT_EQ(fix.last_velocity_iters(), 1);
    double px = 0;
    double py = 0;
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_vx)[i], 0.125, 1e-12);
        EXPECT_NEAR(f.span(kAtom_vy)[i], 0., 1e-12);
        px += f.span(kAtom_mass)[i] * (f.span(kAtom_vx)[i] - 0.125);
        py += f.span(kAtom_mass)[i] * f.span(kAtom_vy)[i];
    }
    EXPECT_NEAR(px, 0., 1e-12);
    EXPECT_NEAR(py, 0., 1e-12);
}

TEST(FixRattle, LaunchFinalIntegrateRejectsCollapsedPathBeforeImpulse)
{
    cpu::Frame f(5);
    f.box = cpu::Box::cubic(kBox);
    for (int i = 0; i < 5; ++i)
    {
        f.span(kAtom_mass)[i] = 1.;
        f.span(kAtom_x)[i] = i;
    }
    f.rebuild_tag_index(0, 5);
    for (int i = 0; i < 4; ++i)
        f.add_bond(i, i + 1, 0);
    cpu::Context ctx;
    cpu::md::FixRattle fix(1., 1e-12, 2);
    fix.constrain_bond(0, 1.);
    fix.build({ctx, f});
    f.span(kAtom_vx)[0] = 1.;
    f.span(kAtom_x)[3] = 2.;
    EXPECT_THROW(fix.launch({ctx, f, slot_of(md::Phase::final_integrate), 0}), std::runtime_error);
    EXPECT_EQ(f.span(kAtom_vx)[0], 1.);
}

TEST(FixRattle, LaunchPostIntegrateRestoresEveryClusterAcrossBoundary)
{
    auto f = make_clusters();
    auto rattle = make_rattle();
    cpu::Context ctx;
    rattle.build({ctx, f});
    rattle.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    drift(f);
    EXPECT_GT(std::abs(bond(f, 4, 5) - kCH), 1e-3);
    rattle.launch({ctx, f, slot_of(md::Phase::post_integrate), 0});
    for (const auto& b : kBonds)
    {
        const double d = b[1] == 9 ? kOH : kCH;
        // Relative tolerance on |r|^2/d^2 - 1 => |r| within ~tol/2 relative.
        EXPECT_NEAR(bond(f, b[0], b[1]), d, 1e-9) << b[0] << "-" << b[1];
    }
    EXPECT_GE(rattle.last_position_iters(), 1);
}

TEST(FixRattle, LaunchPostIntegrateLeavesSatisfiedStarArmsStationary)
{
    auto f = make_clusters();
    auto rattle = make_rattle(1e-4);
    cpu::Context ctx;
    rattle.build({ctx, f});
    rattle.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    // Correcting the stretched first arm moves the heavy center by less
    // than the tolerance on either other arm. Neither needs an impulse.
    f.span(kAtom_x)[1] += 0.001;
    rattle.launch({ctx, f, slot_of(md::Phase::post_integrate), 0});
    EXPECT_NE(f.span(kAtom_vx)[1], 0.0);
    for (int i : {2, 3})
    {
        EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[i], 0.0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_vy)[i], 0.0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_vz)[i], 0.0);
        EXPECT_LE(std::abs(std::pow(bond(f, 0, i) / kCH, 2) - 1), 1e-4);
    }
}

TEST(FixRattle, LaunchUpdatesImageAndRequestsNewGhostsOnCrossing)
{
    auto f = make_clusters();
    auto rattle = make_rattle();
    cpu::Context ctx;
    cpu::PairList pairs;
    ctx.md.pair_list = &pairs;
    rattle.build({ctx, f});
    rattle.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    for (int i : {4, 5, 6, 7})
        f.span(kAtom_x)[i] += 0.3;
    rattle.launch({ctx, f, slot_of(md::Phase::post_integrate), 0});
    EXPECT_NEAR(f.span(kAtom_x)[4], 0.1, 1e-13);
    EXPECT_EQ(f.span(kAtom_image)[12], 1);
    EXPECT_TRUE(ctx.md.reneighbor_requested);
}

TEST(FixRattle, LaunchPostIntegrateConservesMomentum)
{
    auto f = make_clusters();
    auto rattle = make_rattle();
    cpu::Context ctx;
    rattle.build({ctx, f});
    rattle.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    drift(f);
    rattle.launch({ctx, f, slot_of(md::Phase::post_integrate), 0});
    double p[3] = {0, 0, 0};
    for (int i = 0; i < 10; ++i)
    {
        const double m = f.span(kAtom_mass)[i];
        p[0] += m * f.span(kAtom_vx)[i];
        p[1] += m * f.span(kAtom_vy)[i];
        p[2] += m * f.span(kAtom_vz)[i];
    }
    for (double v : p)
        EXPECT_NEAR(v, 0.0, 1e-12);
}

TEST(FixRattle, LaunchFinalIntegrateRemovesBondVelocityComponents)
{
    auto f = make_clusters();
    auto rattle = make_rattle();
    cpu::Context ctx;
    rattle.build({ctx, f});
    for (int i = 0; i < 10; ++i)
    {
        f.span(kAtom_vx)[i] = 0.01 * std::cos(3.1 * i);
        f.span(kAtom_vy)[i] = -0.02 * std::sin(1.3 * i);
        f.span(kAtom_vz)[i] = 0.015 * std::cos(0.4 * i);
    }
    rattle.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    rattle.launch({ctx, f, slot_of(md::Phase::final_integrate), 0});
    // Both three-bond methyl groups, including the wrapped one.
    EXPECT_EQ(rattle.last_velocity_iters(), 1);
    for (const auto& b : kBonds)
    {
        double r[3];
        bond(f, b[0], b[1], r);
        const double rv = r[0] * (f.span(kAtom_vx)[b[0]] - f.span(kAtom_vx)[b[1]]) +
                          r[1] * (f.span(kAtom_vy)[b[0]] - f.span(kAtom_vy)[b[1]]) +
                          r[2] * (f.span(kAtom_vz)[b[0]] - f.span(kAtom_vz)[b[1]]);
        EXPECT_NEAR(rv, 0.0, 1e-10) << b[0] << "-" << b[1];
    }
}

TEST(FixRattle, LaunchThrowsOnNonConvergence)
{
    auto f = make_clusters();
    cpu::md::FixRattle rattle(2.0, 1e-12, 1);
    rattle.constrain_bond(0, kCH);
    cpu::Context ctx;
    rattle.build({ctx, f});
    rattle.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    drift(f);
    EXPECT_THROW(rattle.launch({ctx, f, slot_of(md::Phase::post_integrate), 0}), std::runtime_error);
}

TEST(FixRattle, CountConstraintsByTypeAttributesToOwnerRowType)
{
    // Methyls typed 3, the hydroxyl O 5 and H 6: the C-H bonds live on the
    // carbons, the O-H bond on the oxygen (the smaller tag owns a bond).
    auto f = make_clusters();
    for (int i = 0; i < 8; ++i)
        f.span(kAtom_type)[i] = 3;
    f.span(kAtom_type)[8] = 5;
    f.span(kAtom_type)[9] = 6;
    auto rattle = make_rattle();
    cpu::Context ctx;
    std::vector<BigInt> by_type;
    rattle.count_constraints_by_type(ctx, f, by_type);
    // Grown only as far as the highest owning type: the hydrogen type 6
    // owns nothing.
    ASSERT_EQ(by_type.size(), 6u);
    EXPECT_EQ(by_type[3], 6);
    EXPECT_EQ(by_type[5], 1);
}

TEST(FixRattle, NameIsRattle)
{
    cpu::md::FixRattle rattle(1);
    EXPECT_EQ(rattle.name(), "rattle");
}

TEST(FixRattle, DefaultBindingsHasFourBindings)
{
    cpu::md::FixRattle rattle(1);
    EXPECT_EQ(rattle.default_bindings().size(), 4u);
}

TEST(FixRattle, InitializeForcesWritesReactionVirialInEveryUnitStyle)
{
    for (const char* u : {"lj", "real", "metal"})
        dyn_test::expect_initial_reaction_virial<cpu::md::FixRattle>(u);
}

TEST(FixRattle, InitializeForcesReactionCancelsPhysicalBondForce)
{
    auto f = dyn_test::rotor(0.0);
    const ColKey<AccReal> force[3] = {kAtom_fx, kAtom_fy, kAtom_fz};
    const double r[3] = {1.0 / 3, 2.0 / 3, 2.0 / 3};
    for (int d = 0; d < 3; ++d)
    {
        f.span(force[d])[0] = 1.3 * r[d];
        f.span(force[d])[1] = -1.3 * r[d];
    }
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::md::FixRattle fix(1.0);
    fix.constrain_bond(0, 1);
    fix.build({ctx, f});
    fix.initialize_forces({ctx, f, slot_of(md::Phase::post_force), 0});
    const auto& w = f.meta.get(kStress);
    EXPECT_NEAR(w[0] + w[1] + w[2], -1.3, 1e-11);
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_DOUBLE_EQ(f.span(force[d])[0], 1.3 * r[d]);
        EXPECT_DOUBLE_EQ(f.span(force[d])[1], -1.3 * r[d]);
    }
}

TEST(FixRattle, LaunchHoldsRigidRotorWithZeroMolecularPressure)
{
    dyn_test::expect_rigid_rotor_molecular_pressure<cpu::md::FixRattle>();
}

TEST(FixRattle, PackForwardCommXshakeAppliesBoxPbc)
{
    cpu::md::FixRattle rattle{1.0};
    cpu::Frame frame = one_atom_box();
    bind_frame(rattle, frame, ATV::md::Phase::post_integrate);
    rattle.set_comm_mode(cpu::md::FixRattle::CommMode::XSHAKE);
    int list[] = {0};
    int pbc[] = {1, 0, 0};
    double buf[3] = {};
    EXPECT_EQ(rattle.comm_forward(), 3);
    EXPECT_EQ(rattle.pack_forward_comm(1, list, buf, 1, pbc), 3);
    EXPECT_DOUBLE_EQ(buf[0], 19.0);
    EXPECT_DOUBLE_EQ(buf[1], 0.0);
    EXPECT_DOUBLE_EQ(buf[2], 0.0);
}

TEST(FixRattle, PackForwardCommVpIgnoresPbc)
{
    cpu::md::FixRattle rattle{1.0};
    cpu::Frame frame = one_atom_box();
    bind_frame(rattle, frame, ATV::md::Phase::final_integrate);
    rattle.set_comm_mode(cpu::md::FixRattle::CommMode::VP);
    int list[] = {0};
    int pbc[] = {1, 0, 0};
    double buf[3] = {};
    EXPECT_EQ(rattle.pack_forward_comm(1, list, buf, 1, pbc), 3);
    EXPECT_DOUBLE_EQ(buf[0], 0.4);
    EXPECT_DOUBLE_EQ(buf[1], 0.0);
    EXPECT_DOUBLE_EQ(buf[2], 0.0);
}

TEST(FixRattle, PackForwardCommVIgnoresPbc)
{
    cpu::md::FixRattle rattle{1.0};
    cpu::Frame frame = one_atom_box();
    bind_frame(rattle, frame, ATV::md::Phase::final_integrate);
    rattle.set_comm_mode(cpu::md::FixRattle::CommMode::V);
    int list[] = {0};
    int pbc[] = {1, 0, 0};
    double buf[3] = {};
    EXPECT_EQ(rattle.pack_forward_comm(1, list, buf, 1, pbc), 3);
    EXPECT_DOUBLE_EQ(buf[0], 0.4);
}

TEST(FixRattle, AsConstraintReturnsProvider)
{
    cpu::md::FixRattle r{1.0};
    r.constrain_bond(0, 0.9572);
    EXPECT_NE(r.as_constraint(), nullptr);
}
