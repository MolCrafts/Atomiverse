/// @file tests/cpu/longrange/test_ewald.cpp
/// @brief Unit tests of the direct reciprocal-space Ewald solver
///        `cpu::KSpaceEwald` (cpu/longrange/ewald.h), evaluated together with
///        its real-space half `CoulLong` on small boxes, plus its quasi-2D
///        slab mode (Yeh–Berkowitz / LAMMPS `kspace_modify slab`).
///
/// None of the checks needs an external reference: the Madelung constant of
/// rock salt, α-independence of the total energy (the defining property of
/// the method) and F = −∇E.

#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/ewald_columns.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"

#include "cpu/longrange/kspace_test_helpers.h"
#include "cpu/longrange/periodic_rocksalt.h"

using namespace ATV;
using ATV::test::build_dense_halflist;
using ATV::test::electrostatic_energy;
using ATV::test::PeriodicRockSalt;

namespace lr_test = atv_test::longrange;

namespace
{

// Parallel-plate toy: 4×(+1) at z=5, 4×(−1) at z=15; box 12×12×20.
cpu::Frame make_plate_slab()
{
    cpu::Frame frame(8);
    const double xy[4][2] = {{3, 3}, {9, 3}, {3, 9}, {9, 9}};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_x)[i] = xy[i][0];
        frame.span(kAtom_y)[i] = xy[i][1];
        frame.span(kAtom_z)[i] = 5.0;
        frame.span(kAtom_charge)[i] = 1.0;
        frame.span(kAtom_mass)[i] = 1.0;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_x)[i + 4] = xy[i][0];
        frame.span(kAtom_y)[i + 4] = xy[i][1];
        frame.span(kAtom_z)[i + 4] = 15.0;
        frame.span(kAtom_charge)[i + 4] = -1.0;
        frame.span(kAtom_mass)[i + 4] = 1.0;
        frame.span(kAtom_type)[i + 4] = 1;
        frame.span(kAtom_tag)[i + 4] = i + 5;
    }
    frame.box = cpu::Box(cpu::Box::orthorhombic(12.0, 12.0, 20.0).cell(), {true, true, false});
    return frame;
}

/// CoulLong + KSpaceEwald with the given slab factor on the dense list.
double slab_energy(cpu::Frame& f, const cpu::PairList& pairs, double alpha, double cutoff, double accuracy,
                   std::optional<double> slab_factor)
{
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::KSpaceEwald recip(alpha, accuracy);
    recip.set_slab_factor(slab_factor);
    return electrostatic_energy(f, ctx, alpha, cutoff, std::move(recip));
}

} // namespace

// ── launch: 3D ───────────────────────────────────────────────────────────

/// The Ewald energy of a rock-salt (NaCl) lattice under PBC equals
/// −½·N·M·k_C/d with M = 1.747565.
TEST(KSpaceEwald, LaunchReproducesNaClMadelungEnergy)
{
    const double d = 2.82; // nearest-neighbor spacing [Å]
    const int n = 4;       // 64 ions; images across the boundary are explicit rows
    const double cutoff = 1.9 * d;
    PeriodicRockSalt rs(d, n, cutoff);

    const double alpha = 5.0 / cutoff; // erfc(α·cutoff) ≈ 1e-12
    const double e = electrostatic_energy(rs.frame, rs.context, alpha, cutoff, cpu::KSpaceEwald(alpha, 1e-7));

    const double e_expected = lr_test::nacl_madelung_energy(d, n);
    EXPECT_NEAR(e / e_expected, 1.0, 1e-4) << "E=" << e << "  expected=" << e_expected;
}

TEST(KSpaceEwald, LaunchTotalEnergyIsIndependentOfAlpha)
{
    const double d = 2.82;
    const int n = 4;
    const double cutoff = 1.9 * d;
    PeriodicRockSalt rs(d, n, cutoff);

    const double e1 =
        electrostatic_energy(rs.frame, rs.context, 4.0 / cutoff, cutoff, cpu::KSpaceEwald(4.0 / cutoff, 1e-8));
    const double e2 =
        electrostatic_energy(rs.frame, rs.context, 6.0 / cutoff, cutoff, cpu::KSpaceEwald(6.0 / cutoff, 1e-8));
    EXPECT_NEAR(e1, e2, 1e-3) << "e1=" << e1 << " e2=" << e2;
}

TEST(KSpaceEwald, LaunchHonoursForceAndStressRequestsIndependently)
{
    lr_test::expect_force_and_stress_requests_independent(cpu::KSpaceEwald{0.5, 1e-9});
}

TEST(KSpaceEwald, BuildLeavesSiteColumnsAbsentByDefault)
{
    cpu::Context runtime;
    auto frame = make_plate_slab();
    frame.box = cpu::Box(frame.box.cell(), {true, true, true});
    cpu::KSpaceEwald solver(.3);
    EXPECT_FALSE(solver.per_atom());
    solver.build({runtime, frame});
    for (const auto& key : cpu::kAtomEwald)
        EXPECT_FALSE(frame.has(key.block, key.key));
}

TEST(KSpaceEwald, BuildRejectsIncompatibleSiteColumn)
{
    cpu::Context runtime;
    auto frame = make_plate_slab();
    frame.box = cpu::Box(frame.box.cell(), {true, true, true});
    auto spec = cpu::kEwaldColumn;
    spec.cols = 2;
    frame.block("atoms").insert(cpu::kAtomEwald.front().key, spec);
    cpu::KSpaceEwald solver(.3, 1e-6, true);
    EXPECT_THROW(solver.build({runtime, frame}), std::invalid_argument);
}

TEST(KSpaceEwald, SetSlabFactorRejectsSiteOutput)
{
    cpu::KSpaceEwald solver(.3, 1e-6, true);
    EXPECT_THROW(solver.set_slab_factor(3.), std::invalid_argument);
}

TEST(KSpaceEwald, LaunchOverwritesSitesWithOnlySelfAndBackgroundWhenNoModesFit)
{
    cpu::Context runtime;
    cpu::Frame frame(1);
    frame.box = cpu::Box::orthorhombic(1., 1., 1.);
    frame.span(kAtom_charge)[0] = 2.;
    frame.span(kAtom_fx)[0] = 7.;
    frame.meta.get(kStress).fill(11.);
    cpu::KSpaceEwald solver(.5, .25, true);
    ASSERT_TRUE(solver.per_atom());
    solver.build({runtime, frame});
    for (const auto& key : cpu::kAtomEwald)
        frame.span(key)[0] = 19.;
    solver.launch({runtime, frame, 0, 0, false, false});
    // q=Q=2, V=1, alpha=1/2 and Coulomb constant 1 in reduced units.
    EXPECT_NEAR(frame.span(cpu::kAtomEwald[0])[0], -2 / std::sqrt(units::pi) - 8 * units::pi, 1e-12);
    for (int d = 1; d <= 6; ++d)
        EXPECT_DOUBLE_EQ(frame.span(cpu::kAtomEwald[d])[0], 0.);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7.);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 11.);
}

TEST(KSpaceEwald, LaunchKeepsRequestsIndependentWithSiteOutput)
{
    lr_test::expect_force_and_stress_requests_independent(cpu::KSpaceEwald{.5, 1e-9, true});
}

// ── launch: slab ─────────────────────────────────────────────────────────

/// The pure 3D path (no slab factor) gives a finite nonzero energy, and the
/// quasi-2D correction moves the energy of a system with nonzero Mz.
TEST(KSpaceEwald, LaunchWithSlabFactorShiftsEnergyOfPolarSlab)
{
    auto frame = make_plate_slab();
    cpu::PairList pairs;
    build_dense_halflist(frame, pairs);
    const double cutoff = 5.9;
    const double alpha = 0.5;
    frame.box = cpu::Box(frame.box.cell(), {true, true, true});
    const double e3d = slab_energy(frame, pairs, alpha, cutoff, 1e-6, std::nullopt);
    EXPECT_TRUE(std::isfinite(e3d));
    EXPECT_NE(e3d, 0.0);
    frame.box = cpu::Box(frame.box.cell(), {true, true, false});
    const double eslab = slab_energy(frame, pairs, alpha, cutoff, 1e-6, /*slab_factor=*/3.0);
    EXPECT_GT(std::fabs(eslab - e3d), 1.0);
    EXPECT_TRUE(std::isfinite(eslab));
}

TEST(KSpaceEwald, LaunchSlabForcesMatchFiniteDifferenceEnergy)
{
    auto frame = make_plate_slab();
    // Break xy symmetry slightly so Fx/Fy are not all zero by construction.
    frame.span(kAtom_x)[0] = 3.1;
    frame.span(kAtom_y)[1] = 3.2;
    cpu::PairList pairs;
    build_dense_halflist(frame, pairs);
    const double cutoff = 5.9;
    const double alpha = 0.5;
    const double acc = 1e-8;
    const double slab = 3.0;
    const double h = 1e-5;

    auto force_comp = [&](int a, int axis) {
        slab_energy(frame, pairs, alpha, cutoff, acc, slab);
        return axis == 0 ? frame.span(kAtom_fx)[a] : axis == 1 ? frame.span(kAtom_fy)[a] : frame.span(kAtom_fz)[a];
    };
    auto energy_at = [&](int a, int axis, double delta) {
        auto pos = axis == 0 ? frame.span(kAtom_x) : axis == 1 ? frame.span(kAtom_y) : frame.span(kAtom_z);
        const double orig = pos[a];
        pos[a] = orig + delta;
        const double e = slab_energy(frame, pairs, alpha, cutoff, acc, slab);
        pos[a] = orig;
        return e;
    };

    for (int a = 0; a < 8; ++a)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            const double f_a = force_comp(a, axis);
            const double grad = (energy_at(a, axis, h) - energy_at(a, axis, -h)) / (2 * h);
            EXPECT_NEAR(f_a, -grad, 5.0e-4) << "atom " << a << " axis " << axis;
        }
    }
}

// ── build ────────────────────────────────────────────────────────────────

TEST(KSpaceEwald, BuildAllowsOnlyOpenZInSlabMode)
{
    cpu::KSpaceEwald e(0.5, 1e-5);
    e.set_slab_factor(3.0);
    auto frame = make_plate_slab();
    cpu::Context ctx;
    cpu::BuildContext bctx{ctx, frame};
    frame.box = cpu::Box(frame.box.cell(), {true, true, true});
    EXPECT_THROW(e.build(bctx), std::invalid_argument);
    frame.box = cpu::Box(frame.box.cell(), {false, true, false});
    EXPECT_THROW(e.build(bctx), std::invalid_argument);
    frame.box = cpu::Box(frame.box.cell(), {true, false, false});
    EXPECT_THROW(e.build(bctx), std::invalid_argument);
    frame.box = cpu::Box(frame.box.cell(), {true, true, false});
    EXPECT_NO_THROW(e.build(bctx));
    e.set_slab_factor(std::nullopt);
    EXPECT_THROW(e.build(bctx), std::invalid_argument);
    frame.box = cpu::Box(frame.box.cell(), {true, true, true});
    EXPECT_NO_THROW(e.build(bctx));
}

TEST(KSpaceEwald, SetSlabFactorRejectsFactorsThatAddNoVacuum)
{
    cpu::KSpaceEwald e(0.5, 1e-5);
    for (const double bad : {-1.0, 0.0, 0.5, 1.0, std::nan(""), HUGE_VAL})
        EXPECT_THROW(e.set_slab_factor(bad), std::invalid_argument);
    EXPECT_FALSE(e.slab_factor().has_value());
}

// ── as_long_range_participant ────────────────────────────────────────────

/// The reciprocal half of the long-range pair, at its own alpha: what the
/// driver's long-range contract check pairs with CoulLong.
TEST(KSpaceEwald, AsLongRangeParticipantDeclaresReciprocalRoleAndAlpha)
{
    cpu::KSpaceEwald ewald(0.3, 1e-5);
    const auto* lr = ewald.as_long_range_participant();
    ASSERT_NE(lr, nullptr);
    EXPECT_EQ(lr->long_range_contract().role, cpu::LongRangeRole::ReciprocalSpace);
    EXPECT_DOUBLE_EQ(lr->long_range_contract().alpha, 0.3);
}

TEST(KSpaceEwald, ProfileCategoryIsKspace)
{
    EXPECT_EQ(cpu::KSpaceEwald(0.3, 1e-7).profile_category(), ProfileCategory::kspace);
}
