/// @file tests/cpu/dynamics/test_fix_csvr.cpp
/// @brief Unit tests of `cpu::md::FixCSVR` (cpu/dynamics/fix_csvr.h): group /
///        COM-bias semantics of one `launch()` (LAMMPS `fix temp/csvr` +
///        `compute temp/com`), the group dof count of `build()`, and the
///        constructor and build checks. The `core/csvr.h` laws themselves
///        are tested in tests/core.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/csvr.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/dynamics/thermostat_dof_helpers.h"

using namespace ATV;
using ATV::md::TemperatureBias;

namespace {

/// Four free atoms (lj units): types 1, 1, 2, 2, masses 1, 2, 3, 4, with
/// a drift +0.7 along x on the type-2 pair.
cpu::Frame four_atoms() {
    cpu::Frame f(4);
    const double v[4][3] = {{0.3, -0.2, 0.1},
                            {-0.1, 0.4, -0.3},
                            {0.5 + 0.7, 0.1, -0.2},
                            {-0.4 + 0.7, -0.3, 0.6}};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_mass)[i] = 1.0 + i;
        f.span(kAtom_type)[i] = i < 2 ? 1 : 2;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_vx)[i] = v[i][0];
        f.span(kAtom_vy)[i] = v[i][1];
        f.span(kAtom_vz)[i] = v[i][2];
    }
    f.box = cpu::Box::cubic(100.0);
    f.meta.get(kEnergy) = -1.5;
    return f;
}

/// `by_type` must outlive the context (the context holds a view).
cpu::Context make_ctx(int n_dof_global, const std::vector<BigInt>& by_type = {},
                      bool known = true) {
    cpu::Context ctx;
    ctx.md.n_dof_global = n_dof_global;
    ctx.md.n_constraints_by_type = by_type.empty() ? nullptr : by_type.data();
    ctx.md.n_constraint_types = static_cast<int>(by_type.size());
    ctx.md.constraints_by_type_known = known;
    return ctx;
}

void launch(cpu::md::FixCSVR& th, cpu::Context& ctx, cpu::Frame& f,
            BigInt step) {
    th.launch({ctx, f, ATV::slot_of(md::Phase::end_of_step), step});
}

struct GroupSums {
    double m = 0, p[3] = {}, mvv = 0;
};

GroupSums sums(const cpu::Frame& f, int type) {
    GroupSums s;
    for (int i = 0; i < f.nlocal(); ++i) {
        if (f.span(kAtom_type)[i] != type)
            continue;
        const double m = f.span(kAtom_mass)[i];
        const double v[3] = {f.span(kAtom_vx)[i], f.span(kAtom_vy)[i],
                             f.span(kAtom_vz)[i]};
        s.m += m;
        for (int d = 0; d < 3; ++d)
            s.p[d] += m * v[d];
        s.mvv += m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    return s;
}

double peculiar_mvv(const GroupSums& s) {
    return s.mvv - (s.p[0] * s.p[0] + s.p[1] * s.p[1] + s.p[2] * s.p[2]) / s.m;
}

} // namespace

TEST(FixCSVR, LaunchRescalesWholeSystemByDrawnFactorAndBooksEnergy) {
    cpu::Frame f = four_atoms();
    cpu::Frame before = f;
    cpu::Context ctx = make_ctx(9);
    cpu::md::FixCSVR th(0.8, 5.0, 1.0, 11u);
    th.build({ctx, f});
    EXPECT_EQ(th.n_dof(), 9);
    launch(th, ctx, f, 17);

    double mvv = 0;
    for (int t : {1, 2})
        mvv += sums(before, t).mvv;
    const double ke = 0.5 * mvv;
    const auto z = ATV::md::csvr_noise(11u, 17, 9);
    const double a2 = ATV::md::csvr_alpha2(ke, 0.5 * 9 * 0.8, 9, 1.0, 5.0, z);
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(f.span(kAtom_vx)[i],
                    std::sqrt(a2) * before.span(kAtom_vx)[i], 1e-14);
    // Bookkeeping: H̃ = −ΔK and conserved = E + K_after + H̃.
    const double dk = (a2 - 1.0) * ke;
    EXPECT_NEAR(th.thermostat_energy(), -dk, 1e-14);
    EXPECT_NEAR(f.meta.get(kThermostatEnergy), -dk, 1e-14);
    EXPECT_NEAR(f.meta.get(kConserved), -1.5 + ke + dk - dk, 1e-13);
}

TEST(FixCSVR, LaunchLeavesAtomsOutsideTypeGroupAlone) {
    cpu::Frame f = four_atoms();
    cpu::Frame before = f;
    cpu::Context ctx = make_ctx(9);
    cpu::md::FixCSVR th(0.8, 5.0, 1.0, 11u, {2}, TemperatureBias::None);
    th.build({ctx, f});
    EXPECT_EQ(th.n_dof(), 3); // 3·2 − 3
    launch(th, ctx, f, 3);
    const auto z = ATV::md::csvr_noise(11u, 3, 3);
    const double ke = 0.5 * sums(before, 2).mvv;
    const double a =
        std::sqrt(ATV::md::csvr_alpha2(ke, 0.5 * 3 * 0.8, 3, 1.0, 5.0, z));
    for (int i = 0; i < 4; ++i) {
        const double expect = i < 2 ? 1.0 : a;
        EXPECT_NEAR(f.span(kAtom_vy)[i], expect * before.span(kAtom_vy)[i],
                    1e-14);
    }
}

TEST(FixCSVR, LaunchComBiasKeepsGroupMomentumAndScalesPeculiarPart) {
    cpu::Frame f = four_atoms();
    cpu::Frame before = f;
    cpu::Context ctx = make_ctx(9);
    cpu::md::FixCSVR th(0.8, 2.0, 1.0, 5u, {2}, TemperatureBias::Com);
    th.build({ctx, f});
    launch(th, ctx, f, 42);

    const GroupSums b = sums(before, 2), a = sums(f, 2);
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(a.p[d], b.p[d], 1e-14);
    const auto z = ATV::md::csvr_noise(5u, 42, 3);
    const double ke = 0.5 * peculiar_mvv(b);
    const double a2 = ATV::md::csvr_alpha2(ke, 0.5 * 3 * 0.8, 3, 1.0, 2.0, z);
    EXPECT_NEAR(peculiar_mvv(a), a2 * peculiar_mvv(b), 1e-13);
    // Type 1 untouched.
    const GroupSums o = sums(f, 1), ob = sums(before, 1);
    EXPECT_EQ(o.mvv, ob.mvv);
}

TEST(FixCSVR, BuildSubtractsConstraintsOwnedByGroupAtomsFromDof) {
    cpu::Frame f = four_atoms();
    // One constraint owned by a type-2 atom, two by type 1.
    const std::vector<BigInt> by_type = {0, 2, 1};
    cpu::Context ctx = make_ctx(9 - 3, by_type);
    cpu::md::FixCSVR group2(0.8, 5.0, 1.0, 1u, {2}, TemperatureBias::Com);
    group2.build({ctx, f});
    EXPECT_EQ(group2.n_dof(), 3 * 2 - 3 - 1);
    cpu::md::FixCSVR both(0.8, 5.0, 1.0, 1u, {1, 2}, TemperatureBias::None);
    both.build({ctx, f});
    EXPECT_EQ(both.n_dof(), ctx.md.n_dof_global);
    cpu::md::FixCSVR all(0.8, 5.0, 1.0, 1u);
    all.build({ctx, f});
    EXPECT_EQ(all.n_dof(), ctx.md.n_dof_global);
}

TEST(FixCSVR, BuildRejectsGroupItCannotCount) {
    cpu::Frame f = four_atoms();
    cpu::Context unknown = make_ctx(9, {}, false);
    cpu::md::FixCSVR th(0.8, 5.0, 1.0, 1u, {2}, TemperatureBias::None);
    EXPECT_THROW(th.build({unknown, f}), std::runtime_error);
    cpu::Context ctx = make_ctx(9);
    cpu::md::FixCSVR empty(0.8, 5.0, 1.0, 1u, {7}, TemperatureBias::None);
    EXPECT_THROW(empty.build({ctx, f}), std::runtime_error);
}

TEST(FixCSVR, ConstructorRejectsNegativeTypeOrNonPositiveTau) {
    EXPECT_THROW(
        (cpu::md::FixCSVR{0.8, 5.0, 1.0, 1u, {-1}, TemperatureBias::None}),
        std::invalid_argument);
    EXPECT_THROW((cpu::md::FixCSVR{0.8, 0.0, 1.0, 1u}), std::invalid_argument);
}

TEST(FixCSVR, LaunchUsesUpdatedConstraintDofWithoutRebuilding) {
    atv_test::dynamics::expect_launch_uses_live_dof_count(
        cpu::md::FixCSVR{300.0, 100.0, 1.0, 7u},
        cpu::md::FixCSVR{300.0, 100.0, 1.0, 7u}, md::Phase::end_of_step);
}
