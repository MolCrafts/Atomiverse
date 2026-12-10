/// @file tests/cpu/dynamics/thermostat_dof_helpers.h
/// @brief Shared check for the velocity-updating thermostats and barostats
///        of cpu/dynamics: a component built at one degree-of-freedom count
///        must read the live `ctx.md.n_dof_global` at `launch()` time, i.e.
///        behave exactly like a twin built at the updated count.
///
/// Each class calls `expect_launch_uses_live_dof_count()` from its own test
/// file (`test_fix_csvr.cpp`, `test_nose_hoover.cpp`, ...).
#pragma once

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test::dynamics {

/// Two free particles moving along +x with speed `v`; N_f is set explicitly so
/// the scaling factor can be predicted in closed form.
inline ATV::cpu::Frame two_movers(double mass, double v) {
    using namespace ATV;
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = mass;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_vx)[i] = v;
        f.span(kAtom_vy)[i] = 0;
        f.span(kAtom_vz)[i] = 0;
    }
    f.box = cpu::Box::cubic(100.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// A context whose global degree-of-freedom count is `n_dof`.
inline ATV::cpu::Context make_ctx(int n_dof) {
    ATV::cpu::Context ctx;
    ctx.md.n_dof_global = n_dof;
    return ctx;
}

/// @brief `live` is built at 6 dof, then the count drops to 5 (a constraint
///        appeared); `fresh` is built at 5. One `launch()` in `phase` must
///        give both the same velocities.
template <class Component>
void expect_launch_uses_live_dof_count(Component live, Component fresh,
                                       ATV::md::Phase phase) {
    using namespace ATV;
    SCOPED_TRACE(live.name());
    auto a = two_movers(1.0, 0.01);
    auto b = two_movers(1.0, 0.01);
    auto ctx = make_ctx(6);
    live.build({ctx, a});
    ctx.md.n_dof_global = 5;
    fresh.build({ctx, b});
    live.launch({ctx, a, ATV::slot_of(phase), 0});
    fresh.launch({ctx, b, ATV::slot_of(phase), 0});
    for (int i = 0; i < 2; ++i)
        EXPECT_DOUBLE_EQ(a.span(kAtom_vx)[i], b.span(kAtom_vx)[i]);
}

} // namespace atv_test::dynamics
