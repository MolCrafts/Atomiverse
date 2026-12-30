/// @file tests/cpu/dynamics/timestep_helpers.h
/// @brief Shared check for the timestep consumers of cpu/dynamics: the dt an
///        integrator publishes through `TimestepConsumer::set_timestep()`
///        must replace the constructor dt in `launch()`.
///
/// Each class calls `expect_consumer_uses_published_timestep()` from its own
/// test file (`test_barostat.cpp`, `test_berendsen.cpp`, `test_deform.cpp`,
/// `test_fix_move.cpp`, `test_fix_oscillating_efield.cpp`,
/// `test_nose_hoover.cpp`).
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/driver/dof.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test::dynamics
{

/// @brief `set_timestep` rejects 0 and inf, and a consumer constructed with
///        dt = 0.5 that is pushed dt = 1.0 launches in `phase` exactly like
///        one constructed with 1.0, and differently from one left at 0.5.
/// @param make  Callable `double dt -> Component` building the consumer.
/// @param phase Phase whose slot the three `launch()` calls receive.
template <typename Make>
void expect_consumer_uses_published_timestep(Make make, ATV::md::Phase phase)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 7;
        frame.span(kAtom_mass)[i] = 39.9;
        frame.span(kAtom_charge)[i] = i ? -1 : 1;
        frame.span(kAtom_x)[i] = i + 1;
        frame.span(kAtom_vx)[i] = i ? -0.01 : 0.01;
    }
    frame.meta.get(kStress).fill(10);
    cpu::Context context;
    cpu::md::KineticEnergy{}.launch({context, frame, slot_of(md::Phase::end_of_step), 3});
    auto reference_frame = frame;
    auto old_frame = frame;
    auto consumer = make(0.5);
    auto reference = make(1.0);
    auto old = make(0.5);
    SCOPED_TRACE(consumer.name());
    ASSERT_NE(consumer.as_timestep_consumer(), nullptr);
    consumer.as_timestep_consumer()->set_timestep(1.0);
    EXPECT_THROW(consumer.as_timestep_consumer()->set_timestep(0), std::invalid_argument);
    EXPECT_THROW(consumer.as_timestep_consumer()->set_timestep(std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    // Direct owner calls need the same constraint-aware DOF publication
    // that Driver performs before component build (two atoms => 3 DOF).
    cpu::publish_global_dof(context, frame, 0);
    ASSERT_EQ(context.md.n_dof_global, 3);
    consumer.build({context, frame});
    reference.build({context, reference_frame});
    old.build({context, old_frame});
    consumer.launch({context, frame, slot_of(phase), 3});
    reference.launch({context, reference_frame, slot_of(phase), 3});
    old.launch({context, old_frame, slot_of(phase), 3});
    double changed = std::abs(frame.box.volume() - old_frame.box.volume());
    EXPECT_DOUBLE_EQ(frame.box.volume(), reference_frame.box.volume());
    for (auto column : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_DOUBLE_EQ(frame.span(column)[i], reference_frame.span(column)[i]);
            changed += std::abs(frame.span(column)[i] - old_frame.span(column)[i]);
        }
    }
    for (auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_DOUBLE_EQ(frame.span(column)[i], reference_frame.span(column)[i]);
            changed += std::abs(frame.span(column)[i] - old_frame.span(column)[i]);
        }
    }
    EXPECT_GT(changed, 1e-12);
    consumer.destroy({context, frame});
    reference.destroy({context, reference_frame});
    old.destroy({context, old_frame});
}

} // namespace atv_test::dynamics
