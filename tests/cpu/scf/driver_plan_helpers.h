/// @file tests/cpu/scf/driver_plan_helpers.h
/// @brief Check shared by the tests of the SCF-kind driver classes
///        (test_post_hf.cpp, test_dhf.cpp, test_complex_ghf.cpp).
///
/// `CASSCF`, `CCSD`, `CC2`, `DHF` and `ComplexGHF` each build, in their own
/// constructor, a plan with exactly one named stage per slot of their phase
/// enum and one convergence criterion. The check is written once here and
/// instantiated by the test of every class.
#pragma once

#include <array>
#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/criterion.h"

namespace atv_test
{
namespace scf
{

/// @brief The plan of @p driver is an SCF-kind, full-frame plan that holds
///        one stage named `stage_names[i]` in the slot of `phases[i]`, and a
///        single lifecycle-only criterion named @p criterion_name that
///        contributes to convergence.
template <typename DriverT, typename Phase, std::size_t N>
void expect_plan_has_one_stage_per_phase(DriverT& driver, const std::array<Phase, N>& phases,
                                         const std::array<const char*, N>& stage_names, const char* criterion_name)
{
    using namespace ATV;
    const auto& plan = driver.plan();
    EXPECT_EQ(plan.kind, PhaseKind::SCF);
    EXPECT_TRUE(plan.requires_full_frame);
    ASSERT_EQ(plan.slots.size(), static_cast<std::size_t>(ATV::slot_count<Phase>()));
    for (std::size_t i = 0; i < N; ++i)
    {
        EXPECT_EQ(plan.slots[i].phase, ATV::slot_of(phases[i]));
        ASSERT_EQ(plan.slots[i].ops.size(), 1u);
        const auto* op = plan.slots[i].ops[0].component;
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->name(), stage_names[i]);
    }
    ASSERT_EQ(plan.lifecycle_only.size(), 1u);
    const auto* crit = dynamic_cast<const cpu::Criterion*>(plan.lifecycle_only[0]);
    ASSERT_NE(crit, nullptr);
    EXPECT_EQ(crit->name(), criterion_name);
    EXPECT_TRUE(crit->contributes_to_convergence());
}

} // namespace scf
} // namespace atv_test
