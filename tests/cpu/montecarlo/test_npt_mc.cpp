/// @file tests/cpu/montecarlo/test_npt_mc.cpp
/// @brief Unit tests of `cpu::mc::NptMetropolis` (cpu/montecarlo/npt_mc.h),
///        the NPT `OutcomePolicy`: constructor guard, the reference energy and
///        volume seeded by `on_start`, and the deterministic branches of
///        `after_stages` driven directly with a hand-built `LoopState` — no
///        driver run.

#include <gtest/gtest.h>

#include <random>
#include <stdexcept>

#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/npt_mc.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;
using atv_test::montecarlo::PolicyHarness;

TEST(NptMetropolis, ConstructorRejectsNegativeTemperature) {
    std::mt19937_64 rng(1u);
    EXPECT_THROW((cpu::mc::NptMetropolis{-1.0, 0.0, rng}),
                 std::invalid_argument);
}

TEST(NptMetropolis, OnStartSeedsEnergyAndVolume) {
    PolicyHarness h;
    cpu::mc::NptMetropolis p{300.0, 0.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = -2.5;
    p.on_start(h.state());
    EXPECT_EQ(p.current_energy(), -2.5);
    EXPECT_DOUBLE_EQ(p.current_volume(), 20.0 * 20.0 * 20.0);
}

TEST(NptMetropolis, AfterStagesCommitsZeroPressureExpansion) {
    // dE = 0, P = 0: arg = −N·ln(V'/V) < 0 for an expansion — deterministic.
    PolicyHarness h;
    cpu::mc::NptMetropolis p{300.0, 0.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = 0.0;
    p.on_start(h.state());
    h.frame.box.scale_isotropic(1.05);
    h.stamp(Verb::Box);
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
    EXPECT_DOUBLE_EQ(p.current_volume(), h.frame.box.volume());
}

TEST(NptMetropolis, AfterStagesRejectsExpansionAgainstCrushingPressure) {
    // P·ΔV dominates: a large expansion against a huge pressure has
    // exp(-arg) ≈ 0.
    PolicyHarness h;
    cpu::mc::NptMetropolis p{300.0, /*P [eV/Å³]=*/10.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = 0.0;
    p.on_start(h.state());
    h.frame.box.scale_isotropic(1.5);
    h.stamp(Verb::Box);
    for (int k = 0; k < 100; ++k)
        EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
}

TEST(NptMetropolis, AfterStagesRejectsInsertVerb) {
    PolicyHarness h;
    cpu::mc::NptMetropolis p{300.0, 0.0, h.rng};
    p.on_start(h.state());
    h.stamp(Verb::Insert);
    EXPECT_THROW(p.after_stages(h.state()), std::runtime_error);
}
