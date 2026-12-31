// SPDX-License-Identifier: GPL-2.0-only
/// @file test_respa.cpp
/// @brief `ATV::md::Respa` against LAMMPS `Respa::Respa`, `Respa::init`
///        and `Respa::reset_dt` (src/respa.cpp).

#include <gtest/gtest.h>

#include <stdexcept>
#include <tuple>
#include <vector>

#include "atomiverse/core/respa.h"

namespace
{

using ATV::md::Respa;
using T = ATV::md::RespaTerm;

TEST(Respa, ConstructorPutsBondedTermsInnermostAndPairOutermost)
{
    // run_style respa 3 2 2: no keywords.
    const Respa r({2, 2});
    EXPECT_EQ(r.levels(), 3);
    EXPECT_EQ(r.outermost(), 2);
    EXPECT_EQ(r.level(T::bond), 0);
    EXPECT_EQ(r.level(T::angle), 0);
    EXPECT_EQ(r.level(T::dihedral), 0);
    EXPECT_EQ(r.level(T::improper), 0);
    EXPECT_EQ(r.level(T::pair), 2);
    EXPECT_EQ(r.level(T::kspace), 2);
}

TEST(Respa, SetLevelMakesUnsetTermsFollowTheTermBefore)
{
    // run_style respa 3 2 2 angle 2: dihedral and improper follow angle.
    Respa r({2, 2});
    r.set_level(T::angle, 2);
    EXPECT_EQ(r.level(T::bond), 0);
    EXPECT_EQ(r.level(T::angle), 1);
    EXPECT_EQ(r.level(T::dihedral), 1);
    EXPECT_EQ(r.level(T::improper), 1);
    EXPECT_EQ(r.level(T::pair), 2);
    r.set_level(T::pair, 2);
    EXPECT_EQ(r.level(T::kspace), 1);
    EXPECT_NO_THROW(r.check());
}

TEST(Respa, SetLevelPlacesConstantBiasesIndependently)
{
    Respa r({2, 3});
    r.set_level(T::pair, 1);
    EXPECT_EQ(r.level(T::kspace), 0);
    EXPECT_EQ(r.level(T::efield), 2);
    EXPECT_EQ(r.level(T::addforce), 2);
    r.set_level(T::efield, 2);
    EXPECT_EQ(r.level(T::addforce), 2);
    r.set_level(T::addforce, 1);
    r.set_level(T::kspace, 3);
    EXPECT_NO_THROW(r.check());
    EXPECT_EQ(r.level(T::efield), 1);
    EXPECT_EQ(r.level(T::addforce), 0);
    r.set_level(T::pair, 3);
    r.set_level(T::kspace, 2);
    EXPECT_THROW(r.check(), std::invalid_argument);
}

TEST(Respa, StepDividesTheRunStep)
{
    // run_style respa 3 2 4 with timestep 2.0: 2.0, 1.0, 0.25.
    const Respa r({4, 2});
    EXPECT_EQ(r.loop(0), 4);
    EXPECT_EQ(r.loop(1), 2);
    EXPECT_EQ(r.loop(2), 1);
    EXPECT_DOUBLE_EQ(r.step(2, 2.0), 2.0);
    EXPECT_DOUBLE_EQ(r.step(1, 2.0), 1.0);
    EXPECT_DOUBLE_EQ(r.step(0, 2.0), 0.25);
}

TEST(Respa, CheckRejectsDecreasingLevelsFromBondToKspace)
{
    Respa r({4});
    r.set_level(T::bond, 2);
    r.set_level(T::pair, 1);
    EXPECT_THROW(r.check(), std::invalid_argument);
    // The keywords may come in any order: checked only as a whole.
    Respa ok({4});
    ok.set_level(T::pair, 2);
    ok.set_level(T::bond, 1);
    EXPECT_NO_THROW(ok.check());
}

TEST(Respa, StepEventsFollowLammpsRecurse)
{
    // run_style respa 2 2: Respa::run -> recurse(1) -> recurse(0) twice.
    using K = ATV::md::RespaEvent::Kind;
    const std::vector<std::tuple<K, int, int>> want{
        {K::load, 1, 0},      {K::integrate, 1, 0}, {K::neighbor, 1, 0}, {K::load, 0, 0},
        {K::integrate, 0, 0}, {K::refresh, 0, 0},   {K::force, 0, 0},    {K::final, 0, 0},
        {K::integrate, 0, 1}, {K::refresh, 0, 1},   {K::force, 0, 1},    {K::final, 0, 1},
        {K::store, 0, 0},     {K::force, 1, 0},     {K::final, 1, 0},    {K::store, 1, 0}};
    const auto events = Respa({2}).step_events();
    ASSERT_EQ(events.size(), want.size());
    for (std::size_t k = 0; k < want.size(); ++k)
    {
        EXPECT_EQ(events[k].kind, std::get<0>(want[k])) << k;
        EXPECT_EQ(events[k].level, std::get<1>(want[k])) << k;
        EXPECT_EQ(events[k].iloop, std::get<2>(want[k])) << k;
    }
}

TEST(Respa, StepEventsReachTheInnermostLevelLoopProductTimes)
{
    // run_style respa 3 2 3: 2 * 3 = 6 innermost passes per step.
    using K = ATV::md::RespaEvent::Kind;
    int inner = 0;
    int middle = 0;
    int neighbor = 0;
    for (const auto& e : Respa({3, 2}).step_events())
    {
        inner += static_cast<int>(e.kind == K::integrate && e.level == 0);
        middle += static_cast<int>(e.kind == K::integrate && e.level == 1);
        neighbor += static_cast<int>(e.kind == K::neighbor);
    }
    EXPECT_EQ(inner, 6);
    EXPECT_EQ(middle, 2);
    EXPECT_EQ(neighbor, 1);
}

TEST(Respa, ConstructorRejectsMalformedSchedules)
{
    EXPECT_THROW(Respa({}), std::invalid_argument);
    EXPECT_THROW(Respa({0}), std::invalid_argument);
    Respa r({4});
    EXPECT_THROW(r.set_level(T::pair, 0), std::invalid_argument);
    EXPECT_THROW(r.set_level(T::pair, 3), std::invalid_argument);
    for (const auto term : {T::efield, T::addforce})
    {
        EXPECT_THROW(r.set_level(term, 0), std::invalid_argument);
        EXPECT_THROW(r.set_level(term, 3), std::invalid_argument);
    }
}

struct UnsupportedComponent
{
    [[nodiscard]] std::optional<T> respa_term() const { return std::nullopt; }
    [[nodiscard]] bool supports_respa() const { return false; }
    // NOLINTNEXTLINE(modernize-use-string-view): the interface of a component returns a string
    [[nodiscard]] static std::string name() { return "unsupported"; }
};

TEST(Respa, RespaOpLevelsRejectsForceWithoutLevelHooks)
{
    UnsupportedComponent component;
    ATV::Plan<UnsupportedComponent> plan;
    plan.slots.push_back({ATV::slot_of(ATV::md::Phase::post_force), {{&component}}});
    EXPECT_THROW(ATV::md::respa_op_levels(plan, Respa({4})), std::invalid_argument);
}
} // namespace
