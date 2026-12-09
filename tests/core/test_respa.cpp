// SPDX-License-Identifier: GPL-2.0-only
/// @file test_respa.cpp
/// @brief `ATV::md::Respa` against LAMMPS `Respa::Respa`, `Respa::init`
///        and `Respa::reset_dt` (src/respa.cpp).

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/respa.h"

namespace {

using ATV::md::Respa;
using T = ATV::md::RespaTerm;

TEST(Respa, DefaultsPutBondedTermsInnermostAndPairOutermost) {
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

TEST(Respa, UnsetTermsFollowTheTermBefore) {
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

TEST(Respa, LevelStepsDivideTheRunStep) {
    // run_style respa 3 2 4 with timestep 2.0: 2.0, 1.0, 0.25.
    const Respa r({4, 2});
    EXPECT_EQ(r.loop(0), 4);
    EXPECT_EQ(r.loop(1), 2);
    EXPECT_EQ(r.loop(2), 1);
    EXPECT_DOUBLE_EQ(r.step(2, 2.0), 2.0);
    EXPECT_DOUBLE_EQ(r.step(1, 2.0), 1.0);
    EXPECT_DOUBLE_EQ(r.step(0, 2.0), 0.25);
}

TEST(Respa, LevelsMustNotDecreaseFromBondToKspace) {
    Respa r({4});
    r.set_level(T::bond, 2).set_level(T::pair, 1);
    EXPECT_THROW(r.check(), std::invalid_argument);
    // The keywords may come in any order: checked only as a whole.
    Respa ok({4});
    ok.set_level(T::pair, 2).set_level(T::bond, 1);
    EXPECT_NO_THROW(ok.check());
}

TEST(Respa, RejectsMalformedSchedules) {
    EXPECT_THROW(Respa({}), std::invalid_argument);
    EXPECT_THROW(Respa({0}), std::invalid_argument);
    Respa r({4});
    EXPECT_THROW(r.set_level(T::pair, 0), std::invalid_argument);
    EXPECT_THROW(r.set_level(T::pair, 3), std::invalid_argument);
}

} // namespace
