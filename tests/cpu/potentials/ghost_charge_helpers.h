/// @file tests/cpu/potentials/ghost_charge_helpers.h
/// @brief Ghost-contract check shared by every style that reads a
///        neighbour's charge `q[j]` (test_coul_long.cpp,
///        test_pair_coul_cut.cpp, test_pair_coul_soft.cpp,
///        test_pair_gaussian_coul.cpp, test_pair_lj_cut_tip4p_cut.cpp,
///        test_pair_lj_cut_coul_long.cpp).
///
/// EVERY style that reads `q[j]` must declare it: `charge` rides the border
/// pass only when a mounted component asks for it. An undeclared read is
/// invisible on one rank (there are no ghosts); on several ranks the ghost rows
/// hold arbitrary charges, with `sum_i F_i` still exactly zero because the bogus
/// `q_i q_j` is symmetric.
/// zero because the bogus `q_i q_j` is symmetric.
#pragma once

#include <gtest/gtest.h>

#include "atomiverse/core/ghost_contract.h"

namespace atv_test::potentials
{

/// @brief `style.declare_ghosts()` reads the ghost `charge` column at
///        `stable` freshness.
///
/// `stable`: a fixed charge does not change while a ghost lives, and a
/// fluctuating-charge owner refreshes ghosts itself through `ChargePacker`.
/// Asking for `step` here would put charge on every step's refresh message
/// for every run that mounts a Coulomb style.
template <class Style>
void expect_declares_ghost_charge_read_at_stable_freshness(const Style& style)
{
    using namespace ATV;
    GhostContract c;
    c.declare(style.declare_ghosts());
    ASSERT_TRUE(c.contains("charge"));
    EXPECT_EQ(c.find("charge")->access, GhostAccess::read);
    EXPECT_EQ(c.find("charge")->freshness, Freshness::stable);
}

} // namespace atv_test::potentials
