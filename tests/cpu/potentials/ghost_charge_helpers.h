/// @file tests/cpu/potentials/ghost_charge_helpers.h
/// @brief Ghost-contract check shared by every style that reads a
///        neighbour's charge `q[j]` (test_coul_long.cpp,
///        test_pair_coul_cut.cpp, test_pair_coul_soft.cpp,
///        test_pair_gaussian_coul.cpp, test_pair_lj_cut_tip4p_cut.cpp,
///        test_pair_lj_cut_coul_long.cpp).
///
/// EVERY style that reads `q[j]` must declare it, not just the two that
/// happened to be converted first. When the wire moved from a global
/// `kColBorder` flag to a per-component declaration, `charge` stopped riding
/// the border pass unless somebody asked for it — and four styles that read a
/// neighbour's charge never did. On one rank nothing changed (there are no
/// ghosts); at 8 ranks `coul/cut` read whatever those ghost rows happened to
/// hold and pumped 44% onto the total energy, with `sum_i F_i` still exactly
/// zero because the bogus `q_i q_j` is symmetric.
/// `regressions/md/domain-decomposition` caught it; this is the unit-level
/// guard.
#pragma once

#include <gtest/gtest.h>

#include "atomiverse/core/ghost_contract.h"

namespace atv_test {
namespace potentials {

/// @brief `style.declare_ghosts()` reads the ghost `charge` column at
///        `stable` freshness.
///
/// `stable`: a fixed charge does not change while a ghost lives, and a
/// fluctuating-charge owner refreshes ghosts itself through `ChargePacker`.
/// Asking for `step` here would put charge on every step's refresh message
/// for every run that mounts a Coulomb style.
template <class Style>
void expect_declares_ghost_charge_read_at_stable_freshness(const Style& style) {
    using namespace ATV;
    GhostContract c;
    c.declare(style.declare_ghosts());
    ASSERT_TRUE(c.contains("charge"));
    EXPECT_EQ(c.find("charge")->access, GhostAccess::read);
    EXPECT_EQ(c.find("charge")->freshness, Freshness::stable);
}

} // namespace potentials
} // namespace atv_test
