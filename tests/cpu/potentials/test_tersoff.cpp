#include "atomiverse/cpu/potentials/tersoff.h"
#include <gtest/gtest.h>

namespace {
using ATV::cpu::Tersoff;
const std::string record =
    "Si Si Si 3 1 0.6 2 1 -0.4 1\n 1 1 5 3 0.25 2 30 # example\n";

TEST(Tersoff, ConstructorRejectsMalformedOrIncompleteTriples) {
    EXPECT_THROW(Tersoff(record + record, {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(Tersoff(record, {{14, "Si"}, {6, "C"}}),
                 std::invalid_argument);
    EXPECT_THROW(Tersoff("Si Si Si 3", {{14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(Tersoff("Si Si Si 2 1 0 2 1 0 1 1 1 1 3 1 1 1", {{14, "Si"}}),
                 std::invalid_argument);
}
TEST(Tersoff, NeighborCutoffAccountsForShift) {
    Tersoff term(record, {{14, "Si"}}, -0.25);
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 3.5);
}
} // namespace
