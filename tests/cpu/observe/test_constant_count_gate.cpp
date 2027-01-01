/// @file tests/cpu/observe/test_constant_count_gate.cpp
/// @brief Unit tests of cpu/observe/constant_count_gate.h: the constant atom
///        count, and the tag-ordered packing of correlator frames with its
///        refusal of changed atoms or missed captures.

#include "atomiverse/cpu/observe/constant_count_gate.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

TEST(ConstantCountGate, RequireRejectsAnotherAtomCount)
{
    ATV::cpu::ConstantCountGate gate;
    gate.require(3);
    EXPECT_NO_THROW(gate.require(3));
    EXPECT_THROW(gate.require(2), std::runtime_error);
}

// Atoms are packed in tag order whatever their row order; a frame whose
// atom identities differ from the first frame is refused.
TEST(CorrelationInput, PackOrdersAtomsByTagAndRejectsChangedIdentity)
{
    using V = std::vector<double>;
    using T = std::vector<std::int64_t>;
    ATV::cpu::CorrelationInput input;
    std::vector<double> packed;
    input.pack(packed, T{20, 10}, V{2, 1}, V{4, 3}, V{6, 5}, 2, 1, 1);
    EXPECT_EQ(packed, (std::vector<double>{1, 2, 3, 4, 5, 6}));
    input.pack(packed, T{10, 20}, V{1, 2}, V{3, 4}, V{5, 6}, 2, 2, 1);
    EXPECT_EQ(packed, (std::vector<double>{1, 2, 3, 4, 5, 6}));
    EXPECT_THROW(input.pack(packed, T{10, 30}, V{1, 2}, V{3, 4}, V{5, 6}, 2, 3, 1), std::runtime_error);
}

// A step gap larger than the stride (a missed capture) is refused, never
// compressed into one lag.
TEST(CorrelationInput, PackRejectsMissingCapture)
{
    using V = std::vector<double>;
    using T = std::vector<std::int64_t>;
    ATV::cpu::CorrelationInput input;
    std::vector<double> packed;
    input.pack(packed, T{1}, V{0}, V{0}, V{0}, 1, 10, 10);
    EXPECT_THROW(input.pack(packed, T{1}, V{0}, V{0}, V{0}, 1, 30, 10), std::runtime_error);
}
