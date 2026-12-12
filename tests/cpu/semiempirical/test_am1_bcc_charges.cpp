/// @file tests/cpu/semiempirical/test_am1_bcc_charges.cpp
/// @brief Unit tests of `cpu::semiempirical::AM1BCCCharges`
///        (cpu/semiempirical/am1_bcc_charges.h): constructor validation, the
///        selected correction and the molecular input errors of `assign()`,
///        without an SCF solve.
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"
#include "atomiverse/molpy.hpp"
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using ATV::cpu::semiempirical::AM1;
using ATV::cpu::semiempirical::AM1BCCCharges;

TEST(AM1BCCCharges, CorrectionReturnsSelectedCorrection) {
    EXPECT_EQ(AM1BCCCharges{}.correction(), "bcc");
    EXPECT_EQ((AM1BCCCharges{AM1{}, "abcg2"}.correction()), "abcg2");
}

TEST(AM1BCCCharges, ConstructorRejectsUnknownCorrection) {
    EXPECT_THROW((AM1BCCCharges{AM1{}, "gaff2"}), std::invalid_argument);
}

TEST(AM1BCCCharges, AssignRejectsMoleculeWithoutBonds) {
    auto frame = molrs::frame_new();
    const std::vector<std::uint64_t> zs = {6, 6};
    molrs::frame_set_column_u64(*frame, "atoms", "atomic_number",
                                {zs.data(), zs.size()});
    EXPECT_THROW(AM1BCCCharges{}.assign(*frame), std::invalid_argument);
}

TEST(AM1BCCCharges, AssignRejectsMoleculeWithoutCoordinates) {
    auto frame = molrs::frame_new();
    const std::vector<std::uint64_t> zs = {1, 1}, i = {0}, j = {1};
    molrs::frame_set_column_u64(*frame, "atoms", "atomic_number",
                                {zs.data(), zs.size()});
    molrs::frame_set_column_u64(*frame, "bonds", "atomi", {i.data(), i.size()});
    molrs::frame_set_column_u64(*frame, "bonds", "atomj", {j.data(), j.size()});
    EXPECT_THROW(AM1BCCCharges{}.assign(*frame), std::invalid_argument);
}
