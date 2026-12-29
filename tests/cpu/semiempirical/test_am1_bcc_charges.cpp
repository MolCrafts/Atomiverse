/// @file tests/cpu/semiempirical/test_am1_bcc_charges.cpp
/// @brief Unit tests of `cpu::semiempirical::AM1BCCCharges`
///        (cpu/semiempirical/am1_bcc_charges.h): constructor validation, the
///        selected correction and the molecular input errors of `assign()`,
///        without an SCF solve.
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"
#include "atomiverse/molpy.hpp"
#include "rust/cxx.h"
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using ATV::cpu::semiempirical::AM1;
using ATV::cpu::semiempirical::AM1BCCCharges;

TEST(AM1BCCCharges, CorrectionReturnsSelectedCorrection)
{
    EXPECT_EQ(AM1BCCCharges{}.correction(), "bcc");
    EXPECT_EQ((AM1BCCCharges{AM1{}, "abcg2"}.correction()), "abcg2");
}

TEST(AM1BCCCharges, ConstructorRejectsUnknownCorrection)
{
    EXPECT_THROW((AM1BCCCharges{AM1{}, "gaff2"}), std::invalid_argument);
}

TEST(AM1BCCCharges, ConstructorRejectsOpenShell) { EXPECT_THROW((AM1BCCCharges{AM1{0, 3}}), std::invalid_argument); }

TEST(AM1BCCCharges, AssignRejectsMoleculeWithoutCoordinates)
{
    auto frame = molrs::frame_new();
    const std::vector<std::uint64_t> zs = {1, 1};
    const std::vector<std::uint64_t> i = {0};
    const std::vector<std::uint64_t> j = {1};
    molrs::frame_set_column_u64(*frame, "atoms", "atomic_number", {zs.data(), zs.size()});
    molrs::frame_set_column_u64(*frame, "bonds", "atomi", {i.data(), i.size()});
    molrs::frame_set_column_u64(*frame, "bonds", "atomj", {j.data(), j.size()});
    EXPECT_THROW(AM1BCCCharges{}.assign(*frame), std::invalid_argument);
}

TEST(AM1BCCCharges, AssignLeavesElementOnlyInputUnchangedOnMissingBonds)
{
    auto frame = molrs::frame_new();
    const rust::String symbols[] = {"H", "H"};
    molrs::frame_set_column_str(*frame, "atoms", "element", {symbols, 2});
    const double x[] = {0.0, 0.74};
    const double zero[] = {0.0, 0.0};
    molrs::frame_set_column_f64(*frame, "atoms", "x", {x, 2});
    molrs::frame_set_column_f64(*frame, "atoms", "y", {zero, 2});
    molrs::frame_set_column_f64(*frame, "atoms", "z", {zero, 2});
    EXPECT_THROW(AM1BCCCharges{}.assign(*frame), std::invalid_argument);
    EXPECT_THROW(molrs::frame_column_u64(*frame, "atoms", "atomic_number"), rust::Error);
}
