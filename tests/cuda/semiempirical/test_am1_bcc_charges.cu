/// @brief Charge model input validation, before any SCF iteration.
#include "atomiverse/cuda/semiempirical/am1_bcc_charges.h"
#include <gtest/gtest.h>
#include <stdexcept>

using ATV::cpu::semiempirical::AM1;
using ATV::cuda::semiempirical::AM1BCCCharges;

TEST(AM1BCCCharges, ConstructorRejectsInvalidModel) {
    EXPECT_THROW((AM1BCCCharges{AM1{}, "gaff2"}), std::invalid_argument);
    EXPECT_THROW((AM1BCCCharges{AM1{0, 3}}), std::invalid_argument);
    EXPECT_THROW((AM1BCCCharges{AM1{0, 1, 0}}), std::invalid_argument);
}

TEST(AM1BCCCharges, AssignRejectsMissingGeometry) {
    auto molecule = molrs::frame_new();
    EXPECT_THROW(AM1BCCCharges{}.assign(*molecule), std::invalid_argument);
}
