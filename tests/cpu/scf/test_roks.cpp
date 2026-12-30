/// @file
/// @brief Admission of built-in functionals by restricted open-shell KS.
#include "atomiverse/cpu/scf/roks.h"

#include <gtest/gtest.h>
#include <stdexcept>

TEST(ROKS, ConstructorRejectsTauDependentHybrid)
{
    using namespace ATV::cpu::scf;
    EXPECT_THROW((ROKS(BasisSet::STO3G, 1, 0, ATV::cpu::xc::XCType::M062X)), std::invalid_argument);
}
