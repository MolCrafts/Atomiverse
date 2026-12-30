#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/uhf.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

TEST(UADC3, SolveRequiresConvergedReference)
{
    UHF hf{BasisSet::STO3G, 5, 4};
    EXPECT_THROW(static_cast<void>(ADC{hf}.solve()), std::runtime_error);
}
