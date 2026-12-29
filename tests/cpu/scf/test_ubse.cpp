#include "atomiverse/cpu/scf/bse.h"
#include "atomiverse/cpu/scf/uhf.h"

#include <gtest/gtest.h>

namespace ATV::cpu::scf
{
TEST(UBSE, SolveRequiresConvergedUhf)
{
    const UHF mf(BasisSet::STO3G, 3, 2, 1);
    EXPECT_THROW((void)BSE<UHF>{mf}.solve(1), std::runtime_error);
}
} // namespace ATV::cpu::scf
