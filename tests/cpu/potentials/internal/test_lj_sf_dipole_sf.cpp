#include "atomiverse/cpu/potentials/internal/lj_sf_dipole_sf.h"
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace
{
using ATV::cpu::internal::LJSFDipoleSFKernel;

TEST(LJSFDipoleSFKernel, EdgeForceRejectsInvalidCoefficients)
{
    EXPECT_THROW((void)LJSFDipoleSFKernel::edge_force(-1, 1, 2, 3), std::invalid_argument);
    EXPECT_THROW((void)LJSFDipoleSFKernel::edge_force(1, 0, 2, 3), std::invalid_argument);
    EXPECT_THROW((void)LJSFDipoleSFKernel::edge_force(1, 1, std::numeric_limits<double>::infinity(), 3),
                 std::invalid_argument);
    EXPECT_THROW((void)LJSFDipoleSFKernel::edge_force(1, 1, 2, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}
} // namespace
