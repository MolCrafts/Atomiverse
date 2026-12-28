#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cuda/open_space_helpers.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using ATV::cuda::semiempirical::GFN1;
TEST(GFN1, ConstructorRejectsInvalidElectronicTemperature)
{
    EXPECT_THROW(GFN1(0, 3), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, -1), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, std::numeric_limits<double>::infinity()), std::invalid_argument);
}
TEST(GFN1, ConstructorStartsColdWithoutAcceptedState)
{
    GFN1 method;
    EXPECT_EQ(method.electronic_temperature(), 0);
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
}

TEST(GFN1, LaunchKeepsAMoleculeAcrossTheCellFaceWhole)
{
    atv_test::check_molecule_across_face(
        [](ATV::cuda::Evaluate& eval) { eval.set_evaluator(ATV::cuda::semiempirical::GFN1{}); });
}

} // namespace
