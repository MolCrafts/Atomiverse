#include "atomiverse/cuda/scf/ccsd.cuh"
#include <gtest/gtest.h>

TEST(CCSD, ConstructorRejectsUnsupportedReferenceAndInvalidControls) {
    ATV::cuda::scf::RHF mf;
    using ATV::cuda::scf::CCSD;
    EXPECT_EQ(CCSD(mf, true, 0).frozen, 0);
    EXPECT_THROW(CCSD(mf, true, -1), std::invalid_argument);
    EXPECT_THROW(CCSD(mf, true, 1), std::invalid_argument);
    EXPECT_THROW(CCSD(mf, true, 0, 0), std::invalid_argument);
    EXPECT_THROW(CCSD(mf, true, 0, 1e-10, 0), std::invalid_argument);
}
