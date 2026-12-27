#include "atomiverse/cuda/scf/ccsd.cuh"
#include <gtest/gtest.h>
namespace {
TEST(CCSD, ConstructorRejectsUnsupportedCoreAndInvalidIterationControls) {
    ATV::cuda::scf::UHF mf{ATV::cpu::scf::BasisSet::STO3G, 1, 1};
    using Method = ATV::cuda::scf::CCSD<ATV::cuda::scf::UHF>;
    EXPECT_THROW(Method(mf, true, 1), std::invalid_argument);
    EXPECT_THROW(Method(mf, true, 0, 0.), std::invalid_argument);
    EXPECT_THROW(Method(mf, true, 0, 1e-10, 0), std::invalid_argument);
}
} // namespace

TEST(CCSD, ConstructorRejectsUnsupportedReferenceAndInvalidControls) {
    ATV::cuda::scf::RHF mf;
    using ATV::cuda::scf::CCSD;
    EXPECT_EQ(CCSD(mf, true, 0).frozen, 0);
    EXPECT_THROW(CCSD(mf, true, -1), std::invalid_argument);
    EXPECT_THROW(CCSD(mf, true, 1), std::invalid_argument);
    EXPECT_THROW(CCSD(mf, true, 0, 0), std::invalid_argument);
    EXPECT_THROW(CCSD(mf, true, 0, 1e-10, 0), std::invalid_argument);
}

TEST(CC2, ConstructorRejectsInvalidIterationControls) {
    ATV::cuda::scf::RHF mf;
    using ATV::cuda::scf::CC2;
    EXPECT_THROW(CC2(mf, true, 0.), std::invalid_argument);
    EXPECT_THROW(CC2(mf, false, 1e-10, 0), std::invalid_argument);
}
