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
