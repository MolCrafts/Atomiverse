#include "atomiverse/cuda/scf/tdhf.cuh"
#include <gtest/gtest.h>

namespace ATV::cuda::scf {
TEST(TDA, RunRejectsMissingStandaloneReference) {
    UHF mf(cpu::scf::BasisSet::STO3G, 1, 0);
    EXPECT_THROW(TDA<UHF>{mf}.run(1), std::runtime_error);
}
} // namespace ATV::cuda::scf
