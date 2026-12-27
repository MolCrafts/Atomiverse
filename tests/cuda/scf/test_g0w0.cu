#include "atomiverse/cuda/scf/g0w0.cuh"
#include "atomiverse/cuda/scf/internal/g0w0.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV::cuda::scf;
TEST(G0W0, RunRequiresConvergedReference) {
    RHF hf;
    EXPECT_THROW(G0W0<RHF>{hf}.run(), std::runtime_error);
}
TEST(G0W0, ScreeningSizeRejectsInvalidSpaces) {
    EXPECT_THROW(internal::screening_size(2, 2), std::invalid_argument);
    EXPECT_THROW(internal::screening_size(2, 0), std::invalid_argument);
    EXPECT_THROW(internal::screening_size(1291, 2), std::length_error);
}
TEST(G0W0, TransitionScaleUsesRestrictedHalfNorm) {
    EXPECT_DOUBLE_EQ(internal::transition_scale(3., 8.), 1.5);
    EXPECT_DOUBLE_EQ(internal::transition_scale(3., 0.), 0.);
}
TEST(G0W0, SpectralTermUsesOppositePoleSigns) {
    EXPECT_DOUBLE_EQ(internal::spectral_term(2, 0, -1, 3, true), .5);
    EXPECT_DOUBLE_EQ(internal::spectral_term(2, 0, 1, 3, false), -.5);
    EXPECT_DOUBLE_EQ(internal::spectral_term(2, 0, 3, 3, true), 0.);
}
TEST(Quasiparticle, AdvanceAcceptsLastUpdateOnlyWithSmallResidualAndStep) {
    for (double residual : {0., 1e-7}) {
        internal::Quasiparticle q{};
        q.sigma = residual;
        q.advance(101);
        EXPECT_TRUE(q.done);
        EXPECT_EQ(q.converged, residual == 0.);
    }
}
TEST(Quasiparticle, AdvanceRejectsEqualAndNonfiniteResiduals) {
    for (double residual : {0., double(NAN)}) {
        internal::Quasiparticle q{};
        q.fa = residual;
        q.advance(1);
        EXPECT_TRUE(q.done);
        EXPECT_FALSE(q.converged);
    }
}
} // namespace
