/// @file tests/cuda/scf/test_scf_evaluator.cu
/// @brief `cuda::scf::SCF`, the synthetic-path Evaluator component
///        (`H(P)=H0+alpha*P`). The numeric H2/STO-3G/RHF checks live in
///        test_rhf.cu.

#include <gtest/gtest.h>

#include "atomiverse/cuda/scf/scf_evaluator.cuh"

using namespace ATV;

// SCF is a main-loop energy source, so role() == 0: no
// FrameImmutable/Deferred/ExternalIO Role flags set.
TEST(SCF, RoleIsZero) {
    cuda::scf::SCF eval{/*n_occ=*/2, /*alpha=*/0.1, /*tol=*/1e-6,
                        /*max_iter=*/50};
    EXPECT_EQ(eval.role(), 0);
}
