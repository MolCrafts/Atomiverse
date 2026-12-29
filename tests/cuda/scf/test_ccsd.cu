#include "atomiverse/cuda/scf/ccsd.cuh"
#include <gtest/gtest.h>

using namespace ATV;
using cuda::scf::CCSD;

TEST(CCSD, ConstructorRejectsShiftedReference)
{
    cuda::scf::RHF mf;
    EXPECT_NO_THROW(CCSD{mf});
    cuda::scf::RHF shifted{cpu::scf::BasisSet::STO3G, 0, 1e-10, 100, /*level_shift_in=*/0.1};
    EXPECT_THROW(CCSD{shifted}, std::invalid_argument);
}

TEST(CCSD, SettersRejectInvalidIterationControls)
{
    cuda::scf::UHF mf{cpu::scf::BasisSet::STO3G, 1, 1};
    CCSD method{mf};
    EXPECT_THROW(method.set_convergence(0.), std::invalid_argument);
    EXPECT_THROW(method.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(method.set_diis(9), std::invalid_argument);
    EXPECT_EQ(method.tol(), 1e-10);
    EXPECT_EQ(method.max_iter(), 100);
    EXPECT_EQ(method.diis_history(), 8);
}
