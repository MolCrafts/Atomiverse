#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::scf;
TEST(CasscfCycle, CasciRetainsAllGradientIntegrals) {
    internal::IntegralWorkspace ints;
    ints.Hcore = xt::eye<double>(3);
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    // Symmetric pair products, distinct under non-Coulomb permutations.
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l)
                    ints.ERI(i, j, k, l) = (1 + i + j) * (1 + k + l) * 0.01;
    RealMatrix c = {{0.8, 0, -0.6}, {0, 1, 0}, {0.6, 0, 0.8}};
    SlaterDeterminant det(c, {-2, -1, 1}, {1, 1, 0}, 2);
    CasscfCycle cycle(ints.view(), det, 0, 1, 2);
    cycle.casci();
    auto full = ao2mo_full(ints.ERI, c, 3);
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 2; ++q)
            for (int r = 0; r < 2; ++r)
                for (int s = 0; s < 2; ++s)
                    EXPECT_NEAR(cycle.g_mo(p, q, r, s), full(p, q, r, s),
                                1e-14);
}
} // namespace
