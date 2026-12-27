#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include <array>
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
    const auto storage = [&] {
        return std::array{cycle.first.data(), cycle.second.data(),
                          cycle.third.data(), cycle.ijkp.data(),
                          cycle.g_mo.data(),  cycle.h_mo.data(),
                          cycle.h_eff.data(), cycle.g_act.data()};
    };
    const auto initial = storage();
    cycle.casci();
    EXPECT_EQ(storage(), initial);
    cycle.casci();
    EXPECT_EQ(storage(), initial);
    EXPECT_NEAR(cycle.h_mo(0, 0), 1, 1e-14);
    std::vector<double> packed;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s <= r; ++s)
                    packed.push_back(ints.ERI(a, b, r, s));
    CasscfCycle compact(ints.view(), det, 0, 1, 2, packed);
    compact.casci();
    EXPECT_LT(xt::amax(xt::abs(cycle.g_mo - compact.g_mo))(), 1e-14);
    std::vector<double> expanded(cycle.first.size());
    compact.unpack_pairs(compact.first.data(), expanded.data(), 6);
    for (std::size_t i = 0; i < expanded.size(); ++i)
        EXPECT_NEAR(expanded[i], cycle.first[i], 1e-14);
    auto full = ao2mo_full(ints.ERI, c, 3);
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 2; ++q)
            for (int r = 0; r < 2; ++r)
                for (int s = 0; s < 2; ++s)
                    EXPECT_NEAR(cycle.g_mo(p, q, r, s), full(p, q, r, s),
                                1e-14);
}

TEST(CasscfCycle, GradientReusesDensityAndCiStorage) {
    internal::IntegralWorkspace ints;
    ints.Hcore = {{-2., 0., 0.1}, {0., -1., 0.}, {0.1, 0., 1.}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    RealMatrix c = xt::eye<double>(3);
    SlaterDeterminant det(c, {-2, -1, 1}, {1, 0, 0}, 1);
    CasscfCycle cycle(ints.view(), det, 0, 2, 2);
    cycle.bfgs.emplace(cycle.pairs.size(), 2, 1e-12);
    const auto storage = [&] {
        return std::array{cycle.C.data(),
                          cycle.ci.matrix.data(),
                          cycle.ci.ground.c.data(),
                          cycle.ci.work.data(),
                          cycle.ci.eigenvalues.data(),
                          cycle.active_density.data(),
                          cycle.active_pair_density.data(),
                          cycle.density.data(),
                          cycle.pair_density.data(),
                          cycle.fock.data()};
    };
    const auto initial = storage();
    for (auto ptr : initial)
        ASSERT_NE(ptr, nullptr);
    for (int step = 0; step < 2; ++step) {
        cycle.rotate();
        cycle.casci();
        cycle.gradient();
        EXPECT_EQ(storage(), initial);
        EXPECT_NEAR(cycle.density(0, 0), 2., 1e-14);
        EXPECT_NEAR(cycle.pair_density(0, 0, 0, 0), 2., 1e-14);
    }
    EXPECT_LT(cycle.e_cas, -4.);
}
} // namespace
