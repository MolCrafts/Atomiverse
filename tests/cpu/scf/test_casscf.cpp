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
                          cycle.h_mo.data(),  cycle.h_eff.data(),
                          cycle.g_act.data()};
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
    EXPECT_LT(xt::amax(xt::abs(cycle.ijkp - compact.ijkp))(), 1e-14);
    auto full = ao2mo_full(ints.ERI, c, 3);
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 2; ++q)
            for (int r = 0; r < 2; ++r)
                for (int s = 0; s < 2; ++s)
                    EXPECT_NEAR(cycle.ijkp(r, s, q, p), full(p, q, r, s),
                                1e-14);
}

// Two noninteracting electrons in orbital 0, coupled only to orbital 2.
struct OrbitalInput {
    internal::IntegralWorkspace ints;
    SlaterDeterminant det{
        RealMatrix(xt::eye<double>(3)), {-2, -1, 1}, {1, 0, 0}, 1};

    OrbitalInput() {
        ints.Hcore = {{-2., 0., 0.1}, {0., -1., 0.}, {0.1, 0., 1.}};
        ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    }
};

TEST(CasscfCycle, UnpackPairsRestoresEachSymmetricRow) {
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2);
    std::array<double, 36> packed;
    std::array<double, 54> expanded{};
    for (std::size_t i = 0; i < packed.size(); ++i)
        packed[i] = i + 1;
    cycle.unpack_pairs(packed.data(), expanded.data(), 6);
    for (int row = 0; row < 6; ++row) {
        const std::array<int, 9> indices{0, 1, 3, 1, 2, 4, 3, 4, 5};
        for (int i = 0; i < 9; ++i)
            EXPECT_EQ(expanded[9 * row + i], packed[6 * row + indices[i]]);
    }
}

TEST(CasscfCycle, CasciReusesCiStorage) {
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2);
    const auto storage = [&] {
        return std::array{cycle.ci.matrix.data(), cycle.ci.ground.c.data(),
                          cycle.ci.work.data(), cycle.ci.eigenvalues.data()};
    };
    const auto initial = storage();
    for (auto ptr : initial)
        ASSERT_NE(ptr, nullptr);
    for (int call = 0; call < 2; ++call) {
        cycle.casci();
        EXPECT_EQ(storage(), initial);
        EXPECT_NEAR(cycle.e_cas, -4., 1e-14);
    }
}

TEST(CasscfCycle, GradientReusesDensityStorage) {
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2);
    cycle.h_mo = input.ints.Hcore;
    cycle.ijkp.fill(0.);
    cycle.ijkp(0, 0, 0, 1) = 0.125;
    cycle.ci.ground.c.fill(0.);
    cycle.ci.ground.c(0) = 1.;
    cycle.e_cas = -4.;
    cycle.bfgs.emplace(cycle.pairs.size(), 2, 1e-12);
    const auto storage = [&] {
        return std::array{
            cycle.active_density.data(), cycle.active_pair_density.data(),
            cycle.density.data(), cycle.pair_density.data(), cycle.fock.data()};
    };
    const auto initial = storage();
    for (auto ptr : initial)
        ASSERT_NE(ptr, nullptr);
    for (int call = 0; call < 2; ++call) {
        cycle.gradient();
        EXPECT_EQ(storage(), initial);
        EXPECT_NEAR(cycle.density(0, 0), 2., 1e-14);
        EXPECT_NEAR(cycle.pair_density(0, 0, 0, 0), 2., 1e-14);
        EXPECT_NEAR(cycle.fock(1, 0), 2 * cycle.h_mo(1, 0) + 0.25, 1e-14);
        EXPECT_NEAR(cycle.K(2, 0), -1. / 30., 1e-14);
    }
}

TEST(CasscfCycle, RotateLowersEnergyInPlace) {
    OrbitalInput input;
    CasscfCycle cycle(input.ints.view(), input.det, 0, 2, 2);
    const auto* initial = cycle.C.data();
    ASSERT_NE(initial, nullptr);
    cycle.rotate();
    EXPECT_EQ(cycle.C.data(), initial);
    // First BFGS step: -h20 / (h22 - h00).
    cycle.K(2, 0) = -1. / 30.;
    cycle.K(0, 2) = 1. / 30.;
    cycle.have_step = true;
    cycle.rotate();
    EXPECT_EQ(cycle.C.data(), initial);
    // With zero ERIs the closed-shell energy is exactly 2 c0^T H c0.
    double energy = 0.;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            energy +=
                2 * cycle.C(i, 0) * input.ints.Hcore(i, j) * cycle.C(j, 0);
    EXPECT_LT(energy, -4.);
}
} // namespace
