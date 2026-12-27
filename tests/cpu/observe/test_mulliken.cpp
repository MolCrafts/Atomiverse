#include "atomiverse/cpu/observe/internal/mulliken.h"
#include "atomiverse/cpu/observe/mulliken.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include <gtest/gtest.h>

namespace ATV::cpu {
namespace {
class Mulliken : public testing::Test {
  protected:
    scf::internal::IntegralWorkspace pack;
    void SetUp() override {
        pack.n_basis = 2;
        pack.atoms = {{2, {}}, {1, {}}};
        pack.shells.resize(2);
        pack.shell_atom = {0, 1};
        pack.S = {{1., 0.25}, {0.25, 1.}};
    }
};

TEST_F(Mulliken, MullikenAoContractsSeparatedOccupiedPanelsAcrossTiles) {
    constexpr int n = 39;
    pack.n_basis = n;
    pack.S = xt::eye<double>(n);
    pack.S(0, n - 1) = pack.S(n - 1, 0) = 0.25;
    scf::RealMatrix c = xt::zeros<double>({n, 3});
    c(0, 0) = c(n - 1, 0) = c(0, 2) = 1;
    c(0, 1) = 10;
    using Det = scf::SlaterDeterminant;
    Det det(c, {0., 1., 2.}, {1., 0., 1.}, 2, c, {0., 1., 2.}, {0., 0., 0.}, 0);
    std::vector<double> expected(n);
    EXPECT_EQ(internal::mulliken_ao(pack.view(), det, Det::Spin::beta),
              expected);
    expected.front() = 2.25;
    expected.back() = 1.25;
    EXPECT_EQ(internal::mulliken_ao(pack.view(), det, Det::Spin::alpha),
              expected);
}

TEST_F(Mulliken, MullikenChargeUsesSphericalOwnersAfterD) {
    pack.n_basis_cart = 7;
    pack.n_basis = 6;
    pack.shells.resize(7);
    for (int i = 0; i < 6; ++i)
        pack.shells[i].l = 2;
    pack.shell_atom = {0, 0, 0, 0, 0, 0, 1};
    pack.c2s = xt::zeros<double>({7, 6});
    pack.S = xt::eye<double>(6);
    pack.S(4, 5) = pack.S(5, 4) = 0.5;
    const auto q = mulliken_charge(pack.view(), pack.S);
    EXPECT_EQ(q, (std::vector<double>{-3.25, -0.25}));
}

TEST_F(Mulliken, MullikenSpinContractsBothChannels) {
    const auto spin = mulliken_spin(pack.view(), {{1., 0.5}, {0.5, 0.}},
                                    {{0., -0.5}, {-0.5, 1.}});
    EXPECT_EQ(spin, (std::vector<double>{1.25, -0.75}));
}

TEST_F(Mulliken, MullikenChargeRejectsInvalidOwner) {
    pack.shell_atom[1] = 2;
    EXPECT_THROW(mulliken_charge(pack.view(), pack.S), std::invalid_argument);
}

TEST_F(Mulliken, MullikenSpinRejectsMismatchedDensity) {
    const xt::xtensor<double, 2> beta = xt::zeros<double>({2, 1});
    EXPECT_THROW(mulliken_spin(pack.view(), pack.S, beta),
                 std::invalid_argument);
}
} // namespace
} // namespace ATV::cpu
