#include "hessian_helpers.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

// PySCF 2.15.1 RHF/UHF _partial_hess_ejk, ej - ek in Ha/Bohr²,
// hessian_water in Å with occupied columns as below.
TEST(TwoElectronHessian, AccumulateTwoElectronHessianAddsMixedCenterBlock)
{
    const auto check = [](BasisSet basis, int i, int j, double yz) {
        // Match the unit-normalized STO-3G contractions used for the reference.
        const internal::IntegralWorkspace ints{atv_test::hessian_water(), basis, 0, false, {}, {}, false, true};
        xt::xtensor<double, 2> h = xt::ones<double>({9, 9});
        accumulate_two_electron_hessian(h, ints, 2. * atv_test::occupied_density(ints.n_basis, i, j, .6, .8));
        EXPECT_NEAR(h(1, 5), 1. + yz, 1e-9);
        EXPECT_NEAR(h(5, 1), 1. + yz, 1e-9);
    };
    check(BasisSet::Def2SVP, 11, 14, -.15686171147559597);
    check(BasisSet::STO3G, 0, 5, .28193282196669006);
}

TEST(TwoElectronHessian, AccumulateTwoElectronHessianUhfContractsDistinctDensities)
{
    const internal::IntegralWorkspace ints{atv_test::hessian_water(), BasisSet::Def2SVP};
    const int n = ints.n_basis;
    xt::xtensor<double, 2> h = xt::ones<double>({9, 9});
    accumulate_two_electron_hessian_uhf(h, ints, atv_test::occupied_density(n, 11, 14, .6, .8),
                                        atv_test::occupied_density(n, 11, 14, .8, -.6));
    EXPECT_NEAR(h(1, 5), 1. + .06372938092643754, 1e-9);
    EXPECT_NEAR(h(0, 3), 1. + .03662272828094408, 1e-9);
}
