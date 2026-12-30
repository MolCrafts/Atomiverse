#include "hessian_helpers.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

// PySCF 2.15.1 RHF/UHF make_h1 minus nuc_grad_method().hcore_generator(),
// hessian_water in Å with occupied columns as below, Ha/Bohr.
TEST(TwoElectronFockDerivative, AccumulateTwoElectronFockDerivativeAddsWorkingBasisIncrement)
{
    const auto check = [](BasisSet basis, int i, int j, double off, double diag) {
        // Match the unit-normalized STO-3G contractions used for the reference.
        const internal::IntegralWorkspace ints{atv_test::hessian_water(), basis, 0, false, {}, {}, false, true};
        const int n = ints.n_basis;
        xt::xtensor<double, 4> f = xt::ones<double>({3, 3, n, n});
        accumulate_two_electron_fock_derivative(f, ints, 2. * atv_test::occupied_density(n, i, j, .6, .8));
        EXPECT_NEAR(f(0, 1, i, j), 1. + off, 1e-9);
        EXPECT_NEAR(f(0, 1, j, i), 1. + off, 1e-9);
        EXPECT_NEAR(f(1, 2, i, i), 1. + diag, 1e-9);
    };
    check(BasisSet::Def2SVP, 11, 14, .08241916882902645, .041125735848094924);
    check(BasisSet::STO3G, 0, 5, .011349589171618879, .30180803184732274);
}

TEST(TwoElectronFockDerivative, AccumulateTwoElectronFockDerivativeUhfSeparatesExchange)
{
    const internal::IntegralWorkspace ints{atv_test::hessian_water(), BasisSet::Def2SVP};
    const int n = ints.n_basis;
    xt::xtensor<double, 4> fa = xt::ones<double>({3, 3, n, n});
    auto fb = fa;
    accumulate_two_electron_fock_derivative_uhf(fa, fb, ints, atv_test::occupied_density(n, 11, 14, .6, .8),
                                                atv_test::occupied_density(n, 11, 14, .8, -.6));
    EXPECT_NEAR(fa(0, 1, 11, 14), 1. - .0023336367794136725, 1e-9);
    EXPECT_NEAR(fb(0, 1, 11, 14), 1. + .21919073658586458, 1e-9);
    EXPECT_NEAR(fa(1, 2, 11, 11), 1. + .17488654403980683, 1e-9);
    EXPECT_NEAR(fb(1, 2, 11, 11), 1. + .01614654139168603, 1e-9);
}

TEST(TwoElectronFockDerivative, AccumulateTwoElectronFockDerivativeUhfMatchesOrderedQuartets)
{
    using namespace ATV;
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[1] = .6;
    f.span(kAtom_z)[1] = .8;
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    xt::xtensor<double, 2> pa = xt::eye<double>(6);
    xt::xtensor<double, 2> pb = pa * .5;
    pa(1, 5) = pa(5, 1) = .3;
    pb(0, 3) = pb(3, 0) = -.2;
    xt::xtensor<double, 4> a = xt::zeros<double>({2, 3, 6, 6});
    auto b = a;
    auto j = a;
    auto ka = a;
    auto kb = a;
    accumulate_two_electron_fock_derivative_uhf(a, b, ints, pa, pb);
    accumulate_two_electron_fock_derivative(j, ints, pa + pb, 0.);
    accumulate_two_electron_fock_derivative(ka, ints, pa * 2., 1.);
    accumulate_two_electron_fock_derivative(kb, ints, pb * 2., 1.);
    accumulate_two_electron_fock_derivative(ka, ints, -2. * pa, 0.);
    accumulate_two_electron_fock_derivative(kb, ints, -2. * pb, 0.);
    for (size_t i = 0; i < a.size(); ++i)
    {
        EXPECT_NEAR(a.data()[i], j.data()[i] + ka.data()[i], 1e-12);
        EXPECT_NEAR(b.data()[i], j.data()[i] + kb.data()[i], 1e-12);
    }
}
