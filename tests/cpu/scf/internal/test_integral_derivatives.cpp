/// @file tests/cpu/scf/internal/test_integral_derivatives.cpp
/// @brief Unit tests of `cpu::scf::IntegralDerivPack`
///        (cpu/scf/internal/integral_derivatives.h) on a spherical basis
///        (H2O/def2-SVP): the derivative tensors carry the spherical AO
///        dimension, and the analytic dS, dT and dV match central differences. No SCF.

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <omp.h>

#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

using namespace ATV;
using cpu::scf::BasisSet;

namespace {

cpu::Frame water() {
    cpu::Frame f(3);
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto t = f.span(kAtom_atomic_number);
    t[0] = 8;
    x[0] = 0.0;
    y[0] = 0.0;
    z[0] = 0.1173;
    t[1] = 1;
    x[1] = 0.0;
    y[1] = 0.7572;
    z[1] = -0.4692;
    t[2] = 1;
    x[2] = 0.0;
    y[2] = -0.7572;
    z[2] = -0.4692;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

} // namespace

/// ac-002: the spherical derivative pack reports spherical AO dimensions —
/// dS/dT/dV collapse to n_sph (24 for H2O/def2-SVP), not n_cart (25).
TEST(IntegralDerivPack, ConstructorUsesSphericalAoDimension) {
    const auto f = water();
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Def2SVP};
    ASSERT_TRUE(p.spherical());
    const cpu::scf::IntegralDerivPack dp{p};
    EXPECT_EQ(dp.n_basis, p.n_basis);               // 24, spherical
    EXPECT_EQ(static_cast<int>(dp.dS.shape(0)), 3); // n_atoms
    EXPECT_EQ(static_cast<int>(dp.dS.shape(1)), 3); // x,y,z
    EXPECT_EQ(static_cast<int>(dp.dS.shape(2)), p.n_basis);
    EXPECT_EQ(static_cast<int>(dp.dT.shape(3)), p.n_basis);
    EXPECT_EQ(static_cast<int>(dp.dV.shape(3)), p.n_basis);
}

/// ac-001: the analytic derivatives match the matrices used to build
/// the spherical one-electron Hamiltonian (the c2s sandwich is applied
/// correctly to the derivative). Discriminates a correct sandwich from a
/// missing/wrong one; no SCF solve, just three integral-pack builds.
TEST(IntegralDerivPack,
     ConstructorGivesSphericalOneElectronDerivativesMatchingFiniteDifference) {
    const auto f = water();
    const cpu::scf::internal::IntegralWorkspace p{f, BasisSet::Def2SVP};
    const cpu::scf::IntegralDerivPack dp{p};

    // Central differences w.r.t. the O atom's z coordinate, in Bohr.
    // dS is in 1/Bohr; the Frame stores Å, so displace by h_bohr·(Å/Bohr).
    constexpr int atom = 0; // O
    constexpr int axis = 2; // z
    constexpr double h_bohr = 1e-4;
    const double h_ang = h_bohr * units::kBohrInAngstrom;

    auto perturbed = [&](double dz_ang) {
        cpu::Frame g = water();
        g.span(kAtom_z)[atom] += dz_ang;
        return cpu::scf::internal::IntegralWorkspace{g, BasisSet::Def2SVP};
    };
    const auto plus = perturbed(+h_ang);
    const auto minus = perturbed(-h_ang);
    auto check = [&](const auto& derivative, const auto& high,
                     const auto& low) {
        const xt::xtensor<double, 2> fd = (high - low) / (2.0 * h_bohr);
        auto analytic = xt::view(derivative, atom, axis, xt::all(), xt::all());
        EXPECT_LT(xt::amax(xt::abs(analytic - fd))(), 1e-6);
    };
    check(dp.dS, plus.S, minus.S);
    check(dp.dT, plus.T, minus.T);
    check(dp.dV, plus.V, minus.V);
}

TEST(IntegralDerivatives, AccumulateTwoElectronGradientRepeatsSphericalSum) {
    using namespace cpu::scf;
    internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> p = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            p(i, j) = std::sin(i + j + 0.2);
    xt::xtensor<double, 2> first = xt::zeros<double>({3, 3});
    auto second = first;
    const int previous = omp_get_max_threads();
    omp_set_num_threads(4);
    for (auto* g : {&first, &second})
        accumulate_two_electron_gradient(
            *g, ints.view(), p, {}, {}, MeanFieldType::HF, SpinType::Restricted,
            cpu::xc::XCType::LSDA);
    omp_set_num_threads(previous);
    EXPECT_TRUE(std::equal(first.begin(), first.end(), second.begin()));
}

TEST(IntegralDerivatives,
     AccumulateTwoElectronGradientMatchesOrderedSpinorSum) {
    using namespace cpu::scf;
    const internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> c = xt::zeros<double>({2 * n, 2});
    for (int i = 0; i < 2 * n; ++i) {
        c(i, 0) = std::sin(i + 0.3) / std::sqrt(n);
        c(i, 1) = std::cos(1.3 * i) / std::sqrt(n);
    }
    const SlaterDeterminant det(SlaterDeterminant::Generalized{}, c,
                                {-1.0, -0.5}, {1.0, 1.0}, 2);
    const auto p = det.density();
    const auto d = det.density_total();
    ASSERT_GT(std::abs(p(0, n + 1) - p(1, n)), 1e-4);
    xt::xtensor<double, 2> grad = xt::zeros<double>({3, 3});
    accumulate_two_electron_gradient(grad, ints.view(), d, det,
                                     MeanFieldType::HF, SpinType::Generalized,
                                     cpu::xc::XCType::LSDA);

    // Differentiate the dense spherical ERIs at fixed density. No symmetry
    // factors or derivative recurrence are shared with the tested contraction.
    constexpr double h = 1e-4;
    auto displaced = [&](double step) {
        auto f = water();
        f.span(kAtom_y)[1] += step * units::kBohrInAngstrom;
        return internal::IntegralWorkspace(f, BasisSet::Def2SVP, 0, true).ERI;
    };
    const auto plus = displaced(h), minus = displaced(-h);
    double expected = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                for (int l = 0; l < n; ++l) {
                    double w = d(i, j) * d(k, l);
                    for (int a : {0, n})
                        for (int b : {0, n})
                            w -= p(a + j, b + k) * p(b + l, a + i);
                    expected +=
                        w * (plus(i, j, k, l) - minus(i, j, k, l)) / (4 * h);
                }
    EXPECT_NEAR(grad(1, 1), expected, 1e-8);
}
