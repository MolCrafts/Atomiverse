/// @file tests/cpu/scf/internal/test_integral_derivatives.cpp
/// @brief Unit tests of `cpu::scf::IntegralDerivPack`
///        (cpu/scf/internal/integral_derivatives.h) on a spherical basis
///        (H2O/def2-SVP): the derivative tensors carry the spherical AO
///        dimension, and the analytic dS, dT and dV match central differences. No SCF.

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <omp.h>
#include <stdexcept>

#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "hessian_helpers.h"

using namespace ATV;
using cpu::scf::BasisSet;

namespace
{

cpu::Frame water()
{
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

TEST(IntegralDerivPack, ConstructorRejectsMissingCartesianOwner)
{
    cpu::scf::internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    ints.shell_atom.pop_back();
    EXPECT_THROW((void)cpu::scf::IntegralDerivPack{ints}, std::runtime_error);
}

TEST(IntegralSecondDerivPack, ConstructorRejectsNegativeOwner)
{
    cpu::scf::internal::IntegralWorkspace ints(water(), BasisSet::STO3G);
    ints.shell_atom.front() = -1;
    EXPECT_THROW((void)cpu::scf::IntegralSecondDerivPack{ints}, std::runtime_error);
}

TEST(IntegralDerivatives, PvpNuclearDerivRejectsOwnerPastLastAtom)
{
    cpu::scf::internal::IntegralWorkspace ints(water(), BasisSet::STO3G);
    ints.shell_atom.back() = static_cast<int>(ints.atoms.size());
    EXPECT_THROW(cpu::scf::pvp_nuclear_deriv(ints), std::runtime_error);
}

/// The spherical derivative pack reports spherical AO dimensions —
/// dS/dT/dV collapse to n_sph (24 for H2O/def2-SVP), not n_cart (25).
TEST(IntegralDerivPack, ConstructorUsesSphericalAoDimension)
{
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

/// The analytic derivatives match the matrices used to build
/// the spherical one-electron Hamiltonian (the c2s sandwich is applied
/// correctly to the derivative). Discriminates a correct sandwich from a
/// missing/wrong one; no SCF solve, just three integral-pack builds.
TEST(IntegralDerivPack, ConstructorGivesSphericalOneElectronDerivativesMatchingFiniteDifference)
{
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
    auto check = [&](const auto& derivative, const auto& high, const auto& low) {
        const xt::xtensor<double, 2> fd = (high - low) / (2.0 * h_bohr);
        auto analytic = xt::view(derivative, atom, axis, xt::all(), xt::all());
        EXPECT_LT(xt::amax(xt::abs(analytic - fd))(), 1e-6);
    };
    check(dp.dS, plus.S, minus.S);
    check(dp.dT, plus.T, minus.T);
    check(dp.dV, plus.V, minus.V);
}

TEST(IntegralDerivatives, AccumulateTwoElectronGradientRepeatsSphericalSum)
{
    using namespace cpu::scf;
    internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> p = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            p(i, j) = std::sin(i + j + 0.2);
    }
    xt::xtensor<double, 2> first = xt::zeros<double>({3, 3});
    auto second = first;
    const int previous = omp_get_max_threads();
    omp_set_num_threads(4);
    for (auto* g : {&first, &second})
    {
        accumulate_two_electron_gradient(*g, ints.view(), p, {}, {}, MeanFieldType::HF, SpinType::Restricted,
                                         cpu::xc::XCType::LSDA);
    }
    omp_set_num_threads(previous);
    EXPECT_TRUE(std::equal(first.begin(), first.end(), second.begin()));
}

TEST(IntegralDerivPack, ConstructorDifferentiatesMovingAttractionCenters)
{
    using namespace cpu::scf;
    internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    IntegralDerivPack pack(ints);
    constexpr double h = 1e-5;
    auto potential = [](double dz) {
        auto f = water();
        f.span(kAtom_z)[1] += dz * units::kBohrInAngstrom;
        return internal::IntegralWorkspace(f, BasisSet::Def2SVP).V;
    };
    const auto plus = potential(h);
    const auto minus = potential(-h);
    const auto analytic = xt::view(pack.dV, 1, 2, xt::all(), xt::all());
    EXPECT_LT(xt::amax(xt::abs(analytic - (plus - minus) / (2 * h)))(), 1e-8);
}

TEST(IntegralDerivatives, AccumulateTwoElectronGradientCancelsOneCenterExactly)
{
    using namespace cpu::scf;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 8;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        f.span(key)[0] = 0.;
    f.box = cpu::Box::cubic(50.);
    internal::IntegralWorkspace ints(f, BasisSet::Def2SVP);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> p = xt::ones<double>({n, n});
    xt::xtensor<double, 2> grad = xt::zeros<double>({1, 3});
    accumulate_two_electron_gradient(grad, ints.view(), p, {}, {}, MeanFieldType::HF, SpinType::Restricted,
                                     cpu::xc::XCType::LSDA);
    for (double v : grad)
        EXPECT_EQ(v, 0.);
}

TEST(IntegralDerivatives, AccumulateTwoElectronGradientMatchesDenseContraction)
{
    using namespace cpu::scf;
    internal::IntegralWorkspace ints(water(), BasisSet::STO3G);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> p = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            p(i, j) = std::cos(i + j + 0.3);
    }
    auto energy = [&](double dy) {
        auto f = water();
        f.span(kAtom_y)[1] += dy * units::kBohrInAngstrom;
        internal::IntegralWorkspace displaced(f, BasisSet::STO3G, 0, true);
        const auto& eri = displaced.ERI;
        double e = 0.;
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                for (int k = 0; k < n; ++k)
                {
                    for (int l = 0; l < n; ++l)
                        e += 0.5 * p(i, j) * p(k, l) * (eri(i, j, k, l) - 0.5 * eri(i, k, j, l));
                }
            }
        }
        return e;
    };
    constexpr double h = 1e-4;
    const double fd = (energy(h) - energy(-h)) / (2 * h);
    const int previous = omp_get_max_threads();
    for (int workers : {1, 4})
    {
        omp_set_num_threads(workers);
        xt::xtensor<double, 2> grad = xt::zeros<double>({3, 3});
        accumulate_two_electron_gradient(grad, ints.view(), p, {}, {}, MeanFieldType::HF, SpinType::Restricted,
                                         cpu::xc::XCType::LSDA);
        EXPECT_NEAR(grad(1, 1), fd, 1e-8);
    }
    omp_set_num_threads(previous);
}

TEST(IntegralDerivatives, AccumulateTwoElectronGradientRetainsWeakShellPair)
{
    using namespace cpu::scf;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(50.);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = 0.;
        f.span(kAtom_z)[i] = i * 16. * units::kBohrInAngstrom;
    }
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    // The odd part in P_AB isolates d(AA|AB)/dz_B in the RHF half-trace.
    // PySCF 2.15.1, H2 at 16 Bohr, -mol.intor("int2e_ip1")[2,1,0,0,0].
    xt::xtensor<double, 2> p = {{1., 1.}, {1., 0.}};
    xt::xtensor<double, 2> grad = xt::zeros<double>({2, 3});
    accumulate_two_electron_gradient(grad, ints.view(), p, {}, {}, MeanFieldType::HF, SpinType::Restricted,
                                     cpu::xc::XCType::LSDA);
    const double plus = grad(1, 2);
    p(0, 1) = p(1, 0) = -1.;
    grad.fill(0.);
    accumulate_two_electron_gradient(grad, ints.view(), p, {}, {}, MeanFieldType::HF, SpinType::Restricted,
                                     cpu::xc::XCType::LSDA);
    EXPECT_NEAR((plus - grad(1, 2)) / 2., -2.804598407587943e-11, 1e-17);
}

TEST(IntegralDerivatives, AccumulateTwoElectronGradientMatchesOrderedSpinorSum)
{
    using namespace cpu::scf;
    const internal::IntegralWorkspace ints(water(), BasisSet::Def2SVP);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> c = xt::zeros<double>({2 * n, 2});
    for (int i = 0; i < 2 * n; ++i)
    {
        c(i, 0) = std::sin(i + 0.3) / std::sqrt(n);
        c(i, 1) = std::cos(1.3 * i) / std::sqrt(n);
    }
    const SlaterDeterminant det(SlaterDeterminant::Generalized{}, c, {-1.0, -0.5}, {1.0, 1.0}, 2);
    const auto p = det.density();
    const auto d = det.density_total();
    ASSERT_GT(std::abs(p(0, n + 1) - p(1, n)), 1e-4);
    xt::xtensor<double, 2> grad = xt::zeros<double>({3, 3});
    accumulate_two_electron_gradient(grad, ints.view(), d, det, MeanFieldType::HF, SpinType::Generalized,
                                     cpu::xc::XCType::LSDA);

    // Differentiate the dense spherical ERIs at fixed density. No symmetry
    // factors or derivative recurrence are shared with the tested contraction.
    constexpr double h = 1e-4;
    auto displaced = [&](double step) {
        auto f = water();
        f.span(kAtom_y)[1] += step * units::kBohrInAngstrom;
        return internal::IntegralWorkspace(f, BasisSet::Def2SVP, 0, true).ERI;
    };
    const auto plus = displaced(h);
    const auto minus = displaced(-h);
    double expected = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    double w = d(i, j) * d(k, l);
                    for (int a : {0, n})
                    {
                        for (int b : {0, n})
                            w -= p(a + j, b + k) * p(b + l, a + i);
                    }
                    expected += w * (plus(i, j, k, l) - minus(i, j, k, l)) / (4 * h);
                }
            }
        }
    }
    EXPECT_NEAR(grad(1, 1), expected, 1e-8);
}

// PySCF 2.15.1, hessian_water in Å converted with 1.8897261245650618,
// real harmonics, int1e_ipovlpip and Hessian.hcore_generator()(0,1).
// For these two distinct centers both overlap derivative signs cancel.
TEST(IntegralSecondDerivPack, ConstructorProjectsMixedDerivativesOfPureDAndF)
{
    const auto check = [](BasisSet basis, int i, int j, double overlap, double core) {
        const cpu::scf::internal::IntegralWorkspace ints{atv_test::hessian_water(), basis};
        const cpu::scf::IntegralSecondDerivPack d{ints};
        ASSERT_EQ(d.n_basis, ints.n_basis);
        ASSERT_EQ(d.d2S.shape(5), static_cast<std::size_t>(ints.n_basis));
        EXPECT_NEAR(d.d2S(0, 1, 1, 2, i, j), overlap, 1e-10);
        EXPECT_NEAR(d.d2T(0, 1, 1, 2, j, i) + d.d2V(0, 1, 1, 2, j, i), core, 1e-9);
    };
    // O 3d(z²) and O 4f(m=0), respectively, against the first H 1s.
    check(BasisSet::Def2SVP, 11, 14, -0.08561263931068819, 0.5518154001595765);
    check(BasisSet::Def2TZVP, 27, 31, 0.20148939794575205, -0.9834256011127238);
}

// PySCF 2.15.1, H at 0 and 1 bohr along x, Cartesian primitive
// x^4 exp(-r²/2) at the origin, second nucleus as rinv centre.
// -2 (int1e_ipipprinvp + int1e_ipprinvpip)[xx,0,0] / gto_norm(4,.5)^2.
// Both basis legs move together. Two momentum and two nuclear derivatives
// require degree 12 and seven quadrature roots.
TEST(IntegralSecondDerivPack, ConstructorAccumulatesBothGFunctionsOnOneOwner)
{
    cpu::scf::internal::IntegralWorkspace ints;
    ints.atoms = {{1, {0, 0, 0}}, {1, {1, 0, 0}}};
    ints.n_basis = ints.n_basis_cart = 1;
    const double alpha = 0.5;
    const double coeff = 1.;
    ints.shells = {{1, &alpha, &coeff, {0, 0, 0}, 4, 0}};
    ints.shell_atom = {0};
    EXPECT_EQ(cpu::scf::IntegralSecondDerivPack{ints}.d2W.size(), 0U);
    ints.W = xt::zeros<double>({1, 1});
    const cpu::scf::IntegralSecondDerivPack d{ints};
    constexpr double xx = 14.03759469474087;
    EXPECT_NEAR(d.d2W(0, 0, 0, 0, 0, 0), xx, 1e-10);
    EXPECT_NEAR(d.d2W(1, 0, 1, 0, 0, 0), xx, 1e-10);
    EXPECT_NEAR(d.d2W(0, 0, 1, 0, 0, 0), -xx, 1e-10);
}
