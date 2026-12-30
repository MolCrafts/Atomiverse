/// @file tests/cpu/scf/internal/test_complex_ghf.cpp
/// @brief Unit tests of the complex spin-orbital free functions of
///        cpu/scf/internal/complex_ghf.h: the Pauli-block layout of
///        `sigma_dot`, the scalar part of `int1e_spnucsp` against the
///        spin-free pVp matrix, and the X2C-1e hcore of `x2c1e_get_hcore`
///        against pinned PySCF values. No SCF.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>

#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/x2c.h"

using namespace ATV;

namespace
{

cpu::Frame h2()
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.74;
    f.box = cpu::Box::cubic(30.0);
    return f;
}

cpu::Frame h2o()
{
    constexpr double kPi = std::numbers::pi;
    const double r_oh = 0.95;
    const double half = 0.5 * 104.5 * kPi / 180.0;
    const double hx = r_oh * std::sin(half);
    const double hz = r_oh * std::cos(half);
    cpu::Frame f(3);
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[1] = hx;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = hz;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_x)[2] = -hx;
    f.span(kAtom_y)[2] = 0.0;
    f.span(kAtom_z)[2] = hz;
    f.box = cpu::Box::cubic(30.0);
    return f;
}

cpu::scf::internal::ComplexMatrix hcore_x2c(const cpu::Frame& frame)
{
    using namespace cpu::scf;
    internal::IntegralWorkspace pack{frame,
                                     BasisSet::STO3G,
                                     0,
                                     /*compute_eri=*/false,
                                     {},
                                     {},
                                     /*compute_pvp=*/true};
    AtomList atoms{frame, 0};
    ShellList shells{atoms, BasisSet::STO3G};
    const internal::Spnucsp q = internal::int1e_spnucsp(shells, atoms);
    const internal::ComplexMatrix t = internal::block_diag_real(pack.T);
    const internal::ComplexMatrix v = internal::block_diag_real(pack.V);
    const internal::ComplexMatrix s = internal::block_diag_real(pack.S);
    const internal::ComplexMatrix w = internal::sigma_dot(q.x, q.y, q.z, q.s);
    return internal::x2c1e_get_hcore(t, v, w, s, internal::kLightSpeedAU);
}

} // namespace

TEST(ComplexGhf, RealTraceJiRetainsSmallSpinorContributions)
{
    using namespace cpu::scf::internal;
    // The diagonal terms cancel. Each off-diagonal product is 2^-45,
    // less than half an ulp of the leading core contribution.
    auto h = zeros(2, 2);
    auto p = zeros(2, 2);
    h(0, 0) = 1024.;
    h(1, 1) = -1024.;
    h(0, 1) = {0., 0x1p-44};
    h(1, 0) = std::conj(h(0, 1));
    p(0, 0) = p(1, 1) = 1.;
    p(0, 1) = {0., .5};
    p(1, 0) = std::conj(p(0, 1));
    EXPECT_DOUBLE_EQ(real_trace_ji(h, p), 0x1p-44);
}

TEST(ComplexGhf, SigmaDotPlacesScalarAndVectorPartsInPauliBlocks)
{
    using cpu::scf::internal::sigma_dot;
    // Antisymmetric vector part: a symmetric 1x1 is not a cross product
    // and is removed by the Hermitian projection.
    xt::xtensor<double, 2> z = xt::zeros<double>({2, 2});
    xt::xtensor<double, 2> s = xt::zeros<double>({2, 2});
    s(0, 0) = 1.0;
    s(1, 1) = 2.0;
    xt::xtensor<double, 2> a = xt::zeros<double>({2, 2});
    a(0, 1) = 1.0;
    a(1, 0) = -1.0;
    const auto Ws = sigma_dot(z, z, z, s);
    EXPECT_NEAR(Ws(0, 0).real(), 1.0, 0.0);
    EXPECT_NEAR(Ws(3, 3).real(), 2.0, 0.0);
    EXPECT_NEAR(std::abs(Ws(0, 2)), 0.0, 0.0);
    const auto Wz = sigma_dot(z, z, a, z);
    // α0,α1 = i * a_01 = i ; α1,α0 = conj.
    EXPECT_NEAR(Wz(0, 1).imag(), 1.0, 1e-15);
    EXPECT_NEAR(Wz(1, 0).imag(), -1.0, 1e-15);
    EXPECT_NEAR(Wz(0, 0).imag(), 0.0, 1e-15);
    const auto Wx = sigma_dot(a, z, z, z);
    // α0,β1 = i * a_01 = i ; βα partner is the conjugate.
    EXPECT_NEAR(Wx(0, 3).imag(), 1.0, 1e-15);
    EXPECT_NEAR(Wx(3, 0).imag(), -1.0, 1e-15);
    const auto Wy = sigma_dot(z, a, z, z);
    EXPECT_NEAR(Wy(0, 3).real(), 1.0, 1e-15);
    EXPECT_NEAR(Wy(3, 0).real(), 1.0, 1e-15);
}

TEST(ComplexGhf, Int1eSpnucspScalarPartMatchesPvp)
{
    const cpu::Frame frame = h2();
    cpu::scf::internal::IntegralWorkspace pack{frame, cpu::scf::BasisSet::STO3G, 0, false, {}, {}, true};
    cpu::scf::AtomList atoms{frame, 0};
    cpu::scf::ShellList shells{atoms, cpu::scf::BasisSet::STO3G};
    const auto q = cpu::scf::internal::int1e_spnucsp(shells, atoms);
    ASSERT_EQ(q.s.shape(0), pack.W.shape(0));
    double max = 0.0;
    for (int i = 0; i < static_cast<int>(q.s.shape(0)); ++i)
    {
        for (int j = 0; j < static_cast<int>(q.s.shape(1)); ++j)
            max = std::max(max, std::abs(q.s(i, j) - pack.W(i, j)));
    }
    EXPECT_LT(max, 1e-10);
}

TEST(ComplexGhf, Int1eSpnucspAcceptsGAndRejectsAboveOrbitalLimit)
{
    using namespace cpu::scf;
    // A proton at the origin and the unnormalized Cartesian x^4 exp(-r²).
    // -∫ |∇φ|²/r d³r = -4π (3/7 - 2/3 + 5/12) = -5π/7.
    AtomList atoms;
    atoms.atoms.push_back({1, {0., 0., 0.}});
    ShellList shells;
    constexpr double exponent = 1.;
    constexpr double coefficient = 1.;
    shells.n_basis = n_cart_of(4);
    for (int i = 0; i < shells.n_basis; ++i)
        shells.shells.push_back({1, &exponent, &coefficient, {0., 0., 0.}, 4, i});
    const auto q = internal::int1e_spnucsp(shells, atoms);
    EXPECT_NEAR(q.s(0, 0), -5. * std::numbers::pi / 7., 1e-12);
    shells.shells.front().l = kMaxLOrbital + 1;
    EXPECT_THROW(internal::int1e_spnucsp(shells, atoms), std::runtime_error);
}

TEST(ComplexGhf, X2c1eGetHcoreMatchesPyscfForWater)
{
    // PySCF 2.14.0 GHF(mol).x2c1e(); with_x2c.xuncontract = False;
    // H2O STO-3G, r(OH)=0.95 Å, angle 104.5°.
    const auto h = hcore_x2c(h2o());
    constexpr double kH00 = -32.74758842944706;
    constexpr double kImag = 0.0003786885826683635;
    constexpr double kFrob = 56.605333666417344;
    EXPECT_NEAR(h(0, 0).real(), kH00, 2e-6);
    EXPECT_NEAR(h(0, 0).imag(), 0.0, 1e-12);
    double imag = 0.0;
    double frob2 = 0.0;
    const int n = static_cast<int>(h.shape(0));
    EXPECT_EQ(n, 14);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            imag = std::max(imag, std::abs(h(i, j).imag()));
            frob2 += std::norm(h(i, j));
        }
    }
    EXPECT_NEAR(imag, kImag, 1e-8);
    EXPECT_NEAR(std::sqrt(frob2), kFrob, 2e-6);
}

TEST(ComplexGhf, CycleFockAtCoreGuess)
{
    // PySCF 2.15.1, neutral HCl (1.275 Å), Cartesian 6-31G*, contracted
    // X2C-1e, direct GHF energy_tot(init_guess_by_1e()) before any mixing.
    // Norm of get_grad(C, occ, hcore + get_veff(dm)) for the same core orbitals.
    auto frame = h2();
    frame.span(kAtom_atomic_number)[0] = 17;
    frame.span(kAtom_z)[1] = 1.275;
    auto cycle = cpu::scf::internal::complex_ghf_cycle_open(frame, cpu::scf::BasisSet::Pople631Gs, 0, true);
    complex_ghf_cycle_fock(*cycle);
    EXPECT_NEAR(complex_ghf_cycle_energy(*cycle), -454.3657420500783, 1e-8);
    EXPECT_NEAR(complex_ghf_cycle_residual(*cycle), 3.817977159906256, 1e-8);
}

TEST(ComplexGhf, PulayRetainsSmallIndependentErrors)
{
    // Orthogonal equal-norm residuals minimize the constrained norm at (1/2,1/2)
    // even when every Gram element is smaller than machine epsilon.
    using namespace cpu::scf::internal;
    auto a = zeros(2, 2);
    auto b = zeros(2, 2);
    a(0, 0) = 1.;
    b(1, 1) = 1.;
    auto result = zeros(2, 2);
    const std::array<ComplexMatrix, 2> errors{1.e-9 * a, 1.e-9 * b};
    pulay(std::array{a, b}, errors, result);
    EXPECT_NEAR(result(0, 0).real(), .5, 1e-14);
    EXPECT_NEAR(result(1, 1).real(), .5, 1e-14);
}

TEST(HermitianDiis, NextReusesFockAcrossWindowRollover)
{
    using namespace cpu::scf::internal;
    HermitianDiis mixer;
    mixer.reset(10);
    auto f = zeros(10, 10);
    auto p = zeros(10, 10);
    auto s = zeros(10, 10);
    const auto* storage = f.data();
    p(0, 0) = 1.;
    for (int i = 0; i < 10; ++i)
        s(i, i) = 1.;
    // P selects the first orbital. Each coupling gives a distinct orthogonal
    // commutator with squared norm two, hence equal weights on the last eight.
    for (int i = 1; i <= 9; ++i)
    {
        f.fill(0.);
        f(0, i) = {0., 1.};
        f(i, 0) = {0., -1.};
        mixer.next(f, p, s);
        EXPECT_EQ(f.data(), storage);
    }
    EXPECT_EQ(f(0, 1), 0.);
    for (int i = 2; i <= 9; ++i)
    {
        EXPECT_NEAR(f(0, i).imag(), .125, 1e-14);
        EXPECT_EQ(f(i, 0), std::conj(f(0, i)));
    }
}

TEST(HermitianDiis, NextKeepsNewestFockForSingularHistory)
{
    using namespace cpu::scf::internal;
    HermitianDiis mixer;
    mixer.reset(2);
    auto f = zeros(2, 2);
    auto identity = zeros(2, 2);
    identity(0, 0) = identity(1, 1) = 1.;
    // Diagonal Focks commute with P = S = I. The entire Gram block vanishes.
    mixer.next(f, identity, identity);
    f(0, 0) = 3.;
    mixer.next(f, identity, identity);
    EXPECT_EQ(f(0, 0), 3.);
}

TEST(HermitianDiis, NextMixesProjectedCommutatorsInPlace)
{
    using namespace cpu::scf::internal;
    HermitianDiis mixer;
    mixer.reset(3);
    auto f = zeros(3, 3);
    auto error = zeros(3, 3);
    const auto* storage = f.data();
    // Orthogonal skew matrices of squared norms 2 and 8 give weights 4/5 and 1/5.
    f(0, 0) = 1.;
    error(0, 1) = 1.;
    error(1, 0) = -1.;
    mixer.next(f, error);
    f.fill(0.);
    f(1, 1) = 1.;
    error.fill(0.);
    error(0, 2) = 2.;
    error(2, 0) = -2.;
    mixer.next(f, error);
    EXPECT_EQ(f.data(), storage);
    EXPECT_NEAR(f(0, 0).real(), .8, 1e-14);
    EXPECT_NEAR(f(1, 1).real(), .2, 1e-14);
}
