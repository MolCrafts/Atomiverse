/// @file tests/cpu/scf/internal/test_gradient.cpp
/// @brief Unit tests of `cpu::scf::internal::ScfGradient`
///        (cpu/scf/internal/gradient.h): `compute()` on single-atom packs —
///        def2-ECP iodine (semi-numerical dU/dR path) and spherical def2-SVP
///        oxygen (6→5 d sandwich) — where translational invariance forces a
///        zero gradient for any density, and the generalized-spin input
///        check. No SCF solve.
///
/// The ECP energy path is validated by regressions/scf/relativistic; the
/// gradient's binding physics bar (I2 vs pinned PySCF) lives in
/// regressions/scf/ecp_i2_grad.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/internal/gradient.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

using namespace ATV;
using cpu::scf::BasisSet;
using cpu::scf::internal::IntegralWorkspace;

namespace {

/// One atom of atomic number `Z` at the origin in a 50 Å box.
cpu::Frame single_atom(int Z) {
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = Z;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

/// Identity-coefficient determinant with `nocc` occupied orbitals: a garbage
/// density with the right dimensions (translational invariance → 0).
cpu::scf::SlaterDeterminant garbage_determinant(int n, int nocc) {
    cpu::linalg::RealMatrix C = xt::eye<double>(n);
    cpu::linalg::RealVector eps = xt::zeros<double>({std::size_t(n)});
    cpu::linalg::RealVector occ = xt::zeros<double>({std::size_t(n)});
    for (int i = 0; i < nocc; ++i)
        occ(i) = 1.0;
    return cpu::scf::SlaterDeterminant{C, eps, occ, nocc};
}

cpu::scf::internal::ScfGradient make_grad(cpu::scf::SpinType spin) {
    return cpu::scf::internal::ScfGradient{cpu::scf::MeanFieldType::HF,
                                           spin,
                                           cpu::xc::XCType::LSDA,
                                           cpu::scf::GridLevel::SG0,
                                           0,
                                           0,
                                           false,
                                           /*d4=*/false};
}

} // namespace

TEST(ScfGradient, ComputeAtDensityPreservesRestrictedOccupiedRotations) {
    using cpu::linalg::RealMatrix;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50.0);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 2;
    frame.span(kAtom_x)[1] = 1.0;
    const IntegralWorkspace p{frame, BasisSet::STO3G};
    // Both He2 bonding and antibonding orbitals are occupied. Rotating
    // them makes the occupied Fock non-diagonal without changing P or W.
    const double a = 1 / std::sqrt(2 * (1 + p.S(0, 1)));
    const double b = 1 / std::sqrt(2 * (1 - p.S(0, 1)));
    const RealMatrix canonical = {{a, b}, {a, -b}};
    const RealMatrix rotated = {{0.8 * a + 0.6 * b, 0.8 * b - 0.6 * a},
                                {0.8 * a - 0.6 * b, -0.8 * b - 0.6 * a}};
    const RealMatrix fock = {{-1.0, -0.4}, {-0.4, -1.0}};
    const auto rhf = make_grad(cpu::scf::SpinType::Restricted);
    const auto ref =
        rhf.compute_at_density(frame, p, canonical, fock, {}, {}, 0);
    const auto actual =
        rhf.compute_at_density(frame, p, rotated, fock, {}, {}, 0);
    const RealMatrix zero = xt::zeros<double>({2, 2});
    const auto no_pulay =
        rhf.compute_at_density(frame, p, rotated, zero, {}, {}, 0);
    EXPECT_GT(std::abs(ref.forces(0, 0) - no_pulay.forces(0, 0)), 1e-6);
    EXPECT_LT(xt::amax(xt::abs(ref.forces - actual.forces))(), 1e-11);
}

/// I/def2-SVP + def2-ECP (Z_val = 25): the RHF ECP guard is removed (compute
/// runs) and the single-atom gradient is zero — the FD dU/dR displaces shells
/// and ECP center together, so dU is exactly zero here.
TEST(ScfGradient, ComputeGivesZeroForceOnSingleEcpAtom) {
    const cpu::Frame f = single_atom(53); // I
    const IntegralWorkspace p{f, BasisSet::Def2SVP, 0, false, "def2-ECP"};
    ASSERT_TRUE(p.has_ecp);
    const auto det = garbage_determinant(p.n_basis, 12);

    cpu::scf::GradientResult res;
    ASSERT_NO_THROW(
        res =
            make_grad(cpu::scf::SpinType::Restricted).compute(f, p, det, 0.0));
    const double fmax = xt::amax(xt::abs(res.forces))();
    EXPECT_LT(fmax, 1e-8) << "single-atom ECP translational invariance";
}

/// O/def2-SVP (spherical, d shell exercises the 6→5 sandwich): the RHF
/// spherical guard is removed (compute runs) and the single-atom gradient is
/// zero.
TEST(ScfGradient, ComputeGivesZeroForceOnSingleAtomInSphericalBasis) {
    const cpu::Frame f = single_atom(8); // O
    const IntegralWorkspace p{f, BasisSet::Def2SVP};
    ASSERT_TRUE(p.spherical());
    const auto det = garbage_determinant(p.n_basis, 4);

    const auto rhf = make_grad(cpu::scf::SpinType::Restricted);
    cpu::scf::GradientResult res;
    ASSERT_NO_THROW(res = rhf.compute(f, p, det, 0.0));
    double fmax = xt::amax(xt::abs(res.forces))();
    EXPECT_LT(fmax, 1e-8) << "single-atom translational invariance";
}

/// The Generalized (GHF spinor) gradient path input-validates its
/// determinant: a non-spinor (collinear restricted) SlaterDeterminant is
/// rejected with std::invalid_argument, on an ECP pack and on a spherical
/// pack. GHF spinor forces on spherical packs remain a follow-up (no PySCF
/// oracle).
TEST(ScfGradient, ComputeRejectsNonSpinorDeterminantForGeneralizedSpin) {
    {
        const cpu::Frame f = single_atom(53); // I
        const IntegralWorkspace p{f, BasisSet::Def2SVP, 0, false, "def2-ECP"};
        ASSERT_TRUE(p.has_ecp);
        const auto det = garbage_determinant(p.n_basis, 12);
        EXPECT_THROW(
            make_grad(cpu::scf::SpinType::Generalized).compute(f, p, det, 0.0),
            std::invalid_argument);
    }
    {
        const cpu::Frame f = single_atom(8); // O
        const IntegralWorkspace p{f, BasisSet::Def2SVP};
        ASSERT_TRUE(p.spherical());
        const auto det = garbage_determinant(p.n_basis, 4);
        EXPECT_THROW(
            make_grad(cpu::scf::SpinType::Generalized).compute(f, p, det, 0.0),
            std::invalid_argument);
    }
}

// ── ωB97M XC nuclear gradient vs frozen PySCF pins (one fixed-density call) ──
#include "../../../../tools/pyscf_oracle/pins/wb97m_gradient.h"
#include "atomiverse/core/units.h"
#include <algorithm>

namespace wb97m_gradient_test {
using namespace ATV;
using namespace ATV::cpu::scf;

// One fixed-density XC derivative call; no SCF iteration or external engine.
void check(bool restricted) {
    const double* xyz = restricted ? wb97m_gradient::rks_coords_bohr
                                   : wb97m_gradient::uks_coords_bohr;
    const double* density =
        restricted ? wb97m_gradient::rks_density : wb97m_gradient::uks_density;
    const double* reference =
        restricted ? wb97m_gradient::rks_xc : wb97m_gradient::uks_xc;
    cpu::Frame frame(3);
    for (int a = 0; a < 3; ++a) {
        frame.span(kAtom_atomic_number)[a] = a == 0 ? 8 : 1;
        frame.span(kAtom_x)[a] = xyz[3 * a] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[a] = xyz[3 * a + 1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[a] = xyz[3 * a + 2] * units::kBohrInAngstrom;
    }
    frame.box = cpu::Box::cubic(20);
    internal::IntegralWorkspace ints(frame, BasisSet::Def2TZVPPD,
                                     restricted ? 0 : 1);
    const int n = ints.n_basis;
    xt::xtensor<double, 2> pa = xt::zeros<double>({n, n}), pb = pa;
    std::copy_n(density, n * n, pa.data());
    std::copy_n(density + n * n, n * n, pb.data());
    internal::ScfGradient engine(
        MeanFieldType::KS,
        restricted ? SpinType::Restricted : SpinType::Unrestricted,
        cpu::xc::XCType::WB97M, GridLevel::MatchPySCF, 0, 0, false, false);
    const auto gradient = engine.xc_contribution(ints.view(), pa, pb);
    double max_error = 0;
    for (int d = 0; d < 3; ++d) {
        double net = 0;
        for (int a = 0; a < 3; ++a) {
            EXPECT_TRUE(std::isfinite(gradient(a, d)));
            EXPECT_NEAR(gradient(a, d), reference[3 * a + d], 3e-6)
                << a << ',' << d;
            max_error = std::max(
                max_error, std::abs(gradient(a, d) - reference[3 * a + d]));
            net += gradient(a, d);
        }
        EXPECT_NEAR(net, 0, 1e-10); // raw translation balance, no projection
    }
    ::testing::Test::RecordProperty("max_xc_gradient_error",
                                    ::testing::PrintToString(max_error));
}
} // namespace wb97m_gradient_test

TEST(ScfGradient, XcContributionMatchesPySCFWb97mRestricted) {
    wb97m_gradient_test::check(true);
}
TEST(ScfGradient, XcContributionMatchesPySCFWb97mUnrestricted) {
    wb97m_gradient_test::check(false);
}

// On each dimer the other pair is outside the AO radial screen. Inversion
// maps the low-index density panel to the high-index one in reverse order.
TEST(ScfGradient, XcContributionPreservesInversionAcrossScreenedBlocks) {
    using namespace ATV::cpu::scf;
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(80);
    const double x[] = {-16., -15., 15., 16.};
    for (int a = 0; a < 4; ++a) {
        frame.span(kAtom_atomic_number)[a] = 1;
        frame.span(kAtom_x)[a] = x[a];
    }
    IntegralWorkspace ints(frame, BasisSet::STO3G, 0);
    xt::xtensor<double, 2> density = xt::zeros<double>({4, 4});
    density(0, 0) = density(3, 3) = 0.7;
    density(1, 1) = density(2, 2) = 0.3;
    internal::ScfGradient engine(MeanFieldType::KS, SpinType::Restricted,
                                 cpu::xc::XCType::PBE0, GridLevel::MatchPySCF,
                                 0, 0, false, false);
    const auto grad = engine.xc_contribution(ints.view(), density, density);
    EXPECT_GT(std::abs(grad(0, 0)), 1e-5);
    for (int a = 0; a < 2; ++a)
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(grad(a, d), -grad(3 - a, d), 1e-10);
}
