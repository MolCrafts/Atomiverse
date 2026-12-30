/// @file tests/cpu/scf/internal/test_hueckel_guess.cpp
/// @brief Unit tests of `cpu::scf::internal::HueckelGuess`
///        (cpu/scf/internal/hueckel_guess.h): the extended-Hückel guess Fock
///        matrix — VSIP diagonal, Wolfsberg-Helmholz off-diagonal, spherical
///        working dimension, the aufbau density it implies — and the VSIP
///        table range checks. Single-call math only, no SCF.

#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/hueckel_guess.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using internal::HueckelGuess;

namespace
{

/// @brief H2O frame (experimental-ish geometry, Å).
cpu::Frame make_h2o()
{
    cpu::Frame frame(3);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.1173;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 0.0;
    frame.span(kAtom_y)[1] = 0.7572;
    frame.span(kAtom_z)[1] = -0.4692;
    frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[2] = 0.0;
    frame.span(kAtom_y)[2] = -0.7572;
    frame.span(kAtom_z)[2] = -0.4692;
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

/// @brief Tr(P·S).
double trace_ps(const RealMatrix& P, const RealMatrix& S)
{
    return xt::sum(P * S)(); // both symmetric
}

} // namespace

TEST(HueckelGuess, ConstructorPutsVsipOnDiagonal)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    HueckelGuess hg(ints.shells, ints.S, ints.atoms);

    // STO-3G H2O AO order: O 1s, O 2s, O 2p x3, H 1s, H 1s.
    ASSERT_EQ(ints.n_basis, 7);
    const double o_s = HueckelGuess::vsip(8, 0);
    const double o_p = HueckelGuess::vsip(8, 1);
    const double h_s = HueckelGuess::vsip(1, 0);
    const double want[7] = {o_s, o_s, o_p, o_p, o_p, h_s, h_s};
    for (int i = 0; i < 7; ++i)
        EXPECT_DOUBLE_EQ(hg.F(i, i), want[i]) << "AO " << i;
}

TEST(HueckelGuess, ConstructorFillsOffDiagonalByWolfsbergHelmholz)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    HueckelGuess hg(ints.shells, ints.S, ints.atoms);

    const double K = internal::kWolfsbergHelmholz;
    for (int i = 0; i < ints.n_basis; ++i)
    {
        for (int j = 0; j < ints.n_basis; ++j)
        {
            if (i == j)
                continue;
            const double want = 0.5 * K * (hg.F(i, i) + hg.F(j, j)) * ints.S(i, j);
            EXPECT_NEAR(hg.F(i, j), want, 1e-14) << i << "," << j;
        }
    }
    // Symmetry follows from the formula.
    EXPECT_NEAR(hg.F(0, 5), hg.F(5, 0), 0.0);
}

TEST(HueckelGuess, ConstructorUsesSphericalWorkingDimension)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::Def2SVP}; // spherical convention
    ASSERT_TRUE(ints.spherical());
    HueckelGuess hg(ints.shells, ints.S, ints.atoms);
    ASSERT_EQ(static_cast<int>(hg.F.shape()[0]), ints.n_basis);
    // Every diagonal entry is one of the element's tabulated s/p/d VSIPs.
    for (int i = 0; i < ints.n_basis; ++i)
    {
        const double d = hg.F(i, i);
        const bool known = d == HueckelGuess::vsip(8, 0) || d == HueckelGuess::vsip(8, 1) ||
                           d == HueckelGuess::vsip(8, 2) || d == HueckelGuess::vsip(1, 0) ||
                           d == HueckelGuess::vsip(1, 1);
        EXPECT_TRUE(known) << "AO " << i << " diag " << d;
    }
}

TEST(HueckelGuess, ConstructorGivesFockWhoseAufbauDensityHoldsAllElectrons)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    HueckelGuess hg(ints.shells, ints.S, ints.atoms);

    internal::EigenSolver eigen;
    internal::DensityBuilder density;
    auto [eig, C] = eigen.step(hg.F, ints.S);
    (void)eig;
    const RealMatrix P = density.step(C, ints.n_occ(), ints.n_basis, 2.0);
    EXPECT_NEAR(trace_ps(P, ints.S), ints.n_electrons, 1e-8);
}

TEST(HueckelGuess, VsipRejectsUnsupportedElementOrShell)
{
    EXPECT_THROW(HueckelGuess::vsip(19, 0), std::invalid_argument);
    EXPECT_THROW(HueckelGuess::vsip(0, 0), std::invalid_argument);
    EXPECT_THROW(HueckelGuess::vsip(1, 3), std::invalid_argument);
}

TEST(HueckelGuess, ConstructorRejectsElementBeyondVsipTable)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    ints.atoms[0].Z = 105; // beyond the VSIP table
    EXPECT_THROW(HueckelGuess(ints.shells, ints.S, ints.atoms), std::invalid_argument);
}

// PySCF 2.15.1, make_h2o in Bohr (Å × 1.8897261245650618), cartesian 6-31G,
// NORMALIZE_GTO=False. S = get_ovlp, F from Hoffmann (JCP 39, 1397) with
// O s/p and H s = -1.1870032/-0.5438900/-0.4997915 Ha, Kgwh(updated_rule=False).
// hf.eig(F,S), RHF.make_rdm1 / 2 and its product with S give Q and QS.
TEST(HueckelGuess, ConstructorMatchesFullAoFockAndOccupiedProjector)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::Pople631G};
    const auto [metric, fock, density, projector, sap_f, sap_q, sap_qs] =
        atv_test::Reference::load<std::array<RealMatrix, 7>>("hf_guess_631g");
    ASSERT_EQ(ints.n_basis, 13);
    ASSERT_LE(xt::amax(xt::abs(ints.S - metric))(), 1e-12);
    const HueckelGuess guess(ints.shells, ints.S, ints.atoms);
    EXPECT_LE(xt::amax(xt::abs(guess.F - fock))(), 1e-8);
    internal::EigenSolver eigen;
    const auto orbitals = eigen.step(guess.F, ints.S);
    const auto q = internal::DensityBuilder{}.step(orbitals.second, ints.n_occ(), ints.n_basis, 1.0);
    EXPECT_LE(xt::amax(xt::abs(q - density))(), 1e-8);
    EXPECT_LE(xt::amax(xt::abs(xt::linalg::dot(q, ints.S) - projector))(), 1e-8);
}
