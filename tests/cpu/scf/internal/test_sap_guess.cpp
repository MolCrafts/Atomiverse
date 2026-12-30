/// @file tests/cpu/scf/internal/test_sap_guess.cpp
/// @brief Unit tests of `cpu::scf::internal::SapGuess`
///        (cpu/scf/internal/sap_guess.h): the superposition-of-atomic-
///        potentials guess — symmetric attractive quadrature potential,
///        F = T + V, a hand-computed H-atom element, the aufbau density it
///        implies, and the unsupported-element throw. Single-call math only,
///        no SCF.

#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/sap_data.h"
#include "atomiverse/cpu/scf/internal/sap_guess.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using internal::SapAtomicPotential;
using internal::SapGuess;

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

/// @brief Single H atom at the origin.
cpu::Frame make_h_atom()
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.0;
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

/// @brief Tr(P·S).
double trace_ps(const RealMatrix& P, const RealMatrix& S)
{
    return xt::sum(P * S)(); // both symmetric
}

} // namespace

TEST(SapGuess, ConstructorBuildsSymmetricAttractivePotential)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    const MolecularGrid grid(ints.atoms.data(), static_cast<int>(ints.atoms.size()), GridLevel::SG0, 50, 110);
    SapGuess sg(ints.shells, ints.T, ints.atoms, grid, ints.c2s);

    for (int i = 0; i < ints.n_basis; ++i)
    {
        EXPECT_LT(sg.V(i, i), 0.0) << "attractive on-site potential, AO " << i;
        for (int j = 0; j < ints.n_basis; ++j)
            EXPECT_DOUBLE_EQ(sg.V(i, j), sg.V(j, i));
    }
}

TEST(SapGuess, ConstructorSetsFockToKineticPlusPotential)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    const MolecularGrid grid(ints.atoms.data(), static_cast<int>(ints.atoms.size()), GridLevel::SG0, 50, 110);
    SapGuess sg(ints.shells, ints.T, ints.atoms, grid, ints.c2s);

    // F = T + V exactly.
    for (int i = 0; i < ints.n_basis; ++i)
    {
        for (int j = 0; j < ints.n_basis; ++j)
            EXPECT_DOUBLE_EQ(sg.F(i, j), ints.T(i, j) + sg.V(i, j));
    }
}

TEST(SapGuess, ConstructorMatchesHandQuadratureForHydrogenAtom)
{
    // Single H / STO-3G: one contracted s AO at the nucleus. The quadrature
    // V_00 must match the closed form. With phi^2 = sum_pq d_p d_q
    // exp(-(b_p+b_q) r^2) and the erf-expansion potential
    //   V_H(r) = -(Z + sum_k c_k erf(sqrt(a_k) r)) / r,
    // the integrals are
    //   ∫ e^{-γr²} / r d³r                = 2π/γ,
    //   ∫ e^{-γr²} erf(sqrt(a) r)/r d³r   = (2π/γ)·sqrt(a/(a+γ)).
    cpu::Frame frame = make_h_atom();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    ASSERT_EQ(ints.n_basis, 1);

    const MolecularGrid grid(ints.atoms.data(), 1, GridLevel::SG0, 50, 110);
    SapGuess sg(ints.shells, ints.T, ints.atoms, grid, ints.c2s);

    const native::Shell& sh = ints.shells[0];
    const SapAtomicPotential pot(1);
    const double two_pi = 2.0 * M_PI;
    double v_ref = 0.0;
    for (int p = 0; p < sh.n_prim; ++p)
    {
        for (int q = 0; q < sh.n_prim; ++q)
        {
            const double gamma = sh.alpha[p] + sh.alpha[q];
            const double dd = sh.coeff[p] * sh.coeff[q];
            double term = -static_cast<double>(pot.Z) * two_pi / gamma;
            for (int k = 0; k < pot.n; ++k)
                term -= pot.coeff[k] * (two_pi / gamma) * std::sqrt(pot.alpha[k] / (pot.alpha[k] + gamma));
            v_ref += dd * term;
        }
    }
    EXPECT_NEAR(sg.V(0, 0), v_ref, 1e-6);
}

// Spherical H2O/def2-SVP: the guess has the working dimension and its aufbau
// density holds N electrons; single H/STO-3G: one alpha electron, Tr(PS) = 1.
TEST(SapGuess, ConstructorGivesFockWhoseAufbauDensityHoldsAllElectrons)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::Def2SVP};
    ASSERT_TRUE(ints.spherical());
    const MolecularGrid grid(ints.atoms.data(), static_cast<int>(ints.atoms.size()), GridLevel::SG0, 50, 110);
    SapGuess sg(ints.shells, ints.T, ints.atoms, grid, ints.c2s);
    ASSERT_EQ(static_cast<int>(sg.F.shape()[0]), ints.n_basis);

    internal::EigenSolver eigen;
    internal::DensityBuilder density;
    auto [eig, C] = eigen.step(sg.F, ints.S);
    (void)eig;
    const RealMatrix P = density.step(C, ints.n_occ(), ints.n_basis, 2.0);
    EXPECT_NEAR(trace_ps(P, ints.S), ints.n_electrons, 1e-8);

    cpu::Frame h_frame = make_h_atom();
    internal::IntegralWorkspace h_ints{h_frame, BasisSet::STO3G};
    ASSERT_EQ(h_ints.n_basis, 1);
    const MolecularGrid h_grid(h_ints.atoms.data(), 1, GridLevel::SG0, 50, 110);
    SapGuess h_sg(h_ints.shells, h_ints.T, h_ints.atoms, h_grid, h_ints.c2s);
    internal::EigenSolver h_eigen;
    internal::DensityBuilder h_density;
    auto [h_eig, h_C] = h_eigen.step(h_sg.F, h_ints.S);
    (void)h_eig;
    const RealMatrix h_P = h_density.step(h_C, 1, h_ints.n_basis, 1.0);
    EXPECT_NEAR(trace_ps(h_P, h_ints.S), 1.0, 1e-10);
}

TEST(SapGuess, ConstructorRejectsUnsupportedElement)
{
    cpu::Frame frame = make_h_atom();
    internal::IntegralWorkspace ints{frame, BasisSet::STO3G};
    const MolecularGrid grid(ints.atoms.data(), 1, GridLevel::SG0, 50, 110);
    ints.atoms[0].Z = 200;
    EXPECT_THROW(SapGuess(ints.shells, ints.T, ints.atoms, grid, ints.c2s), std::invalid_argument);
}

// PySCF 2.15.1, make_h2o in Bohr (Å × 1.8897261245650618), Cartesian 6-31G,
// NORMALIZE_GTO=False. After S and the three Hückel matrices, the SAP records
// are get_hcore + hf.make_sap(sapgrasplarge), Q = init_guess_by_sap()/2 and QS.
// The analytic three-center integrals include the nuclear attraction once.
TEST(SapGuess, ConstructorApproachesAnalyticFockAndOccupiedProjector)
{
    cpu::Frame frame = make_h2o();
    internal::IntegralWorkspace ints{frame, BasisSet::Pople631G};
    const auto [metric, eh_f, eh_q, eh_qs, fock, density, projector] =
        atv_test::Reference::load<std::array<RealMatrix, 7>>("hf_guess_631g");
    ASSERT_EQ(ints.n_basis, 13);
    ASSERT_LE(xt::amax(xt::abs(ints.S - metric))(), 1e-12);
    const auto error = [&](GridLevel level, int radial, int angular) {
        const MolecularGrid grid(ints.atoms.data(), 3, level, radial, angular);
        const SapGuess guess(ints.shells, ints.T, ints.atoms, grid, ints.c2s);
        internal::EigenSolver eigen;
        const auto orbitals = eigen.step(guess.F, ints.S);
        const auto q = internal::DensityBuilder{}.step(orbitals.second, ints.n_occ(), ints.n_basis, 1.0);
        return std::max({xt::amax(xt::abs(guess.F - fock))(), xt::amax(xt::abs(q - density))(),
                         xt::amax(xt::abs(xt::linalg::dot(q, ints.S) - projector))()});
    };
    EXPECT_LE(error(GridLevel::Fine, 50, 110), 1e-6);
    const double coarse = error(GridLevel::SG0, 100, 590);
    EXPECT_LE(coarse, 1e-6);
    EXPECT_LT(error(GridLevel::SG0, 150, 770), coarse);
}
