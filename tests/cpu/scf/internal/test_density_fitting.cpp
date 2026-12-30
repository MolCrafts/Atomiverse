/// @file tests/cpu/scf/internal/test_density_fitting.cpp
/// @brief Unit tests of `cpu::scf::internal::DensityFitting`
///        (cpu/scf/internal/density_fitting.h): the spherical auxiliary
///        metric against externally pinned PySCF values, metric whitening
///        algebra, and the fitted J/K math on H2/STO-3G — all single
///        calls, NO converged SCF.
///
/// Oracle: PySCF 2.14.0. Every pinned number below records the generating
/// command in the adjacent comment.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/density_fitting.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{

/// Pin comparison: 1e-10 relative for large-magnitude entries, 1e-10
/// absolute below magnitude 1.
void expect_pin(double got, double want, const char* what)
{
    const double tol = 1e-10 * std::max(1.0, std::fabs(want));
    EXPECT_NEAR(got, want, tol) << what;
}

cpu::Frame single_atom_frame(int Z)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = Z;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

cpu::Frame h2_frame(double bond_ang = 0.74)
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = 0.0;
    }
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = bond_ang;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

/// H2/STO-3G at 0.74 Å with the dense ERI tensor, its def2-JKFIT fit and the
/// Hcore-guess density P = 2 C_occ C_occᵀ (n_occ = 1). One Fock-level set-up,
/// no SCF loop.
struct H2Fit
{
    cpu::Frame frame = h2_frame();
    internal::IntegralWorkspace pack{frame, BasisSet::STO3G, 0,
                                     /*compute_eri=*/true};
    internal::DensityFitting df{pack.shells, pack.atoms, AuxBasis::Def2JKFIT};
    RealMatrix C; ///< Hcore-guess MO coefficients.
    RealMatrix P; ///< Hcore-guess total density.

    H2Fit()
    {
        internal::EigenSolver es;
        auto [eig, C_mo] = es.step(pack.Hcore, pack.S);
        C = C_mo;
        internal::DensityBuilder db;
        db.prepare(pack.n_basis);
        P = db.step(C, pack.n_occ(), pack.n_basis, 2.0);
    }
};

/// max_ij |A_ij − B_ij| over the n × n block.
double max_abs_diff(const RealMatrix& A, const RealMatrix& B, int n)
{
    double d = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            d = std::max(d, std::fabs(A(i, j) - B(i, j)));
    }
    return d;
}

} // namespace

// ── Spherical auxiliary metric of one O atom vs PySCF (spherical!).
//
// Oracle command (PySCF 2.14.0):
//   auxmol = gto.M(atom=[['O',(0,0,0)]], basis='def2-universal-jkfit',
//                  unit='Bohr', cart=False)
//   V = auxmol.intor('int2c2e')      # 77 × 77
// This exercises the WHOLE aux chain — static table, g 2-center Rys
// integrals, Cartesian→spherical g transform, and the self-normalized
// aux c2s — against PySCF's spherical convention with no rescaling.
TEST(DensityFitting, MetricMatchesPyscfSphericalMetricOfOxygen)
{
    cpu::Frame f = single_atom_frame(8);
    internal::IntegralWorkspace pack{f, BasisSet::STO3G};
    internal::DensityFitting df(pack.shells, pack.atoms, AuxBasis::Def2JKFIT);

    ASSERT_EQ(df.n_aux(), 77);
    const auto& V = df.metric();
    expect_pin(V(0, 0), 0.23898023697375873, "V(0,0) s-block");
    expect_pin(V(1, 1), 1.0642468658053135, "V(1,1) s-block");
    expect_pin(V(2, 2), 2.032478556391978, "V(2,2) s-block");
    expect_pin(V(0, 1), 0.4536856867011053, "V(0,1) s-block");
    // g block: the last 9 diagonal entries are m-degenerate on a bare
    // atom — all equal 0.8244931499348 (PySCF prints them equal to
    // ~1e-13; compare each at the pin tolerance).
    for (int m = 0; m < 9; ++m)
        expect_pin(V(68 + m, 68 + m), 0.8244931499348261, "V g-block diag");
}

// ── Whitening algebra: W·V·Wᵀ = I to 1e-12. ──────────────────────────
TEST(DensityFitting, VInvSqrtWhitensMetricToIdentity)
{
    cpu::Frame f = h2_frame();
    internal::IntegralWorkspace pack{f, BasisSet::STO3G};
    internal::DensityFitting df(pack.shells, pack.atoms, AuxBasis::Def2JKFIT);

    const auto& V = df.metric();
    const auto& W = df.v_inv_sqrt();
    const RealMatrix I_test = xt::linalg::dot(W, RealMatrix(xt::linalg::dot(V, xt::transpose(W))));
    const int n = df.n_aux();
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const double want = (i == j) ? 1.0 : 0.0;
            EXPECT_NEAR(I_test(i, j), want, 1e-12) << "W·V·Wᵀ deviates at (" << i << "," << j << ")";
        }
    }
}

// ── Fitted J/K vs dense exact J/K on H2/STO-3G (single Fock-level
//    calls — no SCF loop). Documented fit-error bounds: with the
//    def2-universal-jkfit auxiliary basis PySCF measures
//    ‖ΔJ‖∞ = 3.11e-5 Ha and ‖ΔK‖∞ = 2.99e-5 Ha for the Hcore-guess
//    density of H2/STO-3G at 0.74 Å (mf.get_jk vs df.DF(...).get_jk).
//    The engine fits in the identical auxiliary span, so the same
//    magnitude must appear here; the asserted ceiling 2e-4 Ha is that
//    measurement with an order-of-safety margin, and a floor check
//    keeps the test honest (a bitwise-equal "fit" would mean the dense
//    path was silently substituted). ────────────────────────────────

// The fitted 4-index tensor itself must reproduce the dense ERIs to
// fit accuracy: (μν|λσ)_fit = Σ_P B_{μν,P} B_{λσ,P}.
TEST(DensityFitting, BTensorReproducesDenseEriToFitAccuracy)
{
    const H2Fit h2;
    const auto& B = h2.df.b_tensor();
    const int n = h2.pack.n_basis;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    double v = 0.0;
                    for (int p = 0; p < h2.df.n_aux(); ++p)
                        v += B(i * n + j, p) * B(k * n + l, p);
                    EXPECT_NEAR(v, h2.pack.ERI(i, j, k, l), 2e-4) << "fitted (" << i << j << "|" << k << l << ")";
                }
            }
        }
    }
}

// Dense exact J from the stored ERI tensor (chemist notation):
//   J_kl = Σ_ij (ij|kl) P_ji.
TEST(DensityFitting, JFittedMatchesDenseJWithinFitError)
{
    const H2Fit h2;
    const std::vector<std::size_t> ax01{0, 1};
    const std::vector<std::size_t> ax10{1, 0};
    const RealMatrix J_exact = xt::linalg::tensordot(h2.pack.ERI, h2.P, ax01, ax10);
    const RealMatrix J_fit = h2.df.j_fitted(h2.P);
    const double dj = max_abs_diff(J_fit, J_exact, h2.pack.n_basis);
    EXPECT_LT(dj, 2e-4) << "‖J_fit − J_exact‖∞ beyond the documented bound";
    EXPECT_GT(dj, 1e-9) << "suspiciously exact J fit (dense path leak?)";
}

// Coulomb-metric factorization (Vahtras et al., Chem. Phys. Lett. 213,
// 514, 1993). Contract the full AO tensor with a nonsymmetric probe to
// distinguish the two orientations, including on a p-shell diagonal block.
TEST(DensityFitting, JFittedMatchesFullPairContractionWithScreenedRows)
{
    auto frame = h2_frame(20.0);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 8;
    internal::IntegralWorkspace pack{frame, BasisSet::STO3G};
    internal::DensityFitting df(pack.shells, pack.atoms, AuxBasis::Def2JKFIT);
    const int n = df.n_ao();
    const auto& factors = df.b_tensor();
    RealMatrix probe = RealMatrix::from_shape({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            probe(i, j) = std::cos(0.7 * i + 0.3 * j);
    }
    const auto actual = df.j_fitted(probe);
    RealMatrix expected = xt::zeros<double>({n, n});
    for (int q = 0; q < df.n_aux(); ++q)
    {
        double gamma = 0.0;
        for (int ij = 0; ij < n * n; ++ij)
            gamma += factors(ij, q) * probe(ij / n, ij % n);
        for (int ij = 0; ij < n * n; ++ij)
            expected(ij / n, ij % n) += factors(ij, q) * gamma;
    }
    EXPECT_LT(max_abs_diff(actual, expected, n), 1e-12);
}

// PySCF 2.15.1, four H on x in Bohr at x_ang * 1.8897261245650618,
// STO-3G, df.DF(mol, auxbasis="def2-universal-jkfit").get_jk(
// np.arange(1.,17.).reshape(4,4)/16, hermi=0, with_k=False)[0] in Ha.
TEST(DensityFitting, JFittedSumsBothDensityOrientationsAndLeavesScreenedPairsZero)
{
    cpu::Frame f(4);
    const double x[] = {0.0, 0.74, 20.0, 20.74};
    RealMatrix density = RealMatrix::from_shape({4, 4});
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = 0.0;
        for (int j = 0; j < 4; ++j)
            density(i, j) = (4 * i + j + 1) / 16.0;
    }
    f.box = cpu::Box::cubic(50.0);
    const AtomList atoms(f);
    const ShellList basis(atoms, BasisSet::STO3G, /*normalize_sto3g=*/true);
    internal::DensityFitting df(basis.shells, atoms.atoms, AuxBasis::Def2JKFIT);
    const RealMatrix J = df.j_fitted(density);
    const double expected[][4] = {{0.529288582463911, 0.3735258512880786, 0, 0},
                                  {0.3735258512880786, 0.5959297049816712, 0, 0},
                                  {0, 0, 1.8724162201292696, 1.265228050940661},
                                  {0, 0, 1.265228050940661, 1.9356008367257633}};
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
            expect_pin(J(i, j), expected[i][j], "fitted Coulomb");
    }
}

// Dense exact K from the stored ERI tensor (chemist notation):
//   K_il = Σ_jk (ij|kl) P_jk.
TEST(DensityFitting, KFittedFromDensityMatchesDenseKWithinFitError)
{
    const H2Fit h2;
    const std::vector<std::size_t> ax12{1, 2};
    const std::vector<std::size_t> ax01{0, 1};
    const RealMatrix K_exact = xt::linalg::tensordot(h2.pack.ERI, h2.P, ax12, ax01);
    const RealMatrix K_fit = h2.df.k_fitted_from_density(h2.P);
    const double dk = max_abs_diff(K_fit, K_exact, h2.pack.n_basis);
    EXPECT_LT(dk, 2e-4) << "‖K_fit − K_exact‖∞ beyond the documented bound";
    EXPECT_GT(dk, 1e-9) << "suspiciously exact K fit (dense path leak?)";
}

// Route consistency: the B half-transform on C_occ√2 must agree with
// the density-eigendecomposition route to solver precision.
TEST(DensityFitting, KFittedMatchesDensityRouteOnOccupiedOrbitals)
{
    const H2Fit h2;
    const auto& pack = h2.pack;
    const RealMatrix K_fit = h2.df.k_fitted_from_density(h2.P);
    RealMatrix C_occ =
        xt::zeros<double>({static_cast<std::size_t>(pack.n_basis), static_cast<std::size_t>(pack.n_occ())});
    for (int i = 0; i < pack.n_basis; ++i)
    {
        for (int o = 0; o < pack.n_occ(); ++o)
            C_occ(i, o) = std::numbers::sqrt2 * h2.C(i, o);
    }
    const RealMatrix K_half = h2.df.k_fitted(C_occ);
    for (int i = 0; i < pack.n_basis; ++i)
    {
        for (int j = 0; j < pack.n_basis; ++j)
        {
            EXPECT_NEAR(K_half(i, j), K_fit(i, j), 1e-11)
                << "k_fitted(C_occ) vs k_fitted_from_density(P) at (" << i << "," << j << ")";
        }
    }
}

// ── Indefinite density: the signed single-pass level-3 exchange equals the
//    literal fitted contraction K_il = Σ_P Σ_jk B^P_ij P_jk B^P_kl (water,
//    def2-SVP: d shells, Cartesian engine AOs). ────────────────────────
TEST(DensityFitting, KFittedFromDensityMatchesLiteralContractionOfIndefiniteDensity)
{
    // A distant O adds a partial AO tile with screened water pairs.
    // The indefinite density still couples both fragments in exchange.
    cpu::Frame f(4);
    const int z[] = {8, 1, 1, 8};
    const double xyz[][3] = {{0, 0, 0.1173}, {0, 0.7572, -0.4692}, {0, -0.7572, -0.4692}, {12, 0, 0}};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_atomic_number)[i] = z[i];
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }
    f.box = cpu::Box::cubic(30);
    internal::IntegralWorkspace pack{f, BasisSet::Def2SVP};
    internal::DensityFitting df(pack.shells, pack.atoms, AuxBasis::Def2JKFIT);
    const int n = df.n_ao();
    RealMatrix P = xt::zeros<double>({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            P(i, j) = std::cos(0.7 * i + 0.3 * j) + std::cos(0.7 * j + 0.3 * i);
    }
    const auto& B = df.b_tensor();
    RealMatrix Kref = xt::zeros<double>({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    std::vector<double> T(static_cast<std::size_t>(n) * n);
    for (int a = 0; a < df.n_aux(); ++a)
    {
        for (int i = 0; i < n; ++i)
        {
            for (int k = 0; k < n; ++k)
            {
                double v = 0.0;
                for (int j = 0; j < n; ++j)
                    v += B(i * n + j, a) * P(j, k);
                T[static_cast<std::size_t>(i) * n + k] = v;
            }
        }
        for (int i = 0; i < n; ++i)
        {
            for (int l = 0; l < n; ++l)
            {
                double v = 0.0;
                for (int k = 0; k < n; ++k)
                    v += T[static_cast<std::size_t>(i) * n + k] * B(k * n + l, a);
                Kref(i, l) += v;
            }
        }
    }
    const RealMatrix K = df.k_fitted_from_density(P);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            EXPECT_NEAR(K(i, j), Kref(i, j), 1e-10) << i << "," << j;
    }
}

// ── Near-singular auxiliary metric throws (two H at 1e-7 Å duplicate
//    every auxiliary function → Cholesky pivot collapse). ─────────────
TEST(DensityFitting, ConstructorRejectsNearSingularMetric)
{
    cpu::Frame f = h2_frame(1e-7);
    internal::IntegralWorkspace pack{f, BasisSet::STO3G};
    EXPECT_THROW(internal::DensityFitting(pack.shells, pack.atoms, AuxBasis::Def2JKFIT), std::runtime_error);
}

// PySCF 2.15.1, STO-3G, def2-universal-jkfit, coordinates in Å multiplied
// by 1.8897261245650618. Occupy the lowest generalized Hcore eigenvectors.
// For each atom, contract twice the atom's AO rows of Gradients.get_veff
// with the density and add veff.aux (auxbasis_response=True), in Ha/Bohr.
TEST(DensityFitting, JkGradientRestrictedAndEqualSpinH2)
{
    const H2Fit h2;
    const RealMatrix occ = xt::view(h2.C, xt::all(), xt::range(0, 1));
    for (const RealMatrix* beta : {static_cast<const RealMatrix*>(nullptr), &occ})
    {
        const auto g = h2.df.jk_gradient(h2.pack, occ, beta);
        for (int d = 0; d < 3; ++d)
        {
            const double expected = d == 2 ? 0.38248854643408914 : 0.0;
            expect_pin(g(0, d), expected, "H2 first");
            expect_pin(g(1, d), -expected, "H2 second");
        }
    }
}

TEST(DensityFitting, JkGradientEmptyBetaTripletH2)
{
    const H2Fit h2;
    const RealMatrix empty;
    const auto g = h2.df.jk_gradient(h2.pack, h2.C, &empty);
    for (int d = 0; d < 3; ++d)
    {
        const double expected = d == 2 ? -0.2691948615352091 : 0.0;
        expect_pin(g(0, d), expected, "triplet first");
        expect_pin(g(1, d), -expected, "triplet second");
    }
}

TEST(DensityFitting, JkGradientUnequalSpinsH3)
{
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(50.0);
    constexpr double xyz[][3] = {{0.02, 0.04, 0.07}, {0.69, -0.18, 0.31}, {-0.27, 0.91, 0.4}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    internal::IntegralWorkspace pack{frame, BasisSet::STO3G};
    internal::DensityFitting df{pack.shells, pack.atoms, AuxBasis::Def2JKFIT};
    internal::EigenSolver solver;
    const auto [eps, C] = solver.step(pack.Hcore, pack.S);
    const RealMatrix alpha = xt::view(C, xt::all(), xt::range(0, 2));
    const RealMatrix beta = xt::view(C, xt::all(), xt::range(0, 1));
    const auto g = df.jk_gradient(pack, alpha, &beta);
    constexpr double expected[][3] = {{0.29422457971105204, 0.14165822931153302, 0.23882651510605413},
                                      {-0.3082838941394624, 0.04059705600318119, -0.14438359397172013},
                                      {0.014059314428410219, -0.18225528531471424, -0.09444292113433402}};
    for (int i = 0; i < 3; ++i)
    {
        for (int d = 0; d < 3; ++d)
            expect_pin(g(i, d), expected[i][d], "H3 doublet");
    }
}
