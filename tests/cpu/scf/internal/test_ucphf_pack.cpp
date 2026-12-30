#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/ucphf_pack.h"
#include "atomiverse/cpu/scf/spin_analysis.h"
#include "hessian_helpers.h"
#include "support/reference.h"
#include <array>
#include <gtest/gtest.h>
#include <numeric>
#include <span>
#include <xtensor/containers/xadapt.hpp>

using namespace ATV::cpu::scf;

TEST(UCphfPack, SolveSatisfiesCoupledEquationsForBothSolvers)
{
    internal::IntegralWorkspace pack;
    pack.n_basis = 4;
    pack.S = xt::eye<double>(4);
    pack.ERI = xt::zeros<double>({4, 4, 4, 4});
    // One pair product couples alpha (2,0) and beta (2,0).
    for (int i : {0, 2})
    {
        for (int k : {0, 2})
            pack.ERI(i, 2 - i, k, 2 - k) = .04;
    }
    RealVector energies = {-1., -.4, .2, .8};
    SlaterDeterminant det{pack.S, energies, RealVector{1., 1., 0., 0.}, 2,
                          pack.S, energies, RealVector{1., 0., 0., 0.}, 1};
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 4, 4});
    auto fa = ds;
    auto fb = ds;
    fa(0, 0, 2, 0) = fa(0, 0, 0, 2) = .3;
    fb(0, 1, 2, 0) = fb(0, 1, 0, 2) = .2;
    internal::UCphfPack cp(det, pack, pack.ERI, ds, fa, fb);
    for (int threshold : {0, 256})
    {
        cp.set_dense_threshold(threshold);
        cp.solve();
        EXPECT_EQ(cp.iterations(), threshold ? 0 : 2);
        for (int x = 0; x < 3; ++x)
        {
            RealVector u = xt::zeros<double>({7});
            for (int p = 0; p < 7; ++p)
                u(p) = cp.response()(x, p);
            const auto y = cp.apply_lhs(u);
            for (int p = 0; p < 7; ++p)
                EXPECT_NEAR(y(p), -cp.rhs()(x, p), 1e-12);
            // Invert the (2,0) spin block. Each diagonal is the 1.2 gap plus
            // (20|20), and only twice the Coulomb term connects the spins.
            constexpr double det2 = 1.24 * 1.24 - .08 * .08;
            const double a = x == 0 ? -.3 : 0.;
            const double b = x == 1 ? -.2 : 0.;
            EXPECT_NEAR(u(0), (1.24 * a - .08 * b) / det2, 1e-12);
            EXPECT_NEAR(u(5), (1.24 * b - .08 * a) / det2, 1e-12);
        }
    }
}

// A stationary determinant with a negative orbital gap still has a
// nonsingular response equation. For zero ERIs each spin solves gap*u=-F.
TEST(UCphfPack, SolveResolvesNegativeCurvature)
{
    internal::IntegralWorkspace pack;
    pack.n_basis = 2;
    pack.S = xt::eye<double>(2);
    pack.ERI = xt::zeros<double>({2, 2, 2, 2});
    const SlaterDeterminant det{pack.S, {1., 0.}, {1., 0.}, 1, pack.S, {0., 2.}, {1., 0.}, 1};
    xt::xtensor<double, 4> ds = xt::zeros<double>({1, 3, 2, 2});
    auto fa = ds;
    fa(0, 0, 1, 0) = fa(0, 0, 0, 1) = .25;
    internal::UCphfPack cp(det, pack, pack.ERI, ds, fa, ds);
    cp.set_dense_threshold(0);
    cp.solve();
    EXPECT_NEAR(cp.response()(0, 0), .25, 1e-12);
    EXPECT_DOUBLE_EQ(cp.response()(0, 1), 0.);
}

// PySCF 2.15.1 UHF, MINAO, DIIS(8) from cycle 1, max_cycle=200, no damping.
// Coordinates in Å below and in hessian_water(), multiplied by 1.8897261245650618
// for Bohr input. Cartesian STO-3G conv_tol/grad=1e-12/1e-10, spherical
// def2-SVP 1e-11/1e-8. For each spin store mo_coeff (column-major), mo_energy.
// Compare e_tot, spin_square()[0] and Hessian().kernel().transpose(0,2,1,3)
// in atomic units (response tolerance 1e-12). Only the nuclear response is solved here.
TEST(UCphfPack, HessianMatchesOpenShellMatricesWithCachedAndDirectExchange)
{
    atv_test::Reference orbitals("uhf_hessian_orbitals");
    const auto check = [&](const ATV::cpu::Frame& frame, BasisSet basis, int charge, int beta, double energy,
                           double spin_square, std::span<const double> expected) {
        SCOPED_TRACE(energy);
        const internal::IntegralWorkspace pack{frame, basis, charge, false, {}, {}, false, true};
        RealMatrix ca;
        RealMatrix cb;
        std::vector<double> ea;
        std::vector<double> eb;
        orbitals(ca, ea, cb, eb);
        const int n = pack.n_basis;
        ASSERT_EQ(ea.size(), static_cast<std::size_t>(n));
        ASSERT_EQ(eb.size(), ea.size());
        constexpr int alpha = 5;
        RealVector fa = xt::zeros<double>({n});
        RealVector fb = fa;
        std::fill_n(fa.begin(), alpha, 1.);
        std::fill_n(fb.begin(), beta, 1.);
        const SlaterDeterminant det{ca, xt::adapt(ea), fa, alpha, cb, xt::adapt(eb), fb, beta};
        const RealMatrix pa = det.density(SlaterDeterminant::Spin::alpha);
        const RealMatrix pb = det.density(SlaterDeterminant::Spin::beta);
        // Identify the stationary state using E = Vnn + (Tr[Ph] + sum_occ epsilon)/2.
        const double occupied =
            std::accumulate(ea.begin(), ea.begin() + alpha, 0.) + std::accumulate(eb.begin(), eb.begin() + beta, 0.);
        EXPECT_NEAR(pack.V_nuc + .5 * (xt::sum((pa + pb) * pack.Hcore)() + occupied), energy, 1e-8);
        const double spin = .5 * (alpha - beta);
        EXPECT_NEAR(spin * (spin + 1.) + compute_spin_contamination(ca, cb, pack.S, alpha, beta), spin_square, 1e-8);

        const IntegralDerivPack deriv{pack};
        xt::xtensor<double, 4> dfa = deriv.dT + deriv.dV;
        auto dfb = dfa;
        accumulate_two_electron_fock_derivative_uhf(dfa, dfb, pack, pa, pb);
        // Keep dense ERIs separate. ExactJK always caches a materialized tensor.
        const auto eri = pack.eri_working();
        internal::UCphfPack response(det, pack, eri, deriv.dS, dfa, dfb);
        response.solve();
        for (double mb : {0., 4000.})
        {
            SCOPED_TRACE(mb);
            internal::ExactJK jk;
            jk.prepare(pack, mb);
            ASSERT_EQ(jk.cached(), mb > 0.);
            const auto h = response.hessian(jk);
            ASSERT_EQ(h.size(), expected.size());
            const auto dim = h.shape(0);
            ASSERT_EQ(dim, h.shape(1));
            for (std::size_t i = 0; i < dim; ++i)
            {
                for (std::size_t j = 0; j < dim; ++j)
                {
                    EXPECT_NEAR(h(i, j), expected[i * dim + j], 1e-6) << i << ", " << j;
                    EXPECT_NEAR(h(i, j), h(j, i), 1e-10);
                }
            }
        }
    };

    std::array<double, 81> triplet{};
    std::array<double, 81> neutral{};
    std::array<double, 81> cation{};
    std::array<double, 36> radical{};
    atv_test::Reference cartesian("uhf_cartesian_hessian");
    cartesian(triplet, radical);
    atv_test::Reference spherical("hf_water_svp_hessian");
    spherical(neutral, cation);

    ATV::cpu::Frame ch2(3);
    ch2.span(ATV::kAtom_atomic_number)[0] = 6;
    ch2.span(ATV::kAtom_atomic_number)[1] = ch2.span(ATV::kAtom_atomic_number)[2] = 1;
    ch2.span(ATV::kAtom_x)[1] = 1.;
    ch2.span(ATV::kAtom_x)[2] = -1.;
    ch2.span(ATV::kAtom_z)[1] = ch2.span(ATV::kAtom_z)[2] = .4;
    check(ch2, BasisSet::STO3G, 0, 3, -38.43389947068611, 2.0201757831451683, triplet);

    ATV::cpu::Frame oh(2);
    oh.span(ATV::kAtom_atomic_number)[0] = 8;
    oh.span(ATV::kAtom_atomic_number)[1] = 1;
    oh.span(ATV::kAtom_z)[1] = .97;
    check(oh, BasisSet::STO3G, 0, 4, -74.36266919476726, .7532619423456777, radical);
    check(atv_test::hessian_water(), BasisSet::Def2SVP, 1, 4, -75.56302475608027, .7565164914057974, cation);
}
