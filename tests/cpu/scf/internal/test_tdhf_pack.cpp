/// @file tests/cpu/scf/internal/test_tdhf_pack.cpp
/// @brief Unit tests of `cpu::scf::internal::TDHFPack`
///        (cpu/scf/internal/tdhf_pack.h), the TDA + TDHF/RPA lowest-roots
///        solvers over the OrbitalHessian kernel: dense TDA == A
///        eigenvalues, reduced-form RPA == full nonsymmetric [[A,B],[−B,−A]]
///        spectrum, ω_RPA ≤ ω_TDA, Davidson == dense, the triplet-instability
///        throw and the n_states range check. The KS configuration
///        (exact-exchange fraction + f^xc kernel) is covered on water/STO-3G.
///
/// NO SCF loop runs here (test_orbital_hessian precedent): the H2/STO-3G
/// converged determinant is symmetry-exact in closed form, the larger HF
/// kernel is a deterministic synthetic (fixed LCG seed, no <random>), and
/// the KS reference is the orthonormal core-Hamiltonian determinant of
/// water/STO-3G (one generalized eigensolve).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
#include "atomiverse/cpu/scf/internal/tdhf_pack.h"
#include "atomiverse/cpu/scf/internal/xc_response_kernel.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "fock_build_helpers.h"

using namespace ATV;
using cpu::scf::RealMatrix;
using cpu::scf::RealVector;
using cpu::scf::SlaterDeterminant;
using cpu::scf::internal::Channel;
using cpu::scf::internal::IntegralWorkspace;
using cpu::scf::internal::OrbitalHessian;
using cpu::scf::internal::TDHFPack;
using cpu::scf::internal::XcResponseKernel;

namespace
{

cpu::Frame make_h2(double r_angstrom)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = r_angstrom;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// The symmetry-exact converged H2/STO-3G determinant + its dense AO ERI.
struct H2Reference
{
    SlaterDeterminant det;
    xt::xtensor<double, 4> eri;
};

H2Reference make_h2_reference(double r_angstrom)
{
    auto frame = make_h2(r_angstrom);
    cpu::scf::internal::IntegralWorkspace pack{frame, cpu::scf::BasisSet::STO3G, 0,
                                               /*compute_eri=*/true};
    const double s12 = pack.S(0, 1);
    const double cg = 1.0 / std::sqrt(2.0 * (1.0 + s12));
    const double cu = 1.0 / std::sqrt(2.0 * (1.0 - s12));
    RealMatrix C = xt::zeros<double>({2, 2});
    C(0, 0) = cg;
    C(1, 0) = cg;
    C(0, 1) = cu;
    C(1, 1) = -cu;

    RealMatrix P = xt::zeros<double>({2, 2});
    for (int mu = 0; mu < 2; ++mu)
    {
        for (int nu = 0; nu < 2; ++nu)
            P(mu, nu) = 2.0 * C(mu, 0) * C(nu, 0);
    }
    const RealMatrix F = atv_test::scf::closed_shell_fock(pack, P);

    RealVector eps = xt::zeros<double>({2});
    for (int p = 0; p < 2; ++p)
    {
        double e = 0.0;
        for (int mu = 0; mu < 2; ++mu)
        {
            for (int nu = 0; nu < 2; ++nu)
                e += C(mu, p) * F(mu, nu) * C(nu, p);
        }
        eps(p) = e;
    }

    RealVector occ = xt::zeros<double>({2});
    occ(0) = 1.0;
    return {SlaterDeterminant{C, eps, occ, 1}, pack.ERI};
}

/// Deterministic LCG in [-0.5, 0.5] — no <random>, fully reproducible.
struct Lcg
{
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    double next()
    {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((s >> 11) & 0xFFFFFFFFFFFFFULL) / static_cast<double>(0x10000000000000ULL) - 0.5;
    }
};

/// Synthetic kernel input (test_orbital_hessian precedent): n AOs, no
/// occupied, an 8-fold-symmetric small random "ERI" and a well-gapped ε
/// ladder — diagonally dominant, so both channels stay stable and (A−B)
/// positive definite.
struct Synthetic
{
    SlaterDeterminant det;
    xt::xtensor<double, 4> eri;
};

Synthetic make_synthetic(int n, int no, std::uint64_t seed, double scale)
{
    Lcg rng(seed);
    RealMatrix C = xt::zeros<double>({n, n});
    for (int r = 0; r < n; ++r)
    {
        for (int c = 0; c < n; ++c)
            C(r, c) = rng.next() + (r == c ? 1.0 : 0.0);
    }
    RealVector eps = xt::zeros<double>({static_cast<std::size_t>(n)});
    for (int p = 0; p < n; ++p)
        eps(p) = -1.0 + 0.3 * p;
    RealVector occ = xt::zeros<double>({static_cast<std::size_t>(n)});
    for (int i = 0; i < no; ++i)
        occ(i) = 1.0;

    xt::xtensor<double, 4> raw = xt::zeros<double>({n, n, n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                    raw(i, j, k, l) = scale * rng.next();
            }
        }
    }
    xt::xtensor<double, 4> eri = xt::zeros<double>({n, n, n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    eri(i, j, k, l) = (raw(i, j, k, l) + raw(j, i, k, l) + raw(i, j, l, k) + raw(j, i, l, k) +
                                       raw(k, l, i, j) + raw(l, k, i, j) + raw(k, l, j, i) + raw(l, k, j, i)) /
                                      8.0;
                }
            }
        }
    }
    return {SlaterDeterminant{C, eps, occ, no}, eri};
}

Synthetic chain_ladder(int size, bool coupled)
{
    RealVector energies = xt::zeros<double>({size});
    RealVector occupations = energies;
    xt::xtensor<double, 4> links = xt::zeros<double>({size, size, size, size});
    for (int i = 0; i < 8; ++i)
    {
        energies(i) = -1. - i * 1e-5;
        occupations(i) = 1.;
        for (int a = 8; a < size - 1; ++a)
            links(i, i, a, a + 1) = links(i, i, a + 1, a) = links(a, a + 1, i, i) = links(a + 1, a, i, i) = 0.02;
    }
    if (coupled)
    {
        for (int i = 0; i < 8; ++i)
        {
            for (int a = 8; a < size; ++a)
                links(i, a, i, a) = links(a, i, i, a) = links(i, a, a, i) = links(a, i, a, i) = 0.0001 * (a - 8);
        }
    }
    for (int a = 8; a < size; ++a)
        energies(a) = 0.002 * (a - 8);
    SlaterDeterminant ladder{RealMatrix(xt::eye<double>(size)), energies, occupations, 8};
    return {ladder, links};
}

/// Positive-real eigenvalues of the full nonsymmetric RPA supermatrix
/// [[A, B], [−B, −A]], ascending — the parity anchor for the reduced form.
std::vector<double> full_rpa_spectrum(const OrbitalHessian& h, Channel ch)
{
    const RealMatrix Mp = h.dense_plus(ch);
    const RealMatrix Mm = h.dense_minus(ch);
    const std::size_t n = Mp.shape()[0];
    const RealMatrix A = 0.5 * (Mp + Mm);
    const RealMatrix B = 0.5 * (Mp - Mm);
    xt::xtensor<double, 2> S = xt::zeros<double>({2 * n, 2 * n});
    for (std::size_t r = 0; r < n; ++r)
    {
        for (std::size_t c = 0; c < n; ++c)
        {
            S(r, c) = A(r, c);
            S(r, n + c) = B(r, c);
            S(n + r, c) = -B(r, c);
            S(n + r, n + c) = -A(r, c);
        }
    }
    auto [w, V] = xt::linalg::eig(S); // complex spectrum ±ω
    std::vector<double> pos;
    for (std::size_t i = 0; i < 2 * n; ++i)
    {
        EXPECT_NEAR(w(i).imag(), 0.0, 1e-10) << "full RPA eigenvalue " << i << " is complex";
        if (w(i).real() > 0.0)
            pos.push_back(w(i).real());
    }
    std::ranges::sort(pos);
    EXPECT_EQ(pos.size(), n);
    return pos;
}

cpu::Frame make_water()
{
    cpu::Frame f(3);
    const double y[3] = {0.0, 0.7572, -0.7572};
    const double z[3] = {0.1173, -0.4692, -0.4692};
    const int Z[3] = {8, 1, 1};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_x)[i] = 0.0;
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_atomic_number)[i] = Z[i];
    }
    f.box = cpu::Box::cubic(30.0);
    return f;
}

/// Core-Hamiltonian determinant: Hcore C = S C ε, five doubly occupied.
SlaterDeterminant core_determinant(const IntegralWorkspace& pack)
{
    auto [s, U] = xt::linalg::eigh(pack.S);
    RealMatrix X = U;
    for (std::size_t c = 0; c < s.size(); ++c)
        xt::view(X, xt::all(), c) /= std::sqrt(s(c));
    const RealMatrix Hp = xt::linalg::dot(xt::transpose(X), RealMatrix(xt::linalg::dot(pack.Hcore, X)));
    auto [eps, V] = xt::linalg::eigh(Hp);
    const RealMatrix C = xt::linalg::dot(X, V);
    RealVector occ = xt::zeros<double>({eps.size()});
    for (int i = 0; i < 5; ++i)
        occ(i) = 1.0;
    return SlaterDeterminant{C, RealVector(eps), occ, 5};
}

/// Water/STO-3G with its core determinant and an SG-0 grid: the KS response
/// configuration TDHFPack(h, ch, alpha_hf = 0.2, &B3LYP kernel).
struct Water
{
    cpu::Frame frame = make_water();
    IntegralWorkspace pack{frame, cpu::scf::BasisSet::STO3G, 0,
                           /*compute_eri=*/true};
    SlaterDeterminant det = core_determinant(pack);
    cpu::scf::MolecularGrid grid{pack.view().atoms.data(), 3, cpu::scf::GridLevel::SG0, 50, 110};
    OrbitalHessian hessian{det, pack.ERI};

    [[nodiscard]] XcResponseKernel b3lyp_kernel(Channel ch) const
    {
        return XcResponseKernel{det, pack.view(), cpu::xc::XCType::B3LYP, grid, ch};
    }
};

const Water& water()
{
    static const Water w;
    return w;
}

} // namespace

// n_ov = 1 (H2): the TDA root IS the single element of
// A = ½((A+B)+(A−B)). KS water: the dense TDA root equals the lowest
// eigenvalue of A(α) + K.
TEST(TDHFPack, TdaRootEqualsEigenvalueOfA)
{
    auto ref = make_h2_reference(0.735);
    OrbitalHessian h{ref.det, ref.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const double a00 = 0.5 * (h.dense_plus(ch)(0, 0) + h.dense_minus(ch)(0, 0));
        TDHFPack pack{h, ch};
        const auto roots = pack.tda(1);
        EXPECT_NEAR(roots.omega(0), a00, 1e-14);
        EXPECT_NEAR(std::abs(roots.X(0, 0)), 1.0, 1e-14);
        EXPECT_EQ(roots.Y(0, 0), 0.0);
    }

    const Water& w = water();
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const XcResponseKernel K = w.b3lyp_kernel(ch);
        const TDHFPack dense{w.hessian, ch, 0.2, &K};
        const auto a = dense.tda(3);
        RealMatrix A = w.hessian.dense_A(ch, 0.2) + K.dense();
        auto [e, U] = xt::linalg::eigh(A);
        (void)U;
        EXPECT_NEAR(a.omega(0), e(0), 1e-10);
    }
}

// Check every occupied-virtual component against the independent A±B
// contractions. An eigenvalue-only comparison misses basis permutations.
TEST(TDHFPack, TdaDenseVectorsSatisfyBothSpinKernels)
{
    auto syn = make_synthetic(6, 2, 0x5eedULL, 0.03);
    OrbitalHessian h{syn.det, syn.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const RealMatrix A = 0.5 * (h.dense_plus(ch) + h.dense_minus(ch));
        const auto roots = TDHFPack{h, ch}.tda(h.n_ov());
        for (int s = 0; s < h.n_ov(); ++s)
        {
            const RealVector x = xt::view(roots.X, s, xt::all());
            EXPECT_NEAR(xt::linalg::dot(x, x)(), 1.0, 1e-12);
            const RealVector ax = xt::linalg::dot(A, x);
            for (int p = 0; p < h.n_ov(); ++p)
            {
                EXPECT_NEAR(ax(p), roots.omega(s) * x(p), 1e-12);
                EXPECT_EQ(roots.Y(s, p), 0.0);
            }
        }
    }
}

// Reduced-form RPA vs the full nonsymmetric supermatrix eigenvalues built
// independently here: H2 (n_ov = 1) and the synthetic n = 6, no = 2 kernel
// (n_ov = 8, every root vs the full 16 x 16 spectrum).
TEST(TDHFPack, RpaMatchesFullNonsymmetricSpectrum)
{
    auto ref = make_h2_reference(0.735);
    OrbitalHessian h2{ref.det, ref.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const auto want = full_rpa_spectrum(h2, ch);
        TDHFPack pack{h2, ch};
        const auto roots = pack.rpa(1);
        EXPECT_NEAR(roots.omega(0), want[0], 1e-10);
    }

    auto syn = make_synthetic(6, 2, 0x5eedULL, 0.03);
    OrbitalHessian h{syn.det, syn.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const auto want = full_rpa_spectrum(h, ch);
        TDHFPack pack{h, ch};
        const auto roots = pack.rpa(h.n_ov());
        for (int s = 0; s < h.n_ov(); ++s)
        {
            EXPECT_NEAR(roots.omega(s), want[static_cast<std::size_t>(s)], 1e-10)
                << "channel " << (ch == Channel::singlet ? "singlet" : "triplet") << " root " << s;
        }
    }
}

TEST(TDHFPack, RpaNormalizesAndSatisfiesBothCoupledEquations)
{
    auto syn = make_synthetic(6, 2, 0x5eedULL, 0.03);
    OrbitalHessian h{syn.det, syn.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const auto plus = h.dense_plus(ch);
        const auto minus = h.dense_minus(ch);
        for (int threshold : {0, h.n_ov()})
        {
            TDHFPack pack{h, ch};
            pack.set_dense_threshold(threshold);
            const auto roots = pack.rpa(3);
            for (int s = 0; s < 3; ++s)
            {
                SCOPED_TRACE(::testing::Message() << "threshold " << threshold << " root " << s);
                const RealVector x = xt::view(roots.X, s, xt::all());
                const RealVector y = xt::view(roots.Y, s, xt::all());
                const RealVector p = x + y;
                const RealVector q = x - y;
                EXPECT_GT(xt::linalg::norm(y), 1e-6);
                EXPECT_NEAR(xt::linalg::dot(p, q)(), 1.0, 1e-10);
                const RealVector rp = xt::linalg::dot(plus, p) - roots.omega(s) * q;
                const RealVector rm = xt::linalg::dot(minus, q) - roots.omega(s) * p;
                EXPECT_LT(xt::linalg::norm(rp), 1e-9);
                EXPECT_LT(xt::linalg::norm(rm), 1e-9);
            }
        }
    }
}

// Variational property of dropping B: ω_RPA ≤ ω_TDA root by root (HF H2,
// HF synthetic, KS water).
TEST(TDHFPack, RpaRootsLieBelowTdaRoots)
{
    auto ref = make_h2_reference(0.735);
    OrbitalHessian h2{ref.det, ref.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        TDHFPack pack{h2, ch};
        EXPECT_LE(pack.rpa(1).omega(0), pack.tda(1).omega(0) + 1e-14);
    }
    auto syn = make_synthetic(6, 2, 0x5eedULL, 0.03);
    OrbitalHessian hs{syn.det, syn.eri};
    TDHFPack pack{hs, Channel::singlet};
    const auto rpa = pack.rpa(3);
    const auto tda = pack.tda(3);
    for (int s = 0; s < 3; ++s)
        EXPECT_LE(rpa.omega(s), tda.omega(s) + 1e-14) << "root " << s;

    const Water& w = water();
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const XcResponseKernel K = w.b3lyp_kernel(ch);
        const TDHFPack dense{w.hessian, ch, 0.2, &K};
        const auto a = dense.tda(3);
        const auto c = dense.rpa(3);
        for (int s = 0; s < 3; ++s)
            EXPECT_LE(c.omega(s), a.omega(s) + 1e-9);
    }
}

// Dense (n_ov ≤ threshold) vs matrix-free Davidson (threshold 0):
// synthetic HF kernel (n_ov = 12, parity to 1e-8) and KS water (1e-7).
TEST(TDHFPack, TdaDavidsonMatchesDense)
{
    // Three degenerate gaps. The first coordinate is an exact eigenvector,
    // but the antisymmetric combination of the other two lies lower.
    RealMatrix C = xt::eye<double>(4);
    SlaterDeterminant det{C, RealVector{-1., 0., 0., 0.}, RealVector{1., 0., 0., 0.}, 1};
    xt::xtensor<double, 4> eri = xt::zeros<double>({4, 4, 4, 4});
    for (int a : {1, 2, 3})
    {
        for (int b : {1, 2, 3})
        {
            const double v = a == b ? 0.1 : (a > 1 && b > 1 ? 0.05 : 0.);
            eri(a, 0, b, 0) = eri(0, a, b, 0) = eri(a, 0, 0, b) = eri(0, a, 0, b) = v;
        }
    }
    OrbitalHessian frontier{det, eri};
    TDHFPack one{frontier, Channel::singlet, 0.0};
    one.set_dense_threshold(0);
    EXPECT_NEAR(one.tda(1).omega(0), 1.1, 1e-12);

    // The 1 Ha gap is an exact eigenvector at 1.2 Ha after Coulomb
    // repulsion. The uncoupled 1.01 Ha root lies outside the gap window.
    SlaterDeterminant split{C, RealVector{-1., 0., 0.01, 1.}, RealVector{1., 0., 0., 0.}, 1};
    eri.fill(0.);
    eri(1, 0, 1, 0) = eri(0, 1, 1, 0) = eri(1, 0, 0, 1) = eri(0, 1, 0, 1) = 0.1;
    OrbitalHessian separated{split, eri};
    TDHFPack lowest{separated, Channel::singlet};
    const double dense_root = lowest.tda(1).omega(0);
    EXPECT_NEAR(dense_root, 1.01, 1e-12);
    lowest.set_dense_threshold(0);
    EXPECT_NEAR(lowest.tda(1).omega(0), dense_root, 1e-12);

    auto syn = make_synthetic(7, 3, 0xf00dULL, 0.03); // n_ov = 12
    OrbitalHessian h{syn.det, syn.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        TDHFPack dense{h, ch};
        TDHFPack davidson{h, ch};
        davidson.set_dense_threshold(0);
        const auto td_d = dense.tda(3);
        const auto td_i = davidson.tda(3);
        for (int s = 0; s < 3; ++s)
            EXPECT_NEAR(td_i.omega(s), td_d.omega(s), 1e-8) << "tda root " << s;
    }

    // Coupled rotations require more corrections than the 60-vector
    // workspace. A restart must preserve all four low Ritz pairs.
    auto coupled = make_synthetic(22, 10, 0xf00dULL, 0.01);
    OrbitalHessian large{coupled.det, coupled.eri};
    TDHFPack direct{large, Channel::singlet};
    TDHFPack iterative{large, Channel::singlet};
    iterative.set_dense_threshold(0);
    const auto exact = direct.tda(4);
    const auto restarted = iterative.tda(4);
    for (int s = 0; s < 4; ++s)
        EXPECT_NEAR(restarted.omega(s), exact.omega(s), 1e-8);

    // Eight independent tridiagonal chains. Only the first site of
    // each is seeded, and a product reaches just one further site.
    // The 96-vector cap holds twelve of the twenty sites per chain.
    const auto ladder = chain_ladder(28, false);
    OrbitalHessian cluster{ladder.det, ladder.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        TDHFPack reference{cluster, ch};
        TDHFPack solver{cluster, ch};
        solver.set_dense_threshold(0);
        const auto dense_roots = reference.tda(8);
        const auto davidson_roots = solver.tda(8);
        const RealMatrix A = cluster.dense_A(ch, 1.);
        for (int s = 0; s < 8; ++s)
        {
            EXPECT_NEAR(davidson_roots.omega(s), dense_roots.omega(s), 1e-9);
            double squared = 0.;
            for (int i = 0; i < cluster.n_ov(); ++i)
            {
                double r = -davidson_roots.omega(s) * davidson_roots.X(s, i);
                for (int j = 0; j < cluster.n_ov(); ++j)
                    r += A(i, j) * davidson_roots.X(s, j);
                squared += r * r;
                EXPECT_EQ(davidson_roots.Y(s, i), 0.);
            }
            EXPECT_LT(std::sqrt(squared), 1e-9);
            for (int t = 0; t <= s; ++t)
            {
                double dot = 0.;
                for (int i = 0; i < cluster.n_ov(); ++i)
                    dot += davidson_roots.X(s, i) * davidson_roots.X(t, i);
                EXPECT_NEAR(dot, s == t ? 1. : 0., 1e-12);
            }
        }
    }

    const Water& w = water();
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const XcResponseKernel K = w.b3lyp_kernel(ch);
        const TDHFPack dense{w.hessian, ch, 0.2, &K};
        TDHFPack davidson{w.hessian, ch, 0.2, &K};
        davidson.set_dense_threshold(0);
        const auto a = dense.tda(3);
        const auto b = davidson.tda(3);
        for (int s = 0; s < 3; ++s)
            EXPECT_NEAR(a.omega(s), b.omega(s), 1e-7);
    }
}

TEST(TDHFPack, TdaRejectsUnconvergedFullSpace)
{
    // Deliberately break exchange symmetry. The projected symmetric
    // eigenproblem has a solution, but its residual against A is nonzero.
    RealMatrix C = xt::eye<double>(3);
    SlaterDeterminant det{C, RealVector{-1., 0., 0.}, RealVector{1., 0., 0.}, 1};
    xt::xtensor<double, 4> eri = xt::zeros<double>({3, 3, 3, 3});
    eri(0, 0, 1, 2) = 0.1;
    OrbitalHessian h{det, eri};
    TDHFPack solver{h, Channel::triplet};
    solver.set_dense_threshold(0);
    EXPECT_THROW(static_cast<void>(solver.tda(2)), std::runtime_error);
}

TEST(TDHFPack, RpaDavidsonFindsLowerRootInDisconnectedSector)
{
    // With B=0, the isolated gap 1 is above the lowest eigenvalue
    // of the separate block [[1.1, -0.3], [-0.3, 1.2]].
    RealMatrix C = xt::eye<double>(4);
    SlaterDeterminant det{C, RealVector{-1., 0., .1, .2}, RealVector{1., 0., 0., 0.}, 1};
    xt::xtensor<double, 4> eri = xt::zeros<double>({4, 4, 4, 4});
    eri(0, 0, 2, 3) = eri(0, 0, 3, 2) = eri(2, 3, 0, 0) = eri(3, 2, 0, 0) = .3;
    OrbitalHessian h{det, eri};
    TDHFPack solver{h, Channel::singlet};
    solver.set_dense_threshold(0);
    const auto roots = solver.rpa(1);
    EXPECT_NEAR(roots.omega(0), 1.15 - std::hypot(.05, .3), 1e-12);
    EXPECT_NEAR(roots.X(0, 0), 0., 1e-12);
}

TEST(TDHFPack, RpaDavidsonExpandsSixthModeBeyondInitialSeeds)
{
    // B = 0 and the first 16 gaps seed the projection. Coupling 1 to 17
    // forces an expansion, but only expanding 6 to 18 finds the lowest root.
    constexpr int n = 19;
    RealVector energies = (xt::arange<double>(n) - 1.) * .01;
    energies(0) = -1.;
    RealVector occupations = xt::zeros<double>({n});
    occupations(0) = 1.;
    SlaterDeterminant det{RealMatrix(xt::eye<double>(n)), energies, occupations, 1};
    xt::xtensor<double, 4> eri = xt::zeros<double>({n, n, n, n});
    eri(0, 0, 1, 17) = eri(0, 0, 17, 1) = eri(1, 17, 0, 0) = eri(17, 1, 0, 0) = .02;
    eri(0, 0, 6, 18) = eri(0, 0, 18, 6) = eri(6, 18, 0, 0) = eri(18, 6, 0, 0) = .144;
    OrbitalHessian h{det, eri};
    TDHFPack solver{h, Channel::singlet};
    solver.set_dense_threshold(0);
    const auto roots = solver.rpa(1);

    // [[1.05, -.144], [-.144, 1.17]] has eigenpair (.954, ±(3, 2)/√13).
    EXPECT_NEAR(roots.omega(0), .954, 1e-12);
    const double scale = std::copysign(1. / std::sqrt(13.), roots.X(0, 5));
    RealVector expected = xt::zeros<double>({n - 1});
    expected(5) = 3. * scale;
    expected(17) = 2. * scale;
    for (int a = 0; a < n - 1; ++a)
    {
        EXPECT_NEAR(roots.X(0, a), expected(a), 1e-12);
        EXPECT_NEAR(roots.Y(0, a), 0., 1e-12);
    }
}

TEST(TDHFPack, RpaDavidsonMatchesDense)
{
    auto syn = make_synthetic(7, 3, 0xf00dULL, 0.03); // n_ov = 12
    OrbitalHessian h{syn.det, syn.eri};
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        TDHFPack dense{h, ch};
        TDHFPack davidson{h, ch};
        davidson.set_dense_threshold(0);
        const auto rp_d = dense.rpa(3);
        const auto rp_i = davidson.rpa(3);
        for (int s = 0; s < 3; ++s)
            EXPECT_NEAR(rp_i.omega(s), rp_d.omega(s), 1e-8) << "rpa root " << s;
    }

    // A single action advances at most one site on eight parallel
    // chains. When B vanishes the two retained directions coincide.
    for (bool coupled : {false, true})
    {
        const auto ladder = chain_ladder(40, coupled);
        OrbitalHessian cluster{ladder.det, ladder.eri};
        const auto ch = Channel::singlet;
        TDHFPack reference{cluster, ch};
        TDHFPack solver{cluster, ch};
        solver.set_dense_threshold(0);
        const auto exact = reference.rpa(8);
        const auto roots = solver.rpa(8);
        for (int s = 0; s < 8; ++s)
        {
            EXPECT_NEAR(roots.omega(s), exact.omega(s), 1e-9);
            RealVector x = xt::view(roots.X, s, xt::all());
            RealVector y = xt::view(roots.Y, s, xt::all());
            RealVector p = x + y;
            RealVector q = x - y;
            RealVector rp = cluster.sigma_plus(p, ch) - roots.omega(s) * q;
            RealVector rq = cluster.sigma_minus(q, ch) - roots.omega(s) * p;
            EXPECT_LT(std::sqrt(xt::sum(rp * rp)()), 1e-9);
            EXPECT_LT(std::sqrt(xt::sum(rq * rq)()), 1e-9);
            for (int t = 0; t <= s; ++t)
            {
                EXPECT_NEAR(xt::sum(x * xt::view(roots.X, t, xt::all()) - y * xt::view(roots.Y, t, xt::all()))(),
                            s == t ? 1. : 0., 1e-10);
            }
        }
    }
    const Water& w = water();
    for (Channel ch : {Channel::singlet, Channel::triplet})
    {
        const XcResponseKernel K = w.b3lyp_kernel(ch);
        const TDHFPack dense{w.hessian, ch, 0.2, &K};
        TDHFPack davidson{w.hessian, ch, 0.2, &K};
        davidson.set_dense_threshold(0);
        const auto c = dense.rpa(3);
        const auto d = davidson.rpa(3);
        for (int s = 0; s < 3; ++s)
            EXPECT_NEAR(c.omega(s), d.omega(s), 1e-7);
    }
}

// Stretched H2 beyond the Coulson-Fischer point: ³(A+B) has a negative
// eigenvalue (link 08), so full RPA ω² < 0 → throw.
TEST(TDHFPack, RpaRejectsTripletUnstableKernel)
{
    auto ref = make_h2_reference(1.5);
    OrbitalHessian h{ref.det, ref.eri};
    TDHFPack pack{h, Channel::triplet};
    EXPECT_THROW(static_cast<void>(pack.rpa(1)), std::runtime_error);
}

// Same stretched H2: TDA stays real where RPA throws.
TEST(TDHFPack, TdaStaysFiniteForTripletUnstableKernel)
{
    auto ref = make_h2_reference(1.5);
    OrbitalHessian h{ref.det, ref.eri};
    TDHFPack pack{h, Channel::triplet};
    const auto tda = pack.tda(1);
    EXPECT_TRUE(std::isfinite(tda.omega(0)));
}

TEST(TDHFPack, TdaRejectsNStatesOutOfRange)
{
    auto ref = make_h2_reference(0.735);
    OrbitalHessian h{ref.det, ref.eri}; // n_ov = 1
    TDHFPack pack{h, Channel::singlet};
    EXPECT_THROW(static_cast<void>(pack.tda(0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(pack.tda(2)), std::invalid_argument);
}

TEST(TDHFPack, RpaRejectsNStatesOutOfRange)
{
    auto ref = make_h2_reference(0.735);
    OrbitalHessian h{ref.det, ref.eri}; // n_ov = 1
    TDHFPack pack{h, Channel::singlet};
    EXPECT_THROW(static_cast<void>(pack.rpa(0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(pack.rpa(2)), std::invalid_argument);
}

TEST(TDHFPack, PackExpandsRestrictedTripletInOccupiedMajorOrder)
{
    TDHFPack::Roots roots;
    roots.omega = {1., 2.};
    roots.X = {{1., 2., 3., 4., 5., 6.}, {7., 8., 9., 10., 11., 12.}};
    roots.Y = {{12., 11., 10., 9., 8., 7.}, {6., 5., 4., 3., 2., 1.}};
    cpu::scf::ExcitedStatesResult result;
    result.channel = cpu::scf::ExcitationChannel::triplet;
    roots.pack(result, 2, 3);
    ASSERT_TRUE(result.amplitudes.has_value());
    const auto& [x, y] = *result.amplitudes;
    EXPECT_DOUBLE_EQ(x[0](1, 0, 2), 11. / std::sqrt(2.));
    EXPECT_DOUBLE_EQ(x[1](0, 1, 0), -2. / std::sqrt(2.));
    EXPECT_DOUBLE_EQ(y[0](1, 1, 1), 3. / std::sqrt(2.));
    EXPECT_DOUBLE_EQ(y[1](0, 0, 1), -10. / std::sqrt(2.));
}

TEST(TDHFPack, PackSplitsUnrestrictedRowsWithoutRescaling)
{
    TDHFPack::Roots roots;
    roots.omega = {1., 2.};
    roots.X = {{1., 2., 3., 4., 5.}, {6., 7., 8., 9., 10.}};
    roots.Y = {{10., 9., 8., 7., 6.}, {5., 4., 3., 2., 1.}};
    cpu::scf::ExcitedStatesResult result;
    using cpu::scf::internal::Transition;
    const Transition alpha[] = {{0, 0, 1.}, {0, 1, 1.}};
    const Transition beta[] = {{0, 0, 1.}, {1, 0, 1.}, {2, 0, 1.}};
    roots.pack(result, {2, 1}, {1, 3}, {alpha, beta});
    ASSERT_TRUE(result.amplitudes.has_value());
    const auto& [x, y] = *result.amplitudes;
    EXPECT_EQ(x[0](1, 1, 0), 7.);
    EXPECT_EQ(x[1](0, 0, 2), 5.);
    EXPECT_EQ(y[0](0, 1, 0), 9.);
    EXPECT_EQ(y[1](1, 0, 0), 3.);
    const Transition all[] = {{0, 0, 1.}, {1, 0, 1.}, {2, 0, 1.}, {3, 0, 1.}, {4, 0, 1.}};
    roots.pack(result, {1, 0}, {5, 6}, {all, {}});
    ASSERT_TRUE(result.amplitudes.has_value());
    EXPECT_EQ(result.amplitudes->x[1].shape(), (std::array<std::size_t, 3>{2, 0, 6}));
}

TEST(TDHFPack, PackRestoresSelectedBetaIndicesWithEmptyAlpha)
{
    TDHFPack::Roots roots;
    roots.omega = {1., 2.};
    roots.X = {{1., 2.}, {3., 4.}};
    roots.Y = {{5., 6.}, {7., 8.}};
    const cpu::scf::internal::Transition beta[] = {{2, 0, 1.}, {0, 1, 2.}};
    cpu::scf::ExcitedStatesResult result;
    roots.pack(result, {3, 2}, {2, 3}, {std::span<const cpu::scf::internal::Transition>{}, beta});
    ASSERT_TRUE(result.amplitudes.has_value());
    const auto& [x, y] = *result.amplitudes;
    EXPECT_EQ(xt::sum(xt::abs(x[0]))(), 0.);
    EXPECT_EQ(xt::sum(xt::abs(y[0]))(), 0.);
    EXPECT_EQ(x[1](1, 0, 2), 3.);
    EXPECT_EQ(y[1](0, 1, 0), 6.);
    EXPECT_EQ(x[1](0, 0, 0), 0.);
    EXPECT_EQ(y[1](1, 1, 2), 0.);
}
