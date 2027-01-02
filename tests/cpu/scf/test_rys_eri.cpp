/// @file tests/cpu/scf/test_rys_eri.cpp
/// @brief Unit tests of the free functions of cpu/scf/rys_eri.h:
///        `native::rys_eri_block`, `native::rys_eri_block_deriv`,
///        `native::rys_eri_erf_block` and `native::rys_eri_erf_block_deriv`.
///
/// - `rys_eri_block` is cross-checked against the McMurchie–Davidson dense
///   tensor (`internal::IntegralWorkspace` ERI) and the scalar `native::eri`,
///   for every shell order (canonicalisation swaps), accumulation into the
///   output buffer, thread determinism, and l = 4 (g) two- and three-center
///   blocks against PySCF pins.
/// - `rys_eri_block_deriv` is finite-differenced against `rys_eri_block` at
///   shifted shell centres (h = 1e-4) for every l-combination up to (dd|dd)
///   and every derivative centre, including the non-canonical swap paths.
/// - `rys_eri_erf_block` / `rys_eri_erf_block_deriv` (range-separated erf
///   Coulomb) reduce to the bare kernels at omega = 0, match PySCF/libcint
///   pins, match finite differences and reject invalid parameters.
///
/// g-shell normalization note (PySCF pins of the GShell tests): the engine's
/// shared Cartesian g normalization `phys_norm_g(α) = (2α/π)^{3/4}(4α)²`
/// differs from PySCF's shared cart norm by the α-INDEPENDENT amplitude ratio
///   s_g = 8.671834327921664
/// (derived from mol.intor('int1e_ovlp', cart=True) on a single-primitive
/// g shell: s_g = phys_norm_g(α) / sqrt(S_xxxx / <x⁴e^{-αr²}|x⁴e^{-αr²}>);
/// s = 1 for l = 0). The pins are PySCF integrals rescaled once by the
/// product of the per-shell factors — recorded post-scale, so the tests
/// compare raw engine output. Pins are checked to 1e-10 relative.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "support/reference.h"

#include <omp.h>

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{

/// @brief Build a 3-atom water frame (C2v, OH ≈ 0.96 Å).
cpu::Frame make_water()
{
    cpu::Frame f(3);
    f.span(ATV::kAtom_x)[0] = 0.0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_x)[1] = 0.7572;
    f.span(ATV::kAtom_y)[1] = 0.5859;
    f.span(ATV::kAtom_z)[1] = 0.0;
    f.span(ATV::kAtom_x)[2] = -0.7572;
    f.span(ATV::kAtom_y)[2] = 0.5859;
    f.span(ATV::kAtom_z)[2] = 0.0;
    f.span(ATV::kAtom_atomic_number)[0] = 8;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.span(ATV::kAtom_atomic_number)[2] = 1;
    f.span(ATV::kAtom_mass)[0] = 15.999;
    f.span(ATV::kAtom_mass)[1] = 1.008;
    f.span(ATV::kAtom_mass)[2] = 1.008;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

/// @brief Build a carbon monoxide frame.
cpu::Frame make_co()
{
    cpu::Frame f(2);
    f.span(ATV::kAtom_x)[0] = 0.0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_x)[1] = 1.128;
    f.span(ATV::kAtom_y)[1] = 0.0;
    f.span(ATV::kAtom_z)[1] = 0.0;
    f.span(ATV::kAtom_atomic_number)[0] = 6;
    f.span(ATV::kAtom_atomic_number)[1] = 8;
    f.span(ATV::kAtom_mass)[0] = 12.011;
    f.span(ATV::kAtom_mass)[1] = 15.999;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

/// @brief Compute the full (ij|kl) ERI tensor via native::rys_eri_block.
///
/// Loops every shell-block quartet (no canonical ordering / no
/// screening). This is for test convenience only — the production
/// Fock build uses the screened, canonical path.
xt::xtensor<double, 4> build_eri_via_rys(const ShellBlockPairList& sp)
{
    int n = sp.n_basis;
    xt::xtensor<double, 4> ERI = xt::zeros<double>({static_cast<std::size_t>(n), static_cast<std::size_t>(n),
                                                    static_cast<std::size_t>(n), static_cast<std::size_t>(n)});

    const int nb = static_cast<int>(sp.blocks.size());
    for (int bi = 0; bi < nb; ++bi)
    {
        const auto& Bi = sp.blocks[bi];
        for (int bj = 0; bj < nb; ++bj)
        {
            const auto& Bj = sp.blocks[bj];
            if (Bi.l < Bj.l)
                continue; // rys_eri_block requires li >= lj
            for (int bk = 0; bk < nb; ++bk)
            {
                const auto& Bk = sp.blocks[bk];
                for (int bl = 0; bl < nb; ++bl)
                {
                    const auto& Bl = sp.blocks[bl];
                    if (Bk.l < Bl.l)
                        continue;

                    const int na = Bi.n_cart;
                    const int nb_c = Bj.n_cart;
                    const int nc = Bk.n_cart;
                    const int nd = Bl.n_cart;
                    std::vector<double> buf(static_cast<std::size_t>(na) * nb_c * nc * nd, 0.0);
                    native::rys_eri_block(Bi, Bj, Bk, Bl, buf.data());

                    // Canonical call populates (ia,ib,ic,id). Use
                    // (ab|cd) = (ba|cd) = (ab|dc) = (ba|dc) (8-fold
                    // symmetry) to fill the three swapped orderings —
                    // those quartets are otherwise skipped by the
                    // li<lj / lk<ll guards above.
                    for (int ia = 0; ia < na; ++ia)
                    {
                        for (int ib = 0; ib < nb_c; ++ib)
                        {
                            for (int ic = 0; ic < nc; ++ic)
                            {
                                for (int id = 0; id < nd; ++id)
                                {
                                    const double v = buf[((ia * nb_c + ib) * nc + ic) * nd + id];
                                    const int ai = Bi.ao_start + ia;
                                    const int aj = Bj.ao_start + ib;
                                    const int ak = Bk.ao_start + ic;
                                    const int al = Bl.ao_start + id;
                                    ERI(ai, aj, ak, al) = v;
                                    ERI(aj, ai, ak, al) = v;
                                    ERI(ai, aj, al, ak) = v;
                                    ERI(aj, ai, al, ak) = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return ERI;
}

/// @brief Fetch the (ij|kl) entry from a dense 4-index tensor.
inline double eri_at(const xt::xtensor<double, 4>& T, int i, int j, int k, int l) { return T(i, j, k, l); }

void compare_tensors(const xt::xtensor<double, 4>& a, const xt::xtensor<double, 4>& b, double tol, const char* label)
{
    const int n = static_cast<int>(a.shape()[0]);
    int bad = 0;
    double worst = 0.0;
    int wi = -1;
    int wj = -1;
    int wk = -1;
    int wl = -1;

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    double diff = std::abs(eri_at(a, i, j, k, l) - eri_at(b, i, j, k, l));
                    if (diff > worst)
                    {
                        worst = diff;
                        wi = i;
                        wj = j;
                        wk = k;
                        wl = l;
                    }
                    if (diff > tol)
                        ++bad;
                }
            }
        }
    }
    EXPECT_EQ(bad, 0) << label << " — " << bad << " ERI elements exceed " << tol << " (worst=" << worst << " at (" << wi
                      << "," << wj << "," << wk << "," << wl << "): a=" << eri_at(a, wi, wj, wk, wl)
                      << " b=" << eri_at(b, wi, wj, wk, wl) << ")";
}

// ── Finite-difference helpers for rys_eri_block_deriv ─────────────────

namespace fdiff
{

using namespace ATV::cpu::scf::native;

struct PrimShell
{
    int l;
    int cart; ///< For l=1, pick one cart component; 0 otherwise.
    double alpha[3];
    double coeff[3];
    int n_prim;
    double center[3];
};

/// Convert the plain description into a `ShellBlock` for the Rys engine.
/// `ShellBlock::coeff` is pointer-into-buffer; we keep the underlying
/// vectors in the test closure.
ShellBlock make_shell_block(const PrimShell& s)
{
    ShellBlock b{};
    b.n_prim = s.n_prim;
    b.alpha = s.alpha;
    b.coeff = s.coeff;
    b.center[0] = s.center[0];
    b.center[1] = s.center[1];
    b.center[2] = s.center[2];
    b.l = s.l;
    b.n_cart = (s.l + 1) * (s.l + 2) / 2;
    b.ao_start = 0;
    return b;
}

/// Compute the full integral block `(A B | C D)` via rys_eri_block.
std::vector<double> eri_block(const PrimShell& A, const PrimShell& B, const PrimShell& C, const PrimShell& D)
{
    const auto Ab = make_shell_block(A);
    const auto Bb = make_shell_block(B);
    const auto Cb = make_shell_block(C);
    const auto Db = make_shell_block(D);
    std::vector<double> out(static_cast<size_t>(Ab.n_cart) * Bb.n_cart * Cb.n_cart * Db.n_cart, 0.0);
    rys_eri_block(Ab, Bb, Cb, Db, out.data());
    return out;
}

/// Compute the 3-axis derivative block via rys_eri_block_deriv.
std::vector<double> deriv_block(const PrimShell& A, const PrimShell& B, const PrimShell& C, const PrimShell& D,
                                int deriv_center)
{
    const auto Ab = make_shell_block(A);
    const auto Bb = make_shell_block(B);
    const auto Cb = make_shell_block(C);
    const auto Db = make_shell_block(D);
    const size_t n = static_cast<size_t>(Ab.n_cart) * Bb.n_cart * Cb.n_cart * Db.n_cart;
    std::vector<double> out(3 * n, 0.0);
    rys_eri_block_deriv(Ab, Bb, Cb, Db, deriv_center, out.data());
    return out;
}

/// Build a test shell with given angular momentum, 2 primitives and a
/// simple pair of (α, c) coefficients. Numerical values are chosen to
/// resemble real STO-3G primitives without depending on any particular
/// element's basis table.
PrimShell make_shell(int l, const double center[3])
{
    PrimShell s{};
    s.l = l;
    s.cart = 0;
    s.n_prim = 3;
    s.alpha[0] = 3.0;
    s.coeff[0] = 0.4;
    s.alpha[1] = 1.0;
    s.coeff[1] = 0.5;
    s.alpha[2] = 0.3;
    s.coeff[2] = 0.3;
    s.center[0] = center[0];
    s.center[1] = center[1];
    s.center[2] = center[2];
    return s;
}

/// Finite-difference derivative of the ERI block w.r.t. one component
/// of one centre. Returns `(ERI(+h) - ERI(-h)) / (2h)` per integral.
std::vector<double> fd_deriv_block(PrimShell A, PrimShell B, PrimShell C, PrimShell D, int deriv_center, int axis,
                                   double h)
{
    PrimShell& target = (deriv_center == 0) ? A : (deriv_center == 1) ? B : (deriv_center == 2) ? C : D;
    const double saved = target.center[axis];
    target.center[axis] = saved + h;
    auto plus = eri_block(A, B, C, D);
    target.center[axis] = saved - h;
    auto minus = eri_block(A, B, C, D);
    target.center[axis] = saved;
    std::vector<double> fd(plus.size(), 0.0);
    for (size_t i = 0; i < plus.size(); ++i)
        fd[i] = (plus[i] - minus[i]) / (2.0 * h);
    return fd;
}

/// Compare analytic deriv to finite difference over all (axis, ia, ib,
/// ic, id) combinations. Tolerance is the user-provided FD-noise floor.
::testing::AssertionResult expect_close(const std::vector<double>& analytic, const std::vector<double>& fd_x,
                                        const std::vector<double>& fd_y, const std::vector<double>& fd_z,
                                        size_t n_block, double tol)
{
    double max_diff = 0.0;
    int worst_axis = -1;
    int worst_idx = -1;
    for (int axis = 0; axis < 3; ++axis)
    {
        const std::vector<double>& fd = (axis == 0) ? fd_x : (axis == 1) ? fd_y : fd_z;
        for (size_t i = 0; i < n_block; ++i)
        {
            const double a = analytic[axis * n_block + i];
            const double f = fd[i];
            const double d = std::abs(a - f);
            if (d > max_diff)
            {
                max_diff = d;
                worst_axis = axis;
                worst_idx = static_cast<int>(i);
            }
        }
    }
    if (max_diff < tol)
        return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << "max |analytic - FD| = " << max_diff << " at axis=" << worst_axis
                                         << " idx=" << worst_idx << " (tol=" << tol << ")";
}

/// Run the analytic-vs-FD comparison for a given shell quartet and
/// deriv-centre. Covers all 3 Cartesian axes in one call.
void check_deriv_vs_fd(const PrimShell& A, const PrimShell& B, const PrimShell& C, const PrimShell& D, int deriv_center,
                       double tol = 1e-6)
{
    const auto analytic = deriv_block(A, B, C, D, deriv_center);
    const double h = 1e-4;
    const auto fd_x = fd_deriv_block(A, B, C, D, deriv_center, 0, h);
    const auto fd_y = fd_deriv_block(A, B, C, D, deriv_center, 1, h);
    const auto fd_z = fd_deriv_block(A, B, C, D, deriv_center, 2, h);
    const size_t n_block = fd_x.size();
    EXPECT_TRUE(expect_close(analytic, fd_x, fd_y, fd_z, n_block, tol));
}

// ── Shared centres ───────────────────────────────────────────────────

const double RA[3] = {0.0, 0.0, 0.0};
const double RB[3] = {0.9, 0.0, 0.0};
const double RC[3] = {0.3, 0.7, 0.0};
const double RD[3] = {-0.2, 0.1, 0.5};

} // namespace fdiff

// ── Shell builders for the erf kernels ─────────────────────────────────

native::ShellBlock s_shell(const double* alpha, const double* coeff, const double* xyz)
{
    native::ShellBlock s{};
    s.n_prim = 1;
    s.alpha = alpha;
    s.coeff = coeff;
    s.center[0] = xyz[0];
    s.center[1] = xyz[1];
    s.center[2] = xyz[2];
    s.l = 0;
    s.n_cart = 1;
    s.ao_start = 0;
    return s;
}

native::ShellBlock p_shell(const double* alpha, const double* coeff, const double* xyz)
{
    native::ShellBlock p = s_shell(alpha, coeff, xyz);
    p.l = 1;
    p.n_cart = 3;
    return p;
}

// ── Single-primitive blocks for the g-shell PySCF pins ─────────────────

/// Pin comparison: 1e-10 relative for large-magnitude engine-convention
/// entries, 1e-10 absolute below magnitude 1 (see file header).
void expect_pin(double got, double want, const char* what)
{
    const double tol = 1e-10 * std::max(1.0, std::fabs(want));
    EXPECT_NEAR(got, want, tol) << what;
}

/// Norm of the radial function r^l exp(-alpha r²): libcint's primitive convention.
double radial_norm(int l, double alpha)
{
    const double n = l + 1.5;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): only signgam is shared, and nothing reads it
    return std::sqrt(2.0 * std::pow(2.0 * alpha, n) / std::exp(std::lgamma(n)));
}

/// Single-primitive Cartesian shell block in the ENGINE normalization
/// (coeff = raw_coeff × phys_norm_l(α)), mirroring ShellList's emission.
struct PrimBlock
{
    double alpha_store, coeff_store;
    native::ShellBlock blk{};
    PrimBlock(int l, double alpha, const double center[3]) : alpha_store(alpha)
    {
        const double n = (l == 0)   ? native::phys_norm(alpha)
                         : (l == 3) ? native::phys_norm_f(alpha)
                         : (l == 4) ? native::phys_norm_g(alpha)
                                    : radial_norm(l, alpha);
        coeff_store = n;
        blk.n_prim = 1;
        blk.alpha = &alpha_store;
        blk.coeff = &coeff_store;
        blk.center[0] = center[0];
        blk.center[1] = center[1];
        blk.center[2] = center[2];
        blk.l = l;
        blk.n_cart = n_cart_of(l);
        blk.ao_start = 0;
    }
};

/// Zero-exponent unit s dummy (the 3c/2c collapse trick).
struct Dummy
{
    double zero = 0.0, one = 1.0;
    native::ShellBlock at(const double c[3])
    {
        native::ShellBlock b{};
        b.n_prim = 1;
        b.alpha = &zero;
        b.coeff = &one;
        b.center[0] = c[0];
        b.center[1] = c[1];
        b.center[2] = c[2];
        b.l = 0;
        b.n_cart = 1;
        b.ao_start = 0;
        return b;
    }
};

} // namespace

// ── rys_eri_block ──────────────────────────────────────────────────────

// The McMurchie-Davidson reference is only accurate to ~1e-7 against libcint, so the tolerance is
// looser than in the direct-vs-libcint test below. This test still
// catches gross algebraic errors in rys_eri_block (H2O and CO, STO-3G).
TEST(RysEri, RysEriBlockMatchesMcMurchieDavidsonDenseEri)
{
    {
        auto frame = make_water();
        auto pack = cpu::scf::internal::IntegralWorkspace{frame, cpu::scf::BasisSet::STO3G, 0,
                                                          /*compute_eri=*/true};
        auto sp = ShellBlockPairList{pack, 1e-14};

        auto eri_rys = build_eri_via_rys(sp);
        compare_tensors(pack.ERI, eri_rys, 5e-7, "H2O rys vs native M-D");
    }
    {
        auto frame = make_co();
        auto pack = cpu::scf::internal::IntegralWorkspace{frame, cpu::scf::BasisSet::STO3G, 0,
                                                          /*compute_eri=*/true};
        auto sp = ShellBlockPairList{pack, 1e-14};

        auto eri_rys = build_eri_via_rys(sp);
        compare_tensors(pack.ERI, eri_rys, 5e-7, "CO rys vs native M-D");
    }
}

// ── Thread determinism of the ERI scratch buffers ─
//
// The SAME (la,lb,lc,ld) block quartet evaluated serially and inside a
// `#pragma omp parallel` region, every thread recomputing the identical quartet
// into its own buffer, must yield bit-for-bit identical results: no scratch
// buffer (`ang_idx`, `scratch`) may bleed across workers. A d-shell quartet
// makes the angular-index precompute non-trivial.
TEST(RysEri, RysEriBlockIsBitwiseIdenticalAcrossThreads)
{
    auto frame = make_water();
    // 6-31G* places a Cartesian d-shell on oxygen.
    auto pack = cpu::scf::internal::IntegralWorkspace{frame, cpu::scf::BasisSet::Pople631Gs, 0,
                                                      /*compute_eri=*/false};
    auto sp = ShellBlockPairList{pack, 1e-14};

    const int nb = static_cast<int>(sp.blocks.size());
    ASSERT_GT(nb, 1) << "need at least two distinct blocks";

    // Highest-l block (the d-shell) and lowest-l block, so the canonical
    // kernel constraints li>=lj and lk>=ll hold for (A B | A B).
    int hi = 0;
    int lo = 0;
    for (int b = 1; b < nb; ++b)
    {
        if (sp.blocks[b].l > sp.blocks[hi].l)
            hi = b;
        if (sp.blocks[b].l < sp.blocks[lo].l)
            lo = b;
    }
    ASSERT_GT(sp.blocks[hi].l, sp.blocks[lo].l) << "6-31G* H2O must expose distinct angular momenta (d present)";

    const native::ShellBlock& A = sp.blocks[hi];
    const native::ShellBlock& B = sp.blocks[lo];
    const native::ShellBlock& C = sp.blocks[hi];
    const native::ShellBlock& D = sp.blocks[lo];
    const int sz = A.n_cart * B.n_cart * C.n_cart * D.n_cart;
    ASSERT_GT(sz, 1);

    // Serial reference.
    std::vector<double> serial(static_cast<std::size_t>(sz), 0.0);
    native::rys_eri_block(A, B, C, D, serial.data());

    int nT = 1;
    nT = std::max(2, omp_get_max_threads());
    std::vector<std::vector<double>> par(static_cast<std::size_t>(nT),
                                         std::vector<double>(static_cast<std::size_t>(sz), 0.0));

    // Each thread recomputes the same quartet repeatedly into its own buffer;
    // repetition raises the chance of exposing any cross-thread scratch bleed.
#pragma omp parallel num_threads(nT)
    {
        int tid = 0;
        tid = omp_get_thread_num();
        for (int rep = 0; rep < 8; ++rep)
        {
            std::fill(par[tid].begin(), par[tid].end(), 0.0);
            native::rys_eri_block(A, B, C, D, par[tid].data());
        }
    }

    for (int t = 0; t < nT; ++t)
    {
        for (int e = 0; e < sz; ++e)
        {
            EXPECT_EQ(par[t][e], serial[e]) << "thread " << t << " element " << e
                                            << " differs from the serial rys_eri_block value "
                                               "(thread_local scratch bleed)";
        }
    }
}

// The scalar MD path is independent of the production Rys block dispatcher.
// Large separations exercise its asymptotic branch and translation stability.
TEST(RysEri, RysEriBlockMatchesScalarEriForWidelySeparatedQuartets)
{
    auto one = make_water();
    cpu::Frame frame(6);
    for (int a = 0; a < 6; ++a)
    {
        const int i = a % 3;
        frame.span(kAtom_atomic_number)[a] = one.span(kAtom_atomic_number)[i];
        frame.span(kAtom_x)[a] = one.span(kAtom_x)[i] + (a >= 3 ? 28.0 : 0.0);
        frame.span(kAtom_y)[a] = one.span(kAtom_y)[i];
        frame.span(kAtom_z)[a] = one.span(kAtom_z)[i];
    }
    frame.box = cpu::Box::cubic(100.0);
    cpu::scf::internal::IntegralWorkspace pack{frame, BasisSet::STO3G, 0, false};
    const auto dense = build_eri_via_rys(ShellBlockPairList{pack, 1e-14});
    double worst = 0.0;
    double got = 0.0;
    double want = 0.0;
    int at[4]{};
    const int n = pack.n_basis;
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < n; ++b)
        {
            for (int c = 0; c < n; ++c)
            {
                for (int d = 0; d < n; ++d)
                {
                    const double ref = native::eri(pack.shells[a], pack.shells[b], pack.shells[c], pack.shells[d]);
                    const double err = std::abs(dense(a, b, c, d) - ref);
                    if (err > worst)
                    {
                        worst = err;
                        got = dense(a, b, c, d);
                        want = ref;
                        at[0] = a;
                        at[1] = b;
                        at[2] = c;
                        at[3] = d;
                    }
                }
            }
        }
    }
    EXPECT_LT(worst, 2e-11) << "quartet=" << at[0] << ',' << at[1] << ',' << at[2] << ',' << at[3] << " Rys=" << got
                            << " MD=" << want;
}

TEST(RysEri, RysEriBlockAccumulatesSinglePInAllShellOrders)
{
    auto frame = make_water();
    frame.span(kAtom_z)[1] = 0.4;
    frame.span(kAtom_z)[2] = -0.3;
    const internal::IntegralWorkspace pack{frame, BasisSet::STO3G, 0, false};
    const ShellBlockPairList pairs{pack, 1e-14};
    const native::ShellBlock* p = nullptr;
    std::vector<const native::ShellBlock*> s;
    for (const auto& block : pairs.blocks)
    {
        if (block.l == 0)
        {
            s.push_back(&block);
        }
        else if (block.l == 1)
        {
            p = &block;
        }
    }
    ASSERT_NE(p, nullptr);
    ASSERT_GE(s.size(), 3u);

    const native::ShellBlock* orders[][4] = {
        {p, s[0], s[1], s[2]},
        {s[0], p, s[1], s[2]},
        {s[1], s[2], p, s[0]},
        {s[1], s[2], s[0], p},
    };
    const double initial[] = {0.25, -0.5, 0.75};
    for (const auto& order : orders)
    {
        double result[] = {initial[0], initial[1], initial[2]};
        native::rys_eri_block(*order[0], *order[1], *order[2], *order[3], result);
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto shell = [&](const native::ShellBlock& block) -> const native::Shell& {
                return pack.shells[block.ao_start + (block.l == 1 ? axis : 0)];
            };
            const double ref = native::eri(shell(*order[0]), shell(*order[1]), shell(*order[2]), shell(*order[3]));
            EXPECT_NEAR(result[axis], initial[axis] + ref, 2e-11);
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested loops over a shell quartet
TEST(RysEri, RysEriBlockAccumulatesMixedAngularPairsInAllShellOrders)
{
    auto frame = make_water();
    frame.span(kAtom_z)[1] = 0.4;
    frame.span(kAtom_z)[2] = -0.3;
    const internal::IntegralWorkspace pack{frame, BasisSet::Def2SVP, 0, false};
    const ShellBlockPairList pairs{pack, 1e-14};
    const auto find_shell = [&](int l, int side) {
        return std::ranges::find_if(pairs.blocks, [=](const native::ShellBlock& block) {
            const double x = block.center[0];
            return block.l == l && ((x > 0) - (x < 0)) == side;
        });
    };
    const auto d_bra = find_shell(2, 0);
    const auto p_bra = find_shell(1, 1);
    const auto s_bra = find_shell(0, 1);
    const auto p_ket = find_shell(1, 0);
    const auto s_ket = find_shell(0, -1);
    ASSERT_NE(d_bra, pairs.blocks.end());
    ASSERT_NE(p_bra, pairs.blocks.end());
    ASSERT_NE(s_bra, pairs.blocks.end());
    ASSERT_NE(p_ket, pairs.blocks.end());
    ASSERT_NE(s_ket, pairs.blocks.end());

    const native::ShellBlock* quartets[][4] = {
        {&*d_bra, &*s_bra, &*p_ket, &*s_ket}, {&*d_bra, &*p_bra, &*p_ket, &*s_ket},
        {&*d_bra, &*d_bra, &*d_bra, &*p_bra}, {&*d_bra, &*d_bra, &*d_bra, &*d_bra},
        {&*s_bra, &*s_ket, &*p_bra, &*p_ket}, {&*p_bra, &*s_ket, &*p_ket, &*s_bra},
        {&*p_bra, &*s_ket, &*p_bra, &*p_ket}, {&*p_bra, &*p_ket, &*s_bra, &*s_ket},
        {&*p_bra, &*p_ket, &*p_ket, &*s_bra},
    };
    for (const auto& shells : quartets)
    {
        const auto& A = *shells[0];
        const auto& B = *shells[1];
        const auto& C = *shells[2];
        const auto& D = *shells[3];
        SCOPED_TRACE(testing::Message() << A.l << B.l << '|' << C.l << D.l);
        const int na = A.n_cart;
        const int nb = B.n_cart;
        const int nc = C.n_cart;
        const int nd = D.n_cart;
        std::vector<double> reference;
        reference.reserve(static_cast<std::size_t>(na) * nb * nc * nd);
        for (int a = 0; a < na; ++a)
        {
            for (int b = 0; b < nb; ++b)
            {
                for (int c = 0; c < nc; ++c)
                {
                    for (int d = 0; d < nd; ++d)
                    {
                        reference.push_back(native::eri(pack.shells[A.ao_start + a], pack.shells[B.ao_start + b],
                                                        pack.shells[C.ao_start + c], pack.shells[D.ao_start + d]));
                    }
                }
            }
        }

        for (bool swap_ab : {false, true})
        {
            for (bool swap_cd : {false, true})
            {
                SCOPED_TRACE(testing::Message() << "swap_ab=" << swap_ab << " swap_cd=" << swap_cd);
                const int out_nb = swap_ab ? na : nb;
                const int out_nc = swap_cd ? nd : nc;
                const int out_nd = swap_cd ? nc : nd;
                std::vector<double> result(reference.size());
                for (std::size_t i = 0; i < result.size(); ++i)
                    result[i] = 0.25 + i / 1024.0;

                for (int count : {1, 2})
                {
                    native::rys_eri_block(swap_ab ? B : A, swap_ab ? A : B, swap_cd ? D : C, swap_cd ? C : D,
                                          result.data());
                    for (int a = 0; a < na; ++a)
                    {
                        for (int b = 0; b < nb; ++b)
                        {
                            for (int c = 0; c < nc; ++c)
                            {
                                for (int d = 0; d < nd; ++d)
                                {
                                    const int ref = ((a * nb + b) * nc + c) * nd + d;
                                    const int i = swap_ab ? b : a;
                                    const int j = swap_ab ? a : b;
                                    const int k = swap_cd ? d : c;
                                    const int l = swap_cd ? c : d;
                                    const int out = ((i * out_nb + j) * out_nc + k) * out_nd + l;
                                    EXPECT_NEAR(result[out], 0.25 + out / 1024.0 + count * reference[ref], 2e-11);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(RysEri, RysEriBlockMatchesScalarEriForHighAngularOffsets)
{
    const double alpha = 1.2;
    const double coeff = 0.8;
    const native::ShellBlock fa{1, &alpha, &coeff, {0.1, 0.2, -0.3}, 3, 10, 0};
    const native::ShellBlock fb{1, &alpha, &coeff, {0.6, 0.3, 0.4}, 3, 10, 0};
    const native::ShellBlock fc{1, &alpha, &coeff, {0.8, -0.4, 0.1}, 3, 10, 0};
    const native::ShellBlock fd{1, &alpha, &coeff, {-0.2, 0.1, 0.5}, 3, 10, 0};
    auto sa = fa;
    sa.l = 0;
    sa.n_cart = n_cart_of(sa.l);
    auto gb = fb;
    gb.l = 4;
    gb.n_cart = n_cart_of(gb.l);

    const auto component = [](const native::ShellBlock& block, int cart) {
        return native::Shell{
            block.n_prim, block.alpha, block.coeff, {block.center[0], block.center[1], block.center[2]}, block.l, cart};
    };
    const native::ShellBlock* quartets[][2] = {{&sa, &sa}, {&sa, &fb}, {&sa, &gb}, {&fa, &fb}};
    for (const auto& bra : quartets)
    {
        const auto& A = *bra[0];
        const auto& B = *bra[1];
        SCOPED_TRACE(testing::Message() << A.l << B.l << "|33");
        const int na = A.n_cart;
        const int nb = B.n_cart;
        const int nc = fc.n_cart;
        const int nd = fd.n_cart;
        std::vector<double> out(static_cast<std::size_t>(na) * nb * nc * nd, 0.125);
        native::rys_eri_block(A, B, fc, fd, out.data());
        for (int a : {0, na / 2, na - 1})
        {
            for (int b : {0, nb / 2, nb - 1})
            {
                for (int c : {0, nc / 2, nc - 1})
                {
                    for (int d : {0, nd / 2, nd - 1})
                    {
                        const auto ref =
                            native::eri(component(A, a), component(B, b), component(fc, c), component(fd, d));
                        EXPECT_NEAR(out[((a * nb + b) * nc + c) * nd + d], 0.125 + ref, 2e-11);
                    }
                }
            }
        }
    }
}

// ── l = 4 (g) 2-center integrals vs pinned PySCF values. ─────────────
//
// Oracle command (PySCF 2.14.0):
//   mol2 = gto.M(atom=[['X1',(0,0,0)],['X2',(0,0,1.2)]],
//                basis={'X1':[[4,[0.8,1.0]]], 'X2':[[4,[1.1,1.0]]]},
//                cart=True, unit='Bohr')
//   V = mol2.intor('int2c2e')
// then rescaled once to the engine convention with s_g² (cross block)
// / s_g² (same-center block), s_g = 8.671834327921664 (file header).
TEST(RysEri, RysEriBlockMatchesPyscfTwoCenterGShell)
{
    const double c0[3] = {0.0, 0.0, 0.0};
    const double c1[3] = {0.0, 0.0, 1.2}; // Bohr
    PrimBlock P(4, 0.8, c0);
    PrimBlock Q(4, 1.1, c1);
    Dummy d;
    const auto Pd = d.at(c0);
    const auto Qd = d.at(c1);

    // Cross-center block (g0.8 @ 0 | g1.1 @ 1.2 z).
    std::vector<double> buf(std::size_t{15} * 15, 0.0);
    native::rys_eri_block(P.blk, Pd, Q.blk, Qd, buf.data());
    expect_pin(buf[0 * 15 + 0], 1206.9512111633148, "(xxxx|xxxx)");
    expect_pin(buf[0 * 15 + 14], 1061.11117210219, "(xxxx|zzzz)");
    expect_pin(buf[2 * 15 + 2], 4.713770050017124, "(xxxz|xxxz)");
    expect_pin(buf[4 * 15 + 4], 0.447490560947105, "(xxyz|xxyz)");
    expect_pin(buf[14 * 15 + 14], 1213.2978801921795, "(zzzz|zzzz)");
    expect_pin(buf[5 * 15 + 9], 0.0, "(xxzz|xzzz) odd-x zero");
    expect_pin(buf[7 * 15 + 11], 0.0, "(xyyz|yyyz) odd-x zero");

    // Same-center block (g0.8 | g0.8).
    std::vector<double> buf0(std::size_t{15} * 15, 0.0);
    native::rys_eri_block(P.blk, Pd, P.blk, Pd, buf0.data());
    expect_pin(buf0[0 * 15 + 0], 1712.7663948071208, "(xxxx|xxxx) 1c");
    expect_pin(buf0[0 * 15 + 3], 492.93084731325547, "(xxxx|xxyy) 1c");
    expect_pin(buf0[0 * 15 + 10], 1286.7065911202765, "(xxxx|yyyy) 1c");
    expect_pin(buf0[4 * 15 + 4], 8.826379360085607, "(xxyz|xxyz) 1c");
}

// ── l = 4 (g) 3-center integrals (μν|P) vs pinned PySCF values. ──────
//
// Oracle command (PySCF 2.14.0):
//   mol    = gto.M(atom=[['X1',(0,0,0)],['X2',(0,0,1.4)]],
//                  basis={'X1':[[0,[0.5,1.0]]], 'X2':[[0,[1.3,1.0]]]},
//                  cart=True, unit='Bohr')
//   auxmol = gto.M(same atoms,
//                  basis={'X1':[[4,[0.9,1.0]]], 'X2':[[0,[0.4,1.0]]]},
//                  cart=True, unit='Bohr')
//   j3c = df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1')
// rescaled once: aux g columns × s_g, everything else × 1 (s shells).
TEST(RysEri, RysEriBlockMatchesPyscfThreeCenterGShell)
{
    const double c0[3] = {0.0, 0.0, 0.0};
    const double c1[3] = {0.0, 0.0, 1.4}; // Bohr
    PrimBlock s1(0, 0.5, c0);
    PrimBlock s2(0, 1.3, c1);
    PrimBlock g(4, 0.9, c0);
    PrimBlock saux(0, 0.4, c1);
    Dummy d;

    // (s1 s1 | g), (s1 s2 | g), (s2 s2 | g): 1×1×15 buffers each.
    std::vector<double> b11(15, 0.0);
    std::vector<double> b12(15, 0.0);
    std::vector<double> b22(15, 0.0);
    native::rys_eri_block(s1.blk, s1.blk, g.blk, d.at(c0), b11.data());
    native::rys_eri_block(s1.blk, s2.blk, g.blk, d.at(c0), b12.data());
    native::rys_eri_block(s2.blk, s2.blk, g.blk, d.at(c0), b22.data());
    expect_pin(b11[0], 28.198750186717568, "(s1 s1|g xxxx)");
    expect_pin(b12[0], 10.811013211343417, "(s1 s2|g xxxx)");
    expect_pin(b11[2], 0.0, "(s1 s1|g xxxz) odd-z-free zero");
    expect_pin(b12[5], 3.9665106086993402, "(s1 s2|g xxzz)");
    expect_pin(b22[14], 33.85071785368178, "(s2 s2|g zzzz)");
    expect_pin(b12[9], 0.0, "(s1 s2|g xzzz) odd-x zero");

    // Aux s shell column: (s1 s1 | s_aux), (s1 s2 | s_aux).
    std::vector<double> a11(1, 0.0);
    std::vector<double> a12(1, 0.0);
    native::rys_eri_block(s1.blk, s1.blk, saux.blk, d.at(c1), a11.data());
    native::rys_eri_block(s1.blk, s2.blk, saux.blk, d.at(c1), a12.data());
    expect_pin(a11[0], 4.0019356243055375, "(s1 s1|s_aux)");
    expect_pin(a12[0], 2.0932406152946608, "(s1 s2|s_aux)");
}

// PySCF 2.15.1, Cartesian xxxx and zzzz.
TEST(RysEri, RysEriBlockFourCenterGQuartet)
{
    const double c0[3] = {};
    PrimBlock g(4, 0.9, c0);
    // Match libcint's radial normalization before the spherical sandwich.
    g.coeff_store = radial_norm(4, 0.9);
    std::vector<double> buf(std::size_t{15} * 15 * 15 * 15);
    native::rys_eri_block(g.blk, g.blk, g.blk, g.blk, buf.data());
    EXPECT_NEAR(buf.front(), 1.47170156351025, 1e-12);
    EXPECT_NEAR(buf.back(), 1.47170156351025, 1e-12);
}

TEST(RysEri, RysEriBlockRejectsOrbitalI)
{
    const double c0[3] = {};
    PrimBlock s(0, 0.9, c0);
    auto h = s.blk;
    h.l = 6;
    h.n_cart = 28;
    double buf[28] = {};
    EXPECT_THROW(native::rys_eri_block(h, s.blk, s.blk, s.blk, buf), std::invalid_argument);
}

TEST(RysEri, RysEriBlockDerivContractedGQuartet)
{
    // Shells 4,10,16,22. PySCF ip1 has the opposite sign.
    const double centers[][3] = {{0, 0, 0}, {0.2, -0.6, 0.8}, {-0.7, 0.3, 0.1}, {0.1, 0.5, 0.7}};
    double alpha[] = {0.9, 0.4};
    double coeff[] = {0.7470751769771943, 0.03442592325631634};
    native::ShellBlock g[4]{};
    for (int i = 0; i < 4; ++i)
    {
        g[i].l = 4;
        g[i].n_cart = 15;
        g[i].n_prim = 2;
        g[i].alpha = alpha;
        g[i].coeff = coeff;
        std::copy_n(centers[i], 3, g[i].center);
    }
    constexpr int n = 15 * 15 * 15 * 15;
    std::vector<double> buf(std::size_t{3} * n);
    const double want[] = {0.07774615076484326, -0.13415158478216016, 0.25124194513411824};
    for (int swap = 0; swap < 8; ++swap)
    {
        std::ranges::fill(buf, 0.);
        int a = (swap & 1);
        int c = 2 + ((swap >> 1) & 1);
        if (swap & 4)
            std::swap(a, c);
        native::rys_eri_block_deriv(g[a], g[a ^ 1], g[c], g[c ^ 1], (swap & 4 ? 2 : 0) + (swap & 1), buf.data());
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(buf[static_cast<std::size_t>(axis) * n], want[axis], 1e-11);
    }
    // Replace the fourth g by f. Differentiate each center at the interior
    // Cartesian tuple (7,7,7,5), reversing the electron derivative sign.
    double f_coeff[] = {1.16588294304281, 0.08058746554551613};
    g[3].l = 3;
    g[3].n_cart = 10;
    g[3].coeff = f_coeff;
    constexpr double ip1[4][3] = {{8.792107340608166e-06, -2.484862114271339e-05, 8.879185928776151e-05},
                                  {-1.934489377638754e-05, 2.8791625470679423e-05, -9.580270696736798e-05},
                                  {0.00011268770546602453, -7.597612278257273e-06, -5.8139868324402016e-06},
                                  {-0.00010213491903024528, 3.6546079502912323e-06, 1.2824834512046681e-05}};
    constexpr int size = 15 * 15 * 15 * 10;
    constexpr int offset = ((7 * 15 + 7) * 15 + 7) * 10 + 5;
    for (int center = 0; center < 4; ++center)
    {
        std::ranges::fill(buf, 0.);
        native::rys_eri_block_deriv(g[0], g[1], g[2], g[3], center, buf.data());
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(buf[axis * size + offset], -ip1[center][axis], 1e-12);
    }
}

// ... while the heaviest supported 3-center case (ff|g·1) runs.
TEST(RysEri, RysEriBlockAcceptsHeaviestThreeCenterFfG)
{
    const double c0[3] = {0.0, 0.0, 0.0};
    PrimBlock g(4, 0.9, c0);
    Dummy d;
    PrimBlock f1(3, 0.7, c0);
    std::vector<double> buf3(std::size_t{10} * 10 * 15, 0.0);
    EXPECT_NO_THROW(native::rys_eri_block(f1.blk, f1.blk, g.blk, d.at(c0), buf3.data()));
}

// ── rys_eri_block_deriv ────────────────────────────────────────────────

// Analytic derivative vs central finite difference of rys_eri_block for
// every l-combination reachable from STO-3G and def2-SVP-sized bases and
// the derivative centres listed per case. Non-canonical bra/ket orders
// (A.l < B.l, C.l < D.l) exercise the swap paths. DDDD: plain ERI Ltot = 8
// (5 roots); the derivative enlarges to Ltot = 9 (still 5 roots under the
// ceil rule) — the tightest root-budget check here.
TEST(RysEri, RysEriBlockDerivMatchesFiniteDifference)
{
    struct Case
    {
        const char* name;
        std::array<int, 4> l;
        std::vector<int> centers;
    };
    const Case cases[] = {
        {"ssss", {0, 0, 0, 0}, {0, 1, 2, 3}},
        {"psss", {1, 0, 0, 0}, {0}},
        {"spss non-canonical bra", {0, 1, 0, 0}, {0, 1}},
        {"ppps bra", {1, 1, 1, 0}, {0, 1}},
        {"ppps ket (non-canonical ket)", {1, 1, 1, 0}, {2, 3}},
        {"pppp", {1, 1, 1, 1}, {0, 1, 2, 3}},
        {"spsp both swaps", {0, 1, 0, 1}, {0, 1, 2, 3}},
        {"dsss", {2, 0, 0, 0}, {0}},
        {"sdss non-canonical bra", {0, 2, 0, 0}, {0, 1}},
        {"dpss bra", {2, 1, 0, 0}, {0, 1}},
        {"ddss bra", {2, 2, 0, 0}, {0, 1}},
        {"ddpp bra", {2, 2, 1, 1}, {0, 1}},
        {"ddpp ket", {2, 2, 1, 1}, {2, 3}},
        {"dddd", {2, 2, 2, 2}, {0, 1, 2, 3}},
    };
    for (const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        const auto A = fdiff::make_shell(c.l[0], fdiff::RA);
        const auto B = fdiff::make_shell(c.l[1], fdiff::RB);
        const auto C = fdiff::make_shell(c.l[2], fdiff::RC);
        const auto D = fdiff::make_shell(c.l[3], fdiff::RD);
        for (int dc : c.centers)
        {
            SCOPED_TRACE(dc);
            fdiff::check_deriv_vs_fd(A, B, C, D, dc);
        }
    }
}

// ── rys_eri_erf_block ──────────────────────────────────────────────────

TEST(RysEri, RysEriErfBlockMatchesBareAtOmegaZero)
{
    const double alpha = 1.0;
    const double coeff = native::phys_norm(1.0);
    const double xyz_a[3] = {0.0, 0.0, 0.0};
    const double xyz_b[3] = {0.4, 0.1, -0.2};
    const auto A = s_shell(&alpha, &coeff, xyz_a);
    const auto B = p_shell(&alpha, &coeff, xyz_b);
    const auto C = s_shell(&alpha, &coeff, xyz_a);
    const auto D = p_shell(&alpha, &coeff, xyz_b);

    const int n = A.n_cart * B.n_cart * C.n_cart * D.n_cart;
    std::vector<double> bare(n, 0.0);
    std::vector<double> erf0(n, 0.0);
    native::rys_eri_block(A, B, C, D, bare.data());
    native::rys_eri_erf_block(A, B, C, D, /*omega=*/0.0, erf0.data());

    double worst = 0.0;
    for (int i = 0; i < n; ++i)
        worst = std::max(worst, std::abs(bare[i] - erf0[i]));
    EXPECT_LE(worst, 1e-12);
}

TEST(RysEri, RysEriErfBlockMatchesPyscfPins)
{
    // One s primitive, α = 1 Bohr^{-2}, libcint-normalized coeff.
    // Offline pin: PySCF 2.14.0 `mol.intor('int2e_cart')` with
    // `mol.omega = 0.33`, atom H at origin, basis [[0, [1.0, 1.0]]],
    // cart=True, unit=Bohr.
    {
        const double alpha = 1.0;
        const double coeff = native::phys_norm(1.0);
        const double xyz[3] = {0.0, 0.0, 0.0};
        const auto S = s_shell(&alpha, &coeff, xyz);

        std::vector<double> val(1, 0.0);
        native::rys_eri_erf_block(S, S, S, S, /*omega=*/0.33, val.data());

        constexpr double kPin = 0.353608590761111; // Ha, PySCF 2.14.0 / libcint
        EXPECT_NEAR(val[0], kPin, 1e-10);
    }
    // PySCF 2.14.0 / libcint, four off-center normalized s primitives
    // (alpha=1), mol.with_range_coulomb(0.33).
    {
        const double alpha = 1.0;
        const double coeff = native::phys_norm(alpha);
        const double xyz[4][3] = {{0.1, -0.2, 0.3}, {0.8, 0.1, -0.4}, {-0.2, 0.6, 0.5}, {0.3, -0.5, 0.9}};
        const auto A = s_shell(&alpha, &coeff, xyz[0]);
        const auto B = s_shell(&alpha, &coeff, xyz[1]);
        const auto C = s_shell(&alpha, &coeff, xyz[2]);
        const auto D = s_shell(&alpha, &coeff, xyz[3]);
        double value = 0.0;
        native::rys_eri_erf_block(A, B, C, D, 0.33, &value);
        EXPECT_NEAR(value, 0.08996683143489044, 1e-12);
    }
}

TEST(RysEri, RysEriErfBlockRejectsNegativeOmega)
{
    const double alpha = 1.0;
    const double coeff = native::phys_norm(1.0);
    const double xyz[3] = {0.0, 0.0, 0.0};
    const auto S = s_shell(&alpha, &coeff, xyz);
    double out = 0.0;
    EXPECT_THROW(native::rys_eri_erf_block(S, S, S, S, -0.1, &out), std::invalid_argument);
}

// ── rys_eri_erf_block_deriv ────────────────────────────────────────────

// PySCF 2.14.0 / libcint, four normalized s primitives (alpha=1),
// mol.with_range_coulomb(0.33); negative int2e_ip1_cart is the nuclear
// derivative on A.
TEST(RysEri, RysEriErfBlockDerivMatchesPyscfPin)
{
    const double alpha = 1.0;
    const double coeff = native::phys_norm(alpha);
    const double xyz[4][3] = {{0.1, -0.2, 0.3}, {0.8, 0.1, -0.4}, {-0.2, 0.6, 0.5}, {0.3, -0.5, 0.9}};
    const auto A = s_shell(&alpha, &coeff, xyz[0]);
    const auto B = s_shell(&alpha, &coeff, xyz[1]);
    const auto C = s_shell(&alpha, &coeff, xyz[2]);
    const auto D = s_shell(&alpha, &coeff, xyz[3]);
    double deriv[3] = {};
    native::rys_eri_erf_block_deriv(A, B, C, D, 0, 0.33, deriv);
    EXPECT_NEAR(deriv[0], 0.06182119282155195, 1e-12);
    EXPECT_NEAR(deriv[1], 0.02727894672618497, 1e-12);
    EXPECT_NEAR(deriv[2], -0.06081005228653951, 1e-12);
}

TEST(RysEri, RysEriErfBlockDerivMatchesBareDerivAtZeroAndLargeOmega)
{
    const double alpha = 0.8;
    const double coeff = native::phys_norm(alpha);
    const double a[3] = {0.1, -0.3, 0.2};
    const double b[3] = {0.7, 0.2, -0.4};
    const auto A = s_shell(&alpha, &coeff, a);
    const auto B = p_shell(&alpha, &coeff, b);
    const int n = 3 * A.n_cart * B.n_cart * B.n_cart * A.n_cart;
    for (int center = 0; center < 4; ++center)
    {
        std::vector<double> bare(n);
        std::vector<double> zero(n);
        std::vector<double> large(n);
        native::rys_eri_block_deriv(A, B, B, A, center, bare.data());
        native::rys_eri_erf_block_deriv(A, B, B, A, center, 0.0, zero.data());
        native::rys_eri_erf_block_deriv(A, B, B, A, center, 1e6, large.data());
        for (int i = 0; i < n; ++i)
        {
            EXPECT_DOUBLE_EQ(zero[i], bare[i]);
            EXPECT_NEAR(large[i], bare[i], 1e-10);
        }
    }
}

TEST(RysEri, RysEriErfBlockDerivMatchesFiniteDifference)
{
    // Independent finite differences of the value kernel exercise both
    // canonicalization swaps, angular raising/lowering, all nuclear centers
    // and contracted primitives.
    const double alpha[2] = {0.4, 1.2};
    const double coeff[2] = {0.7, 0.3};
    const double xyz[4][3] = {{0.1, -0.2, 0.3}, {0.8, 0.1, -0.4}, {-0.2, 0.6, 0.5}, {0.3, -0.5, 0.9}};
    for (const auto angular : {std::array{0, 1, 1, 2}, std::array{2, 1, 0, 1}, std::array{1, 0, 3, 1}})
    {
        std::array<native::ShellBlock, 4> shells{};
        int n = 1;
        for (int i = 0; i < 4; ++i)
        {
            shells[i] = s_shell(alpha, coeff, xyz[i]);
            shells[i].n_prim = 2;
            shells[i].l = angular[i];
            shells[i].n_cart = n_cart_of(angular[i]);
            n *= shells[i].n_cart;
        }
        for (double omega : {0.12, 0.33, 1.1})
        {
            std::vector<double> sum(std::size_t{3} * n);
            for (int center = 0; center < 4; ++center)
            {
                std::vector<double> deriv(std::size_t{3} * n);
                native::rys_eri_erf_block_deriv(shells[0], shells[1], shells[2], shells[3], center, omega,
                                                deriv.data());
                for (int i = 0; i < 3 * n; ++i)
                    sum[i] += deriv[i];
                for (int axis = 0; axis < 3; ++axis)
                {
                    auto plus = shells;
                    auto minus = shells;
                    constexpr double h = 1e-5;
                    plus[center].center[axis] += h;
                    minus[center].center[axis] -= h;
                    std::vector<double> vp(n);
                    std::vector<double> vm(n);
                    native::rys_eri_erf_block(plus[0], plus[1], plus[2], plus[3], omega, vp.data());
                    native::rys_eri_erf_block(minus[0], minus[1], minus[2], minus[3], omega, vm.data());
                    for (int i = 0; i < n; ++i)
                        EXPECT_NEAR(deriv[axis * n + i], (vp[i] - vm[i]) / (2 * h), 2e-8);
                }
            }
            for (double value : sum)
                EXPECT_NEAR(value, 0.0, 1e-11);
        }
    }
}

TEST(RysEri, RysEriBlockDerivRejectsInvalidCenter)
{
    const double xyz[3] = {};
    PrimBlock s(0, 0.9, xyz);
    double result[3] = {};
    for (int center : {-1, 4})
        EXPECT_THROW(native::rys_eri_block_deriv(s.blk, s.blk, s.blk, s.blk, center, result), std::invalid_argument);
}

TEST(RysEri, RysEriErfBlockDerivRejectsInvalidParameters)
{
    const double alpha = 1.0;
    const double coeff = 1.0;
    const double xyz[3] = {};
    const auto S = s_shell(&alpha, &coeff, xyz);
    double result[3] = {};
    for (double omega : {-0.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(native::rys_eri_erf_block_deriv(S, S, S, S, 0, omega, result), std::invalid_argument);
    for (int center : {-1, 4})
        EXPECT_THROW(native::rys_eri_erf_block_deriv(S, S, S, S, center, 0.33, result), std::invalid_argument);
}

// ── Independent offline PySCF/libcint pins (def2-TZVPPD, full and erf) ──────
// No SCF, runtime oracle or timing.
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "pins/erf_molecular.h"
#include "pins/eri_derivative_long.h"
#include "pins/eri_derivatives.h"
#include "pins/range_separated_eri.h"
#include <iomanip>
#include <sstream>

namespace erf_pins_test
{
using namespace ATV::cpu::scf;

namespace
{

void check(bool spherical)
{
    const internal::CartToSph transform;
    int counts[2][2] = {};
    for (const auto& pin : range_separated_eri::table().pins)
    {
        if (pin.spherical != spherical)
            continue;
        native::ShellBlock sh[4];
        int dims[4];
        for (int a = 0; a < 4; ++a)
        {
            const auto& s = range_separated_eri::table().shells[pin.sh[a]];
            sh[a] = {static_cast<int>(s.alpha.size()),
                     s.alpha.data(),
                     s.coeff.data(),
                     {s.xyz[0], s.xyz[1], s.xyz[2]},
                     s.l,
                     (s.l + 1) * (s.l + 2) / 2,
                     0};
            dims[a] = sh[a].n_cart;
        }
        std::vector<double> block(static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3], 0.);
        native::rys_eri_erf_block(sh[0], sh[1], sh[2], sh[3], pin.omega, block.data());
        if (spherical)
        {
            // Apply one index at a time, independently of production ERI assembly.
            for (int axis = 0; axis < 4; ++axis)
            {
                const auto& t = transform.matrix(sh[axis].l);
                int before = 1;
                int after = 1;
                for (int i = 0; i < axis; ++i)
                    before *= dims[i];
                for (int i = axis + 1; i < 4; ++i)
                    after *= dims[i];
                const int ns = 2 * sh[axis].l + 1;
                std::vector<double> next(static_cast<std::size_t>(before) * ns * after, 0.);
                for (int b = 0; b < before; ++b)
                {
                    for (int s = 0; s < ns; ++s)
                    {
                        for (int c = 0; c < dims[axis]; ++c)
                        {
                            for (int k = 0; k < after; ++k)
                                next[(b * ns + s) * after + k] += t(c, s) * block[(b * dims[axis] + c) * after + k];
                        }
                    }
                }
                block = std::move(next);
                dims[axis] = ns;
            }
        }
        ASSERT_EQ(block.size(), pin.values.size());
        double worst = 0.;
        for (size_t i = 0; i < block.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(block[i]));
            worst = std::max(worst, std::abs(block[i] - pin.values[i]));
        }
        const int molecule = pin.molecule[0] == 'H' ? 0 : 1;
        const int op = pin.omega == 0 ? 0 : 1;
        ++counts[molecule][op];
        EXPECT_LE(worst, 1e-8) << pin.molecule << " omega=" << pin.omega << " shells=" << pin.sh[0] << ',' << pin.sh[1]
                               << ',' << pin.sh[2] << ',' << pin.sh[3];
    }
    for (int m = 0; m < 2; ++m)
    {
        for (int o = 0; o < 2; ++o)
        {
            EXPECT_EQ(counts[m][o], m == 0 ? 64 : 75);
        }
    }
}

} // namespace

} // namespace erf_pins_test

namespace
{
// PySCF 2.15.1, four H sites in Bohr, g = [(0.85,0.75),(0.35,0.25)],
// h = [(0.9,0.7),(0.4,0.3)]. Coefficients below include radial and
// contraction normalization from Mole._libcint_ctr_coeff. Reference rows
// are hhhh, hhhg, ghgh at AO (2,4,7,3), first Cartesian then spherical.
// Columns are int2e and -int2e_ip1 (xyz per site permuted into slot one).
// Each Cartesian slot is divided by sqrt(int1e_ovlp[ii]).
struct HQuartet
{
    native::ShellBlock shells[4]{};
    std::size_t size = 1;
    std::vector<std::pair<int, double>> projection[2];

    explicit HQuartet(int row)
    {
        static constexpr double centers[][3] = {{0, 0, 0}, {0.2, -0.6, 0.8}, {-0.7, 0.3, 0.1}, {0.1, 0.5, 0.7}};
        static constexpr double alpha[][2] = {{0.85, 0.35}, {0.9, 0.4}};
        static constexpr double coeff[][2] = {{0.685407966460612, 0.019911912237443756},
                                              {0.43270997263419675, 0.013293120308116227}};
        constexpr int angular[][4] = {{5, 5, 5, 5}, {5, 5, 5, 4}, {4, 5, 4, 5}};
        constexpr int index[] = {2, 4, 7, 3};
        const internal::CartToSph transform;
        projection[0].emplace_back(0, 1.);
        projection[1].emplace_back(0, 1.);
        for (int slot = 0; slot < 4; ++slot)
        {
            const int l = angular[row][slot];
            const int n = n_cart_of(l);
            auto& shell = shells[slot];
            shell = {2, alpha[l - 4], coeff[l - 4], {}, l, n, 0};
            std::copy_n(centers[slot], 3, shell.center);
            size *= n;
            double overlap[kMaxNCart * kMaxNCart]{};
            native::overlap_block(shell, shell, overlap);
            auto& [offset, scale] = projection[0].front();
            offset = n * offset + index[slot];
            scale /= std::sqrt(overlap[static_cast<std::size_t>(index[slot]) * (n + 1)]);
            const auto& matrix = transform.matrix(l);
            std::vector<std::pair<int, double>> next;
            for (const auto& [start, weight] : projection[1])
            {
                for (int i = 0; i < n; ++i)
                {
                    const double w = matrix(i, index[slot]);
                    if (w != 0.)
                        next.emplace_back(start * n + i, weight * w);
                }
            }
            projection[1] = std::move(next);
        }
    }

    void check(const double* data, int row, int column, double initial = 0.) const
    {
        static const auto pins = atv_test::Reference::load<xt::xtensor<double, 2>>("rys_h");
        for (int pure = 0; pure < 2; ++pure)
        {
            double value = 0.;
            for (const auto& [offset, weight] : projection[pure])
                value += weight * (data[offset] - initial);
            EXPECT_NEAR(value, pins(3 * pure + row, column), 1e-9) << row << " " << column << " pure=" << pure;
        }
    }
};
} // namespace

TEST(RysEri, RysEriBlockAccumulatesContractedH)
{
    for (int row = 0; row < 3; ++row)
    {
        const HQuartet q(row);
        const auto& [a, b, c, d] = q.shells;
        std::vector<double> block(q.size, 0.25);
        native::rys_eri_block(a, b, c, d, block.data());
        q.check(block.data(), row, 0, 0.25);
    }
}

TEST(RysEri, RysEriBlockDerivDisplacedH)
{
    // PySCF 2.15.1, same contracted h shells with the ket displaced by
    // 4 Bohr along x. Raw Cartesian -int2e_ip1[:,0,0,0,0] for (xxxxx)^4.
    HQuartet q(0);
    auto& [a, b, c, d] = q.shells;
    c.center[0] += 4.0;
    d.center[0] += 4.0;
    std::vector<double> block(3 * q.size);
    native::rys_eri_block_deriv(a, b, c, d, 0, block.data());
    constexpr double pin[] = {0.055822796977590475, -0.06834013999077965, 0.1170415653569806};
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(block[axis * q.size], pin[axis], 1e-9);
}

TEST(RysEri, RysEriBlockDerivCoincidentHVanishingByParity)
{
    // The derivative adds one odd power to the even total degree.
    const HQuartet q(0);
    const auto& h = q.shells[0];
    std::vector<double> block(3 * q.size);
    native::rys_eri_block_deriv(h, h, h, h, 0, block.data());
    for (double value : block)
        EXPECT_NEAR(value, 0.0, 1e-9);
}

TEST(RysEri, RysEriBlockDerivContractedH)
{
    for (int row = 0; row < 3; ++row)
    {
        const HQuartet q(row);
        const auto& [a, b, c, d] = q.shells;
        for (int center = 0; center < 4; ++center)
        {
            std::vector<double> block(3 * q.size, 0.125);
            native::rys_eri_block_deriv(a, b, c, d, center, block.data());
            for (int axis = 0; axis < 3; ++axis)
                q.check(block.data() + axis * q.size, row, 1 + 3 * center + axis, 0.125);
        }
    }
}

TEST(RysDerivativePairs, AccumulateAbcContractedH)
{
    for (int row = 0; row < 3; ++row)
    {
        const HQuartet q(row);
        ShellBlockPairList list;
        list.blocks.assign(std::begin(q.shells), std::end(q.shells));
        list.pairs = {{0, 1, 0.}, {2, 3, 0.}};
        const std::size_t stride = 3 * q.size;
        std::vector<double> block(4 * stride);
        native::internal::RysDerivativePairs(list).accumulate_abc(0, 1, block.data(), block.data() + stride,
                                                                  block.data() + 2 * stride);
        for (std::size_t i = 0; i < stride; ++i)
            block[3 * stride + i] = -block[i] - block[stride + i] - block[2 * stride + i];
        for (int col = 0; col < 12; ++col)
            q.check(block.data() + col * q.size, row, 1 + col);
    }
}

TEST(RysEri, ErfBlockRejectsInvalidOmega)
{
    const auto& s = range_separated_eri::table().shells.front();
    const native::ShellBlock sh{
        static_cast<int>(s.alpha.size()), s.alpha.data(), s.coeff.data(), {s.xyz[0], s.xyz[1], s.xyz[2]}, 0, 1, 0};
    double out = 0.;
    for (double omega : {-0.3, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(native::rys_eri_erf_block(sh, sh, sh, sh, omega, &out), std::invalid_argument);
        EXPECT_EQ(out, 0.);
    }
}

TEST(RysEri, ErfBlockMatchesLibcintDef2TZVPPDCartesian) { erf_pins_test::check(false); }
TEST(RysEri, ErfBlockMatchesLibcintDef2TZVPPDSpherical) { erf_pins_test::check(true); }

namespace erf_deriv_test
{
using namespace ATV::cpu::scf;
using namespace ATV::cpu::scf::native;
namespace
{

const std::vector<eri_derivative_fixture::Case>& derivative_cases()
{
    static const auto cases = eri_derivative_fixture::load();
    return cases;
}

} // namespace
} // namespace erf_deriv_test

TEST(RysEri, ErfBlockContractedMolecularSphericalVsLibcint)
{
    const internal::CartToSph transform;
    double worst = 0.0;
    for (const auto& pin : erf_molecular_pins::blocks())
    {
        SCOPED_TRACE(pin.name);
        SCOPED_TRACE(pin.omega);
        std::array<native::ShellBlock, 4> shells{};
        std::array<int, 4> dims{};
        int size = 1;
        for (int axis = 0; axis < 4; ++axis)
        {
            const auto& source = pin.shells[axis];
            auto& shell = shells[axis];
            shell.l = source.l;
            shell.n_cart = (source.l + 1) * (source.l + 2) / 2;
            shell.n_prim = static_cast<int>(source.alpha.size());
            shell.alpha = source.alpha.data();
            shell.coeff = source.coeff.data();
            for (int k = 0; k < 3; ++k)
                shell.center[k] = source.xyz[k];
            dims[axis] = shell.n_cart;
            size *= shell.n_cart;
        }
        std::vector<double> values(size);
        native::rys_eri_erf_block(shells[0], shells[1], shells[2], shells[3], pin.omega, values.data());
        // Reused primitive-pair storage must refresh its geometry and seeds
        // after changing the operator, including the bare/erf identity path.
        std::vector<double> reused(size);
        native::rys_eri_erf_block(shells[0], shells[1], shells[2], shells[3], pin.omega == 0.0 ? 0.3 : 0.0,
                                  reused.data());
        std::ranges::fill(reused, 0.0);
        native::rys_eri_erf_block(shells[0], shells[1], shells[2], shells[3], pin.omega, reused.data());
        for (int i = 0; i < size; ++i)
            EXPECT_DOUBLE_EQ(values[i], reused[i]);
        // Contract one tensor axis at a time: bounded shell-local workspace.
        for (int axis = 0; axis < 4; ++axis)
        {
            int before = 1;
            int after = 1;
            for (int k = 0; k < axis; ++k)
                before *= dims[k];
            for (int k = axis + 1; k < 4; ++k)
                after *= dims[k];
            const int nc = dims[axis];
            const int ns = 2 * shells[axis].l + 1;
            const auto& matrix = transform.matrix(shells[axis].l);
            std::vector<double> next(static_cast<std::size_t>(before) * ns * after, 0.0);
            for (int i = 0; i < before; ++i)
            {
                for (int s = 0; s < ns; ++s)
                {
                    for (int j = 0; j < after; ++j)
                    {
                        for (int c = 0; c < nc; ++c)
                            next[(i * ns + s) * after + j] += matrix(c, s) * values[(i * nc + c) * after + j];
                    }
                }
            }
            values = std::move(next);
            dims[axis] = ns;
        }
        ASSERT_EQ(values.size(), pin.values.size());
        double block_error = 0.0;
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(values[i])) << i;
            block_error = std::max(block_error, std::abs(values[i] - pin.values[i]));
        }
        worst = std::max(worst, block_error);
        EXPECT_LE(block_error, 1e-8);
    }
    std::ostringstream measured;
    measured << std::scientific << std::setprecision(16) << worst;
    RecordProperty("max_abs_error_hartree", measured.str());
}

TEST(RysEri, ErfBlockDerivMatchesLibcintAllCenters)
{
    using namespace erf_deriv_test;
    for (const auto& c : derivative_cases())
    {
        for (const auto& pin : c.blocks)
        {
            SCOPED_TRACE(c.name);
            auto s = c.descriptors();
            const auto& q = pin.ids;
            const size_t n = pin.values.size() / 12;
            std::vector<double> sum(3 * n);
            std::vector<double> out(3 * n);
            for (int dc = 0; dc < 4; ++dc)
            {
                std::ranges::fill(out, 0.);
                rys_eri_erf_block_deriv(s[q[0]], s[q[1]], s[q[2]], s[q[3]], dc, pin.omega, out.data());
                for (size_t i = 0; i < out.size(); ++i)
                {
                    ASSERT_TRUE(std::isfinite(out[i]));
                    ASSERT_NEAR(out[i], pin.values[static_cast<std::size_t>(dc) * 3 * n + i], 3e-6) << dc << ":" << i;
                    sum[i] += out[i];
                }
                // Reused canonical/permutation scratch retains accumulation semantics.
                rys_eri_erf_block_deriv(s[q[0]], s[q[1]], s[q[2]], s[q[3]], dc, pin.omega, out.data());
                for (size_t i = 0; i < out.size(); ++i)
                {
                    ASSERT_NEAR(out[i], 2 * pin.values[static_cast<std::size_t>(dc) * 3 * n + i], 6e-6)
                        << dc << ":" << i;
                }
            }
            for (double v : sum)
            {
                EXPECT_NEAR(v, 0., 1e-10);
            }
        }
    }
}

TEST(RysEri, ErfBlockDerivLongContractionsVsLibcint)
{
    using namespace ATV::cpu::scf::native;
    using namespace eri_derivative_long;
    ShellBlock s[4];
    for (int i = 0; i < 4; ++i)
        s[i] = {9, alpha, coeff, {xyz[i][0], xyz[i][1], xyz[i][2]}, 0, 1, i};
    for (int op = 0; op < 2; ++op)
    {
        double value = 0.;
        rys_eri_erf_block(s[0], s[1], s[2], s[3], op ? .3 : 0., &value);
        ASSERT_TRUE(std::isfinite(value));
        EXPECT_NEAR(value, values[op], 1e-8);
        std::array<double, 3> sum{};
        for (int dc = 0; dc < 4; ++dc)
        {
            std::array<double, 3> out{};
            rys_eri_erf_block_deriv(s[0], s[1], s[2], s[3], dc, op ? .3 : 0., out.data());
            for (int ax = 0; ax < 3; ++ax)
            {
                ASSERT_TRUE(std::isfinite(out[ax]));
                EXPECT_NEAR(out[ax], derivatives[op][dc][ax], 3e-6);
                sum[ax] += out[ax];
            }
        }
        for (double v : sum)
            EXPECT_NEAR(v, 0., 1e-10);
    }
}

#endif // ATV_HAS_HF
