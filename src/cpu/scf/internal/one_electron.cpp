/// @file cpu/scf/internal/one_electron.cpp
/// @brief Native-engine implementations of the one-electron integral kernels
///        (internal::IntegralWorkspace private static members) + nuclear repulsion energy.

#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "nuclear_recurrence.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

namespace ATV::cpu::scf
{

namespace
{

/// Largest Cartesian (AB) block for orbital and auxiliary shells.
constexpr int kBlockBuf1e = kMaxNCart * kMaxNCart;

/// @brief Scatter a block's result into a symmetric matrix.
///
/// `buf` is the dense A.n_cart × B.n_cart output from a block kernel.
/// For i != j block pairs we also populate the transposed entries; for
/// diagonal block pairs the kernel already produces the whole block.
inline void scatter_block(xt::xtensor<double, 2>& M, const native::ShellBlock& A, const native::ShellBlock& B,
                          const double* buf, bool diag)
{
    const int na = A.n_cart;
    const int nb = B.n_cart;
    if (diag)
    {
        for (int ia = 0; ia < na; ++ia)
        {
            for (int ib = 0; ib < nb; ++ib)
            {
                M(A.ao_start + ia, B.ao_start + ib) = buf[ia * nb + ib];
            }
        }
    }
    else
    {
        for (int ia = 0; ia < na; ++ia)
        {
            const int i = A.ao_start + ia;
            for (int ib = 0; ib < nb; ++ib)
            {
                const int j = B.ao_start + ib;
                const double v = buf[ia * nb + ib];
                M(i, j) = v;
                M(j, i) = v;
            }
        }
    }
}

/// @brief Canonical block-pair loop: apply `kernel(A, B, buf)` to every
///        lower-triangular (i ≥ j) block pair and scatter into `M`.
template <typename Kernel>
void for_each_canonical_block_pair(xt::xtensor<double, 2>& M, const std::vector<native::ShellBlock>& blocks,
                                   Kernel&& kernel)
{
    const int nb = static_cast<int>(blocks.size());
    // Each canonical pair owns both matrix blocks. Distribute shell rows
    // dynamically.
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nb; ++i)
    {
        double buf[kBlockBuf1e];
        try
        {
            for (int j = 0; j <= i; ++j)
            {
                const auto& A = blocks[static_cast<std::size_t>(i)];
                const auto& B = blocks[static_cast<std::size_t>(j)];
                const int nab = A.n_cart * B.n_cart;
                for (int k = 0; k < nab; ++k)
                    buf[k] = 0.0;
                kernel(A, B, buf);
                scatter_block(M, A, B, buf, /*diag=*/(i == j));
            }
        }
        catch (...)
        {
#pragma omp critical(one_electron_failure)
            if (!failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}

// Explicit nonzero terms of the Cartesian-to-spherical transform. The
// coefficients come from the normalized row-major c2s of this file; the output
// is row-major.
template <int L>
inline void overlap_spherical_vector(const double* cart, const double* c, int in_stride, double* sph, int out_stride)
{
    constexpr int ns = 2 * L + 1;
    const auto term = [&](int i, int j) { return c[i * ns + j] * cart[static_cast<std::ptrdiff_t>(i) * in_stride]; };
    if constexpr (L <= 1)
    {
        for (int i = 0; i < ns; ++i)
            sph[static_cast<std::ptrdiff_t>(i) * out_stride] = term(i, i);
    }
    else if constexpr (L == 2)
    {
        sph[0] = term(1, 0);
        sph[out_stride] = term(4, 1);
        sph[std::ptrdiff_t{2} * out_stride] = term(0, 2) + term(3, 2) + term(5, 2);
        sph[std::ptrdiff_t{3} * out_stride] = term(2, 3);
        sph[std::ptrdiff_t{4} * out_stride] = term(0, 4) + term(3, 4);
    }
    else if constexpr (L == 3)
    {
        sph[0] = term(1, 0) + term(6, 0);
        sph[out_stride] = term(4, 1);
        sph[std::ptrdiff_t{2} * out_stride] = term(1, 2) + term(6, 2) + term(8, 2);
        sph[std::ptrdiff_t{3} * out_stride] = term(2, 3) + term(7, 3) + term(9, 3);
        sph[std::ptrdiff_t{4} * out_stride] = term(0, 4) + term(3, 4) + term(5, 4);
        sph[std::ptrdiff_t{5} * out_stride] = term(2, 5) + term(7, 5);
        sph[std::ptrdiff_t{6} * out_stride] = term(0, 6) + term(3, 6);
    }
    else
    {
        // Auxiliary g shells retain the generic table contraction.
        constexpr int nc = (L + 1) * (L + 2) / 2;
        for (int j = 0; j < ns; ++j)
        {
            double value = 0;
            for (int i = 0; i < nc; ++i)
            {
                if (c[i * ns + j] != 0)
                    value += term(i, j);
            }
            sph[static_cast<std::ptrdiff_t>(j) * out_stride] = value;
        }
    }
}

template <int L>
void overlap_ket_transform(const double* cart, const double* c, int nbra, double* sph)
{
    constexpr int nc = (L + 1) * (L + 2) / 2;
    constexpr int ns = 2 * L + 1;
    for (int i = 0; i < nbra; ++i)
    {
        overlap_spherical_vector<L>(cart + static_cast<std::ptrdiff_t>(i) * nc, c, 1,
                                    sph + static_cast<std::ptrdiff_t>(i) * ns, 1);
    }
}

template <int L>
void overlap_bra_transform(const double* ket, const double* c, int nket, double* out, int ld)
{
    for (int j = 0; j < nket; ++j)
        overlap_spherical_vector<L>(ket + j, c, nket, out + j, ld);
}

} // anonymous namespace

// Shell pairs are scheduled dynamically; each block is transformed locally.
xt::xtensor<double, 2> internal::IntegralWorkspace::overlap(const ShellList& shells, xt::xtensor<double, 2>* transform)
{
    const auto blocks = blocks_from_shells(shells.shells);
    const int nb = static_cast<int>(blocks.size());
    const int n = shells.n_basis;
    if (!transform)
    {
        xt::xtensor<double, 2> S = xt::zeros<double>({n, n});
        for_each_canonical_block_pair(S, blocks, native::overlap_block);
        return S;
    }

    // Diagonal blocks determine exactly the same row and column
    // self-normalization as the former complete Cartesian-matrix recipe.
    using Block = std::array<double, kBlockBuf1e>;
    std::vector<Block> diagonal(nb);
    std::vector<Block> local(nb);
    std::vector<int> offset(nb + 1, 0);
    for (int i = 0; i < nb; ++i)
        offset[i + 1] = offset[i] + 2 * blocks[i].l + 1;
    const int nsph = offset[nb];
    auto& c2s = *transform;
    // Each normalization worker initializes complete Cartesian rows; all
    // off-shell entries remain exactly zero without a serial first touch.
    c2s = xt::empty<double>({n, nsph});
    const internal::CartToSph tables;
    static constexpr void (*ket_transform[])(const double*, const double*, int, double*) = {
        overlap_ket_transform<0>, overlap_ket_transform<1>, overlap_ket_transform<2>, overlap_ket_transform<3>,
        overlap_ket_transform<4>};
    static constexpr void (*bra_transform[])(const double*, const double*, int, double*, int) = {
        overlap_bra_transform<0>, overlap_bra_transform<1>, overlap_bra_transform<2>, overlap_bra_transform<3>,
        overlap_bra_transform<4>};
#pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < nb; ++b)
    {
        const auto& shell = blocks[b];
        const int nc = shell.n_cart;
        const int ns = 2 * shell.l + 1;
        std::fill_n(c2s.data() + static_cast<std::ptrdiff_t>(shell.ao_start) * nsph, nc * nsph, 0.0);
        auto& diag = diagonal[b];
        native::overlap_block(shell, shell, diag.data());
        const auto& m = tables.block(shell.l);
        for (int j = 0; j < ns; ++j)
        {
            double v[kMaxNCart];
            for (int i = 0; i < nc; ++i)
                v[i] = m(i, j) / std::sqrt(diag[i * nc + i]);
            double nrm2 = 0;
            for (int i = 0; i < nc; ++i)
            {
                for (int k = 0; k < nc; ++k)
                    nrm2 += v[i] * diag[i * nc + k] * v[k];
            }
            const double inv = 1.0 / std::sqrt(nrm2);
            for (int i = 0; i < nc; ++i)
            {
                const double value = v[i] * inv;
                local[b][i * ns + j] = value;
                c2s(shell.ao_start + i, offset[b] + j) = value;
            }
        }
    }
    // GTOint2c also allocates uninitialized output: the lower block triangle
    // (including every diagonal block) and final symmetry pass write it all.
    xt::xtensor<double, 2> S = xt::empty<double>({nsph, nsph});
#pragma omp parallel
    {
        double buf[kBlockBuf1e];
        double ket[kBlockBuf1e];
        // A worker owns complete output shell rows. Publish the other
        // triangle after contraction, as in GTOint2c, to avoid competing
        // cache-line writes by unrelated shell-pair workers.
#pragma omp for schedule(dynamic, 1)
        for (int a = 0; a < nb; ++a)
        {
            for (int b = 0; b <= a; ++b)
            {
                const auto& A = blocks[a];
                const auto& B = blocks[b];
                const int ns = 2 * B.l + 1;
                const double* block = nullptr;
                if (a == b)
                {
                    block = diagonal[a].data();
                }
                else
                {
                    std::fill_n(buf, A.n_cart * B.n_cart, 0.0);
                    native::overlap_block(A, B, buf);
                    block = buf;
                }
                // c2s_sph_1e: explicit ket then bra, with normalized local
                // coefficients. The bra writes only this worker's output rows.
                ket_transform[B.l](block, local[b].data(), A.n_cart, ket);
                bra_transform[A.l](ket, local[a].data(), ns,
                                   S.data() + static_cast<std::ptrdiff_t>(offset[a]) * nsph + offset[b], nsph);
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < nsph; ++i)
    {
        for (int j = i + 1; j < nsph; ++j)
            S(i, j) = S(j, i);
    }
    return S;
}

xt::xtensor<double, 2> internal::IntegralWorkspace::kinetic(const ShellList& shells)
{
    const int n = shells.n_basis;
    xt::xtensor<double, 2> T = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    for_each_canonical_block_pair(T, blocks, [](const native::ShellBlock& A, const native::ShellBlock& B, double* buf) {
        native::kinetic_block(A, B, buf);
    });
    return T;
}

xt::xtensor<double, 2> internal::IntegralWorkspace::nuclear_attraction(const ShellList& shells, const AtomList& atoms)
{
    const int n = shells.n_basis;
    const int natm = static_cast<int>(atoms.atoms.size());
    xt::xtensor<double, 2> V = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    for_each_canonical_block_pair(V, blocks,
                                  [&](const native::ShellBlock& A, const native::ShellBlock& B, double* buf) {
                                      native::nuclear_block(A, B, atoms.atoms.data(), natm, buf);
                                  });
    return V;
}

namespace
{

/// @brief Cartesian pVp shell-block: Σ_d ⟨∂A|V|∂B⟩ with V = −Σ Z/r.
void pvp_block(const native::ShellBlock& A, const native::ShellBlock& B, const native::Atom* atoms, int natm,
               double* out)
{
    int a_ang[kMaxNCart][3];
    int b_ang[kMaxNCart][3];
    fill_cart_comps(A.l, a_ang);
    fill_cart_comps(B.l, b_ang);

    for (int p = 0; p < A.n_prim; ++p)
    {
        for (int q = 0; q < B.n_prim; ++q)
        {
            const double aa = A.alpha[p];
            const double ab = B.alpha[q];
            const double gamma = aa + ab;
            const double mu = aa * ab / gamma;
            const double R2_AB = (A.center[0] - B.center[0]) * (A.center[0] - B.center[0]) +
                                 (A.center[1] - B.center[1]) * (A.center[1] - B.center[1]) +
                                 (A.center[2] - B.center[2]) * (A.center[2] - B.center[2]);
            const double K_AB = std::exp(-mu * R2_AB);
            const double cpq = A.coeff[p] * B.coeff[q];

            double P_c[3];
            for (int d = 0; d < 3; ++d)
                P_c[d] = (aa * A.center[d] + ab * B.center[d]) / gamma;
            using namespace internal::nuclear;
            for (int c = 0; c < natm; ++c)
            {
                if (!atoms[c].Z)
                    continue;
                const double factor = -atoms[c].Z * 2.0 * units::pi / gamma * K_AB * cpq;
                integrate(B.l + 1, A.l + B.l + 2, gamma, P_c, A.center, B.center, atoms[c].pos, factor,
                          [&](const Recurrence& root) {
                              for (int ia = 0; ia < A.n_cart; ++ia)
                              {
                                  for (int ib = 0; ib < B.n_cart; ++ib)
                                  {
                                      const auto* i = a_ang[ia];
                                      const auto* j = b_ang[ib];
                                      const auto v = root.moments(i, j);
                                      for (int t = 0; t < 3; ++t)
                                      {
                                          out[ia * B.n_cart + ib] +=
                                              didj(root.g[t], i[t], j[t], aa, ab) * v[(t + 1) % 3] * v[(t + 2) % 3];
                                      }
                                  }
                              }
                          });
            }
        }
    }
}

} // namespace

xt::xtensor<double, 2> internal::IntegralWorkspace::pvp(const ShellList& shells, const AtomList& atoms)
{
    const int n = shells.n_basis;
    const int natm = static_cast<int>(atoms.atoms.size());
    xt::xtensor<double, 2> Wmat = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    for_each_canonical_block_pair(Wmat, blocks,
                                  [&](const native::ShellBlock& A, const native::ShellBlock& B, double* buf) {
                                      pvp_block(A, B, atoms.atoms.data(), natm, buf);
                                  });
    return Wmat;
}

double nuclear_repulsion_energy(const AtomList& atoms)
{
    const int natm = static_cast<int>(atoms.atoms.size());
    double e = 0.0;
    for (int a = 0; a < natm; ++a)
    {
        for (int b = a + 1; b < natm; ++b)
        {
            const double dx = atoms.atoms[a].pos[0] - atoms.atoms[b].pos[0];
            const double dy = atoms.atoms[a].pos[1] - atoms.atoms[b].pos[1];
            const double dz = atoms.atoms[a].pos[2] - atoms.atoms[b].pos[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            e += static_cast<double>(atoms.atoms[a].Z * atoms.atoms[b].Z) / r;
        }
    }
    return e;
}

} // namespace ATV::cpu::scf

namespace ATV::cpu::scf
{

namespace
{

/// 1D integral I(la, lb, e) = ∫ (x−A)^la (x−B)^lb (x−C)^e exp(−p(x−P)²) dx
/// via binomial expansion about the Gaussian product centre P and the
/// even-moment closed form ∫ x^n e^{−px²} dx = (n−1)!! / (2p)^{n/2} √(π/p).
double moment_1d(int la, int lb, int e, double pa, double pb, double pc, double p)
{
    auto binom = [](int n, int k) {
        double r = 1.0;
        for (int i = 1; i <= k; ++i)
            r = r * (n - k + i) / i;
        return r;
    };
    const double spi = std::sqrt(units::pi / p);
    double acc = 0.0;
    for (int i = 0; i <= la; ++i)
    {
        for (int j = 0; j <= lb; ++j)
        {
            for (int k = 0; k <= e; ++k)
            {
                const int n = i + j + k;
                if (n % 2)
                    continue;
                double dfac = 1.0; // (n−1)!!
                for (int m = n - 1; m > 1; m -= 2)
                    dfac *= m;
                acc += binom(la, i) * binom(lb, j) * binom(e, k) * std::pow(pa, la - i) * std::pow(pb, lb - j) *
                       std::pow(pc, e - k) * dfac / std::pow(2.0 * p, n / 2.0) * spi;
            }
        }
    }
    return acc;
}

} // namespace

MultipoleIntegrals::MultipoleIntegrals(const native::Shell* shells, int n_ao, const double* origin_bohr)
{
    static const int kPow[9][3] = {// m1: x,y,z; m2: xx,xy,xz,yy,yz,zz
                                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 0, 0}, {1, 1, 0},
                                   {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
    xt::xtensor<double, 2>* out[9];
    for (int a = 0; a < 3; ++a)
    {
        m1_[a] = xt::zeros<double>({static_cast<std::size_t>(n_ao), static_cast<std::size_t>(n_ao)});
        out[a] = &m1_[a];
    }
    for (int k = 0; k < 6; ++k)
    {
        m2_[k] = xt::zeros<double>({static_cast<std::size_t>(n_ao), static_cast<std::size_t>(n_ao)});
        out[3 + k] = &m2_[k];
    }

    int ca[3];
    int cb[3];
    for (int i = 0; i < n_ao; ++i)
    {
        const auto& A = shells[i];
        int compsA[kMaxNCart][3];
        fill_cart_comps(A.l, compsA);
        for (int c = 0; c < 3; ++c)
            ca[c] = compsA[A.cart][c];
        for (int j = 0; j <= i; ++j)
        {
            const auto& B = shells[j];
            int compsB[kMaxNCart][3];
            fill_cart_comps(B.l, compsB);
            for (int c = 0; c < 3; ++c)
                cb[c] = compsB[B.cart][c];

            double acc[9] = {};
            for (int pa = 0; pa < A.n_prim; ++pa)
            {
                for (int pb = 0; pb < B.n_prim; ++pb)
                {
                    const double a = A.alpha[pa];
                    const double b = B.alpha[pb];
                    const double p = a + b;
                    const double cc = A.coeff[pa] * B.coeff[pb];
                    double pre = cc;
                    double P[3];
                    double PA[3];
                    double PB[3];
                    double PC[3];
                    double r2 = 0.0;
                    for (int c = 0; c < 3; ++c)
                    {
                        const double d = A.center[c] - B.center[c];
                        r2 += d * d;
                        P[c] = (a * A.center[c] + b * B.center[c]) / p;
                        PA[c] = P[c] - A.center[c];
                        PB[c] = P[c] - B.center[c];
                        PC[c] = P[c] - origin_bohr[c];
                    }
                    pre *= std::exp(-a * b / p * r2);
                    // Per-axis 1D moments up to e = 2 (reused across the 9
                    // operators for this primitive pair).
                    double I[3][3]; // [axis][e]
                    for (int c = 0; c < 3; ++c)
                    {
                        for (int e = 0; e < 3; ++e)
                            I[c][e] = moment_1d(ca[c], cb[c], e, PA[c], PB[c], PC[c], p);
                    }
                    for (int op = 0; op < 9; ++op)
                    {
                        double v = pre;
                        for (int c = 0; c < 3; ++c)
                            v *= I[c][kPow[op][c]];
                        acc[op] += v;
                    }
                }
            }
            for (int op = 0; op < 9; ++op)
            {
                (*out[op])(i, j) = acc[op];
                (*out[op])(j, i) = acc[op];
            }
        }
    }
}

} // namespace ATV::cpu::scf

// Shell-pair overlap and independent center derivatives, contracted with the
// frozen spin-summed W. Primitives are contracted in source order, outputs are
// row-major, the stored normalized c2s is used, shell IDs are explicit and
// nothing is screened.
#include "atomiverse/cpu/scf/internal/overlap_derivatives.h"
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
namespace
{
constexpr int kResponseCart = kMaxNCartOrbital;
struct ResponseShell
{
    int l, owner, cart, sph;
    double center[3];
    std::vector<double> alpha, coeff;
    std::array<double, static_cast<std::size_t>(kResponseCart) * (2 * kMaxLOrbital + 1)> c2s{};
};
struct ResponsePair
{
    int a, b;
    std::size_t cart, sph;
};
struct ResponseLayout
{
    int angular_a[kResponseCart][3], angular_b[kResponseCart][3];
    ResponseLayout(int la, int lb)
    {
        fill_cart_comps(la, angular_a);
        fill_cart_comps(lb, angular_b);
    }
};
// One leg's moments: up to g+1 on each center (the +1 derivative spaces).
constexpr int kResponseLeg = kMaxLOrbital + 2;
struct ResponseWorker
{
    double g[3][kResponseLeg][kResponseLeg];
    double ket[kResponseCart * kResponseCart];
};

// g[i][j] = int (x-A)^i (x-B)^j exp(-gamma (x-P)^2) dx, expanded about the
// Gaussian product centre P from the even moments of the Gaussian. Every
// term is bounded by the result's own scale for any exponent ratio, so the
// tables are accurate in double precision. (An HRR transfer from a diffuse
// base centre to a tight one subtracts moments of size |AB|^n and needed
// x87 extended precision, which long double does not provide on arm64.)
void response_leg(double pa, double pb, double inv2, double m0, int na, int nb, double (*g)[kResponseLeg])
{
    constexpr double binomial[kResponseLeg][kResponseLeg] = {{1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 2, 1, 0, 0},
                                                             {1, 3, 3, 1, 0}, {1, 4, 6, 4, 1}, {1, 5, 10, 10, 5, 1}};
    double moment[2 * kResponseLeg - 1] = {};
    double powa[kResponseLeg];
    double powb[kResponseLeg];
    moment[0] = m0;
    for (int n = 2; n <= na + nb; n += 2)
        moment[n] = (n - 1) * inv2 * moment[n - 2];
    powa[0] = powb[0] = 1;
    for (int n = 1; n <= std::max(na, nb); ++n)
    {
        powa[n] = powa[n - 1] * pa;
        powb[n] = powb[n - 1] * pb;
    }
    for (int i = 0; i <= na; ++i)
    {
        for (int j = 0; j <= nb; ++j)
        {
            double sum = 0;
            for (int k = 0; k <= i; ++k)
            {
                for (int l = (k & 1); l <= j; l += 2)
                    sum += binomial[i][k] * binomial[j][l] * powa[i - k] * powb[j - l] * moment[k + l];
            }
            g[i][j] = sum;
        }
    }
}

// Nuclear-centre derivatives of the Cartesian overlap block for both centres.
void response_pair(const ResponseShell& a, const ResponseShell& b, const ResponseLayout& m, ResponseWorker& scratch,
                   double* out)
{
    const int na = n_cart_of(a.l);
    const int nb = n_cart_of(b.l);
    const int count = na * nb;
    std::fill_n(out, 6 * count, 0.0);
    double ab_vec[3];
    double rr = 0;
    for (int d = 0; d < 3; ++d)
    {
        ab_vec[d] = a.center[d] - b.center[d];
        rr += ab_vec[d] * ab_vec[d];
    }
    for (std::size_t p = 0; p < a.alpha.size(); ++p)
    {
        for (std::size_t q = 0; q < b.alpha.size(); ++q)
        {
            const double aa = a.alpha[p];
            const double ab = b.alpha[q];
            const double gamma = aa + ab;
            const double inv = 1.0 / gamma;
            const double inv2 = 0.5 * inv;
            const double factor = a.coeff[p] * b.coeff[q] * std::exp(-rr * aa * ab * inv) * units::pi *
                                  std::sqrt(units::pi) * inv * std::sqrt(inv);
            // P - A = -ab/gamma (A - B) and P - B = aa/gamma (A - B): relative
            // displacements, never differences of large absolute centres.
            for (int d = 0; d < 3; ++d)
            {
                response_leg(-ab * inv * ab_vec[d], aa * inv * ab_vec[d], inv2, d == 2 ? factor : 1.0, a.l + 1, b.l + 1,
                             scratch.g[d]);
            }
            for (int i = 0; i < na; ++i)
            {
                for (int j = 0; j < nb; ++j)
                {
                    const int ij = i * nb + j;
                    const int* la_xyz = m.angular_a[i];
                    const int* lb_xyz = m.angular_b[j];
                    const double x = scratch.g[0][la_xyz[0]][lb_xyz[0]];
                    const double y = scratch.g[1][la_xyz[1]][lb_xyz[1]];
                    const double z = scratch.g[2][la_xyz[2]][lb_xyz[2]];
                    const double other[] = {y * z, x * z, x * y};
                    for (int d = 0; d < 3; ++d)
                    {
                        const auto& g = scratch.g[d];
                        const int la = la_xyz[d];
                        const int lb = lb_xyz[d];
                        // Minus the spatial nabla = nuclear center derivative.
                        // Evaluate each center; never obtain the second by negation.
                        double va = 2 * aa * g[la + 1][lb];
                        double vb = 2 * ab * g[la][lb + 1];
                        if (la)
                            va -= la * g[la - 1][lb];
                        if (lb)
                            vb -= lb * g[la][lb - 1];
                        out[d * count + ij] += va * other[d];
                        out[(3 + d) * count + ij] += vb * other[d];
                    }
                }
            }
        }
    }
}

/// Check the Cartesian components of the shell at `i` against each other and copy them with their c2s block.
ResponseShell read_shell(const std::vector<native::Atom>& atoms, const std::vector<native::Shell>& shells,
                         const std::vector<int>& owners, int i, int sloc, int nout, const std::vector<double>& c2s)
{
    const int n_shells = static_cast<int>(shells.size());
    const bool spherical = !c2s.empty();
    const auto& s = shells[i];
    if (s.l < 0 || s.l > kMaxLOrbital || s.cart != 0 || s.n_prim < 1 || !s.alpha || !s.coeff)
        throw std::invalid_argument("OverlapDerivatives requires complete s/p/d/f/g shells");
    const int nc = n_cart_of(s.l);
    const int ns = 2 * s.l + 1;
    const int owner = owners[i];
    if (i + nc > n_shells || owner < 0 || owner >= static_cast<int>(atoms.size()) || (spherical && sloc + ns > nout))
        throw std::invalid_argument("OverlapDerivatives shell/owner dimensions");
    ResponseShell shell{s.l, owner, i, sloc, {s.center[0], s.center[1], s.center[2]}, {}, {}, {}};
    for (int d = 0; d < 3; ++d)
    {
        if (!std::isfinite(s.center[d]) || s.center[d] != atoms[owner].pos[d])
            throw std::invalid_argument("OverlapDerivatives explicit owner/center mismatch");
    }
    for (int k = 0; k < nc; ++k)
    {
        const auto& t = shells[i + k];
        if (t.l != s.l || t.cart != k || t.n_prim != s.n_prim || owners[i + k] != owner || !t.alpha || !t.coeff ||
            !std::equal(t.center, t.center + 3, s.center) || !std::equal(t.alpha, t.alpha + t.n_prim, s.alpha) ||
            !std::equal(t.coeff, t.coeff + t.n_prim, s.coeff))
            throw std::invalid_argument("OverlapDerivatives malformed shell identity");
        if (spherical)
        {
            for (int j = 0; j < nout; ++j)
            {
                const double value = c2s[static_cast<std::size_t>(i + k) * nout + j];
                if (!std::isfinite(value) || ((j < sloc || j >= sloc + ns) && value != 0))
                {
                    throw std::invalid_argument("OverlapDerivatives transform mixes shell "
                                                "identities");
                }
                if (j >= sloc && j < sloc + ns)
                    shell.c2s[k * ns + j - sloc] = value;
            }
        }
    }
    for (int j = 0; spherical && j < ns; ++j)
    {
        bool nonzero = false;
        for (int k = 0; k < nc; ++k)
            nonzero |= shell.c2s[k * ns + j] != 0;
        if (!nonzero)
            throw std::invalid_argument("OverlapDerivatives empty c2s column");
    }
    for (int k = 0; k < s.n_prim; ++k)
    {
        if (!(s.alpha[k] > 0) || !std::isfinite(s.alpha[k]) || !std::isfinite(s.coeff[k]))
            throw std::invalid_argument("OverlapDerivatives invalid primitive");
        shell.alpha.push_back(s.alpha[k]);
        shell.coeff.push_back(s.coeff[k]);
    }
    return shell;
}
} // namespace

struct OverlapDerivatives::Impl
{
    int natm = 0, nc = 0, ns = 0;
    bool spherical = false;
    std::size_t bytes = 0;
    std::vector<ResponseShell> shells;
    std::vector<ResponsePair> pairs;
    std::vector<ResponseLayout> layouts;
    std::vector<ResponseWorker> workers;
    std::vector<double> cart, sph, pulay, partial, wcart, dual;
};
OverlapDerivatives::OverlapDerivatives() = default;
OverlapDerivatives::~OverlapDerivatives() = default;

void OverlapDerivatives::build(const std::vector<native::Atom>& atoms, const std::vector<native::Shell>& shells,
                               const std::vector<int>& owners, int nout, const std::vector<double>& c2s,
                               std::size_t budget)
{
    auto p = std::make_unique<Impl>();
    if (shells.empty() && owners.empty() && c2s.empty() && nout == 0 && atoms.empty())
    {
        p->bytes = sizeof(Impl);
        if (p->bytes > budget)
            throw std::length_error("OverlapDerivatives workspace budget");
        impl_ = std::move(p);
        return;
    }
    if (shells.empty() || atoms.empty() || owners.size() != shells.size() ||
        shells.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) || nout < 1)
        throw std::invalid_argument("OverlapDerivatives requires atoms, AO shells and owners");
    p->natm = static_cast<int>(atoms.size());
    p->nc = static_cast<int>(shells.size());
    p->ns = nout;
    p->spherical = !c2s.empty();
    if ((!p->spherical && nout != p->nc) || (p->spherical && c2s.size() != static_cast<std::size_t>(p->nc) * nout))
        throw std::invalid_argument("OverlapDerivatives transform dimensions");
    for (const auto& atom : atoms)
    {
        for (double x : atom.pos)
        {
            if (!std::isfinite(x))
                throw std::invalid_argument("OverlapDerivatives nonfinite geometry");
        }
    }
    int sloc = 0;
    for (int i = 0; i < p->nc;)
    {
        ResponseShell shell = read_shell(atoms, shells, owners, i, sloc, nout, c2s);
        const int l = shell.l;
        p->shells.push_back(std::move(shell));
        sloc += 2 * l + 1;
        i += n_cart_of(l);
    }
    if (p->spherical && sloc != nout)
        throw std::invalid_argument("OverlapDerivatives spherical AO dimension");
    const std::size_t nb = p->shells.size();
    const std::size_t np = nb * (nb + 1) / 2;
    if (np > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        np > budget / (sizeof(ResponsePair) + 12 * sizeof(double)))
        throw std::length_error("OverlapDerivatives pair topology exceeds budget");
    std::size_t cart_size = 0;
    std::size_t sph_size = 0;
    p->pairs.reserve(np);
    for (int a = 0; a < static_cast<int>(nb); ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            p->pairs.push_back({a, b, cart_size, sph_size});
            cart_size += std::size_t{6} * n_cart_of(p->shells[a].l) * n_cart_of(p->shells[b].l);
            if (p->spherical)
                sph_size += std::size_t{6} * (2 * p->shells[a].l + 1) * (2 * p->shells[b].l + 1);
        }
    }
    p->layouts.reserve((static_cast<std::size_t>(kMaxLOrbital) + 1) * (kMaxLOrbital + 1));
    for (int a = 0; a <= kMaxLOrbital; ++a)
    {
        for (int b = 0; b <= kMaxLOrbital; ++b)
            p->layouts.emplace_back(a, b);
    }
    // Account capacity, not just logical output lengths. No per-call allocation.
    p->bytes = sizeof(Impl) + p->shells.capacity() * sizeof(ResponseShell) +
               p->pairs.capacity() * sizeof(ResponsePair) + p->layouts.capacity() * sizeof(ResponseLayout);
    for (const auto& s : p->shells)
        p->bytes += (s.alpha.capacity() + s.coeff.capacity()) * sizeof(double);
    auto admit = [&](std::size_t count) {
        if (p->bytes > budget || count > (budget - p->bytes) / sizeof(double))
            throw std::length_error("OverlapDerivatives workspace budget");
        p->bytes += count * sizeof(double);
    };
    const std::size_t wc_size = static_cast<std::size_t>(p->nc) * p->nc;
    const std::size_t dual_size = p->spherical ? static_cast<std::size_t>(p->nc) * nout : 0;
    admit(cart_size);
    admit(sph_size);
    admit(3 * nb);
    admit(6 * np);
    admit(wc_size);
    admit(dual_size);
    const int workers = std::max(1, omp_get_max_threads());
    if (static_cast<std::size_t>(workers) > (budget - p->bytes) / sizeof(ResponseWorker))
        throw std::length_error("OverlapDerivatives worker scratch budget");
    p->workers.resize(workers);
    p->bytes += p->workers.capacity() * sizeof(ResponseWorker);
    p->cart.resize(cart_size);
    p->sph.resize(sph_size);
    p->pulay.resize(3 * nb);
    p->partial.resize(6 * np);
    p->wcart.resize(wc_size);
    p->dual.resize(dual_size);
    impl_ = std::move(p);
}

void OverlapDerivatives::refresh_geometry(const double* xyz)
{
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    if (impl_->natm && !xyz)
        throw std::invalid_argument("OverlapDerivatives geometry required");
    auto& p = *impl_;
    for (int i = 0; i < 3 * p.natm; ++i)
    {
        if (!std::isfinite(xyz[i]))
            throw std::invalid_argument("OverlapDerivatives nonfinite geometry");
    }
    for (auto& s : p.shells)
        std::copy_n(xyz + std::ptrdiff_t{3} * s.owner, 3, s.center);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): loops over shell pairs with the transforms inlined
void OverlapDerivatives::compute(const double* w, const double* beta)
{
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    if (impl_->ns && !w)
        throw std::invalid_argument("OverlapDerivatives W required");
    auto& p = *impl_;
    const int nb = static_cast<int>(p.shells.size());
    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores): num_threads reads it
    const int nt = static_cast<int>(p.workers.size());
    const int nc = p.nc;
    const int ns = p.ns;
    if (!nb)
        return;
    // C(Walpha+Wbeta)C^T once per call. The stored c2s is shell diagonal:
    // applying its two exact local factors avoids multiplying structural zeros.
    // No density symmetrization: W_ab + transpose(W_ba) is used below.
    if (p.spherical)
    {
#pragma omp parallel num_threads(nt)
        {
#pragma omp for schedule(static)
            for (int a = 0; a < nb; ++a)
            {
                const auto& A = p.shells[a];
                const int ca = n_cart_of(A.l);
                const int sa = 2 * A.l + 1;
                for (int i = 0; i < ca; ++i)
                {
                    for (int j = 0; j < ns; ++j)
                    {
                        double value = 0;
                        for (int k = 0; k < sa; ++k)
                        {
                            const double c = A.c2s[i * sa + k];
                            if (c != 0)
                            {
                                const auto index = static_cast<std::size_t>(A.sph + k) * ns + j;
                                value += c * (w[index] + (beta ? beta[index] : 0));
                            }
                        }
                        p.dual[static_cast<std::size_t>(A.cart + i) * ns + j] = value;
                    }
                }
            }
#pragma omp for schedule(static)
            for (int i = 0; i < nc; ++i)
            {
                for (const auto& B : p.shells)
                {
                    const int cb = n_cart_of(B.l);
                    const int sb = 2 * B.l + 1;
                    for (int j = 0; j < cb; ++j)
                    {
                        double value = 0;
                        for (int k = 0; k < sb; ++k)
                            value += p.dual[static_cast<std::size_t>(i) * ns + B.sph + k] * B.c2s[j * sb + k];
                        p.wcart[static_cast<std::size_t>(i) * nc + B.cart + j] = value;
                    }
                }
            }
        }
    }
    else
    {
#pragma omp parallel for num_threads(nt) schedule(static)
        for (std::size_t i = 0; i < p.wcart.size(); ++i)
            p.wcart[i] = w[i] + (beta ? beta[i] : 0);
    }
#pragma omp parallel num_threads(nt)
    {
        auto& scratch = p.workers[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 4)
        for (int pair = 0; pair < static_cast<int>(p.pairs.size()); ++pair)
        {
            const auto& ab = p.pairs[pair];
            const auto& A = p.shells[ab.a];
            const auto& B = p.shells[ab.b];
            const int ca = n_cart_of(A.l);
            const int cb = n_cart_of(B.l);
            const int count = ca * cb;
            double* out = p.cart.data() + ab.cart;
            response_pair(A, B, p.layouts[(kMaxLOrbital + 1) * A.l + B.l], scratch, out);
            double* partial = p.partial.data() + std::ptrdiff_t{6} * pair;
            std::fill_n(partial, 6, 0.0);
            for (int i = 0; i < ca; ++i)
            {
                for (int j = 0; j < cb; ++j)
                {
                    const double weight =
                        p.wcart[static_cast<std::size_t>(A.cart + i) * nc + B.cart + j] +
                        (ab.a == ab.b ? 0 : p.wcart[static_cast<std::size_t>(B.cart + j) * nc + A.cart + i]);
                    for (int k = 0; k < 6; ++k)
                        partial[k] -= weight * out[k * count + i * cb + j];
                }
            }
            if (p.spherical)
            {
                const int sa = 2 * A.l + 1;
                const int sb = 2 * B.l + 1;
                for (int k = 0; k < 6; ++k)
                {
                    // c2s_sph_1e: ket then bra. Honor every stored local
                    // coefficient, including an independently rotated shell.
                    for (int i = 0; i < ca; ++i)
                    {
                        for (int j = 0; j < sb; ++j)
                        {
                            double value = 0;
                            for (int t = 0; t < cb; ++t)
                            {
                                const double c = B.c2s[t * sb + j];
                                if (c != 0)
                                    value += out[k * count + i * cb + t] * c;
                            }
                            scratch.ket[i * sb + j] = value;
                        }
                    }
                    for (int i = 0; i < sa; ++i)
                    {
                        for (int j = 0; j < sb; ++j)
                        {
                            double value = 0;
                            for (int t = 0; t < ca; ++t)
                            {
                                const double c = A.c2s[t * sa + i];
                                if (c != 0)
                                    value += c * scratch.ket[t * sb + j];
                            }
                            p.sph[ab.sph + static_cast<std::size_t>(k) * sa * sb + static_cast<std::size_t>(i) * sb +
                                  j] = value;
                        }
                    }
                }
            }
        }
    }
    // Deterministic source-order reduction BEFORE atom scatter. Diagonal
    // shell pairs contribute both independently evaluated legs to one shell.
    std::ranges::fill(p.pulay, 0.0);
    for (std::size_t i = 0; i < p.pairs.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            p.pulay[3 * p.pairs[i].a + d] += p.partial[6 * i + d];
            p.pulay[3 * p.pairs[i].b + d] += p.partial[6 * i + 3 + d];
        }
    }
}
void OverlapDerivatives::reset()
{
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    auto& p = *impl_;
    std::ranges::fill(p.cart, 0.0);
    std::ranges::fill(p.sph, 0.0);
    std::ranges::fill(p.pulay, 0.0);
}
const double* OverlapDerivatives::block(int a, int b, bool spherical) const
{
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    const auto& p = *impl_;
    if (a < 0 || b < 0 || a >= static_cast<int>(p.shells.size()) || b > a)
        throw std::out_of_range("OverlapDerivatives canonical a>=b required");
    if (spherical && !p.spherical)
        throw std::invalid_argument("OverlapDerivatives c2s required");
    const auto& pair = p.pairs[static_cast<std::size_t>(a) * (a + 1) / 2 + b];
    return spherical ? p.sph.data() + pair.sph : p.cart.data() + pair.cart;
}
const double* OverlapDerivatives::cartesian_blocks() const
{
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    return impl_->cart.data();
}
const double* OverlapDerivatives::spherical_blocks() const
{
    if (!impl_ || !impl_->spherical)
        throw std::logic_error("OverlapDerivatives spherical build required");
    return impl_->sph.data();
}
const double* OverlapDerivatives::shell_pulay() const
{
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    return impl_->pulay.data();
}
std::size_t OverlapDerivatives::cartesian_size() const { return impl_ ? impl_->cart.size() : 0; }
std::size_t OverlapDerivatives::spherical_size() const { return impl_ ? impl_->sph.size() : 0; }
int OverlapDerivatives::block_count() const { return impl_ ? static_cast<int>(impl_->shells.size()) : 0; }
int OverlapDerivatives::pair_count() const { return impl_ ? static_cast<int>(impl_->pairs.size()) : 0; }
std::size_t OverlapDerivatives::workspace_bytes() const { return impl_ ? impl_->bytes : 0; }
} // namespace ATV::cpu::scf::internal
