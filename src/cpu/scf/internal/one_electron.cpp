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

constexpr void (*ket_transform[])(const double*, const double*, int, double*) = {
    overlap_ket_transform<0>, overlap_ket_transform<1>, overlap_ket_transform<2>,
    overlap_ket_transform<3>, overlap_ket_transform<4>, overlap_ket_transform<5>};
constexpr void (*bra_transform[])(const double*, const double*, int, double*,
                                  int) = {overlap_bra_transform<0>, overlap_bra_transform<1>, overlap_bra_transform<2>,
                                          overlap_bra_transform<3>, overlap_bra_transform<4>, overlap_bra_transform<5>};

using Block = std::array<double, kBlockBuf1e>;

// Normalize each angular combination against its own Cartesian self-block.
void normalize_shell(const internal::CartToSph& tables, const native::ShellBlock& shell, Block& diag, Block& local)
{
    const int nc = shell.n_cart;
    const int ns = 2 * shell.l + 1;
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
            local[i * ns + j] = v[i] * inv;
    }
}

struct OverlapAxis
{
    std::vector<native::ShellBlock> blocks;
    std::vector<int> offset;
    std::vector<Block> local;

    explicit OverlapAxis(const ShellList& shells) : blocks(blocks_from_shells(shells.shells)), offset(blocks.size() + 1)
    {
        const bool spherical = angular_convention(shells.basis) == basis_data::AngularConvention::Spherical;
        if (spherical)
            local.resize(blocks.size());
        const internal::CartToSph tables;
        for (size_t i = 0; i < blocks.size(); ++i)
        {
            const auto& shell = blocks[i];
            offset[i + 1] = offset[i] + (spherical ? 2 * shell.l + 1 : shell.n_cart);
            if (spherical)
            {
                Block diag{};
                normalize_shell(tables, shell, diag, local[i]);
            }
        }
    }
};
} // anonymous namespace

xt::xtensor<double, 2> internal::cross_overlap(const ShellList& target, const ShellList& source)
{
    const OverlapAxis bra(target);
    const OverlapAxis ket(source);
    const int ld = ket.offset.back();
    xt::xtensor<double, 2> result = xt::empty<double>({bra.offset.back(), ld});
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t a = 0; a < bra.blocks.size(); ++a)
    {
        const auto& A = bra.blocks[a];
        double cart[kBlockBuf1e];
        double right[kBlockBuf1e];
        for (size_t b = 0; b < ket.blocks.size(); ++b)
        {
            const auto& B = ket.blocks[b];
            std::fill_n(cart, A.n_cart * B.n_cart, 0.);
            native::overlap_block(A, B, cart);
            const int width = ket.offset[b + 1] - ket.offset[b];
            const double* block = cart;
            if (!ket.local.empty())
            {
                ket_transform[B.l](cart, ket.local[b].data(), A.n_cart, right);
                block = right;
            }
            double* out = result.data() + static_cast<std::ptrdiff_t>(bra.offset[a]) * ld + ket.offset[b];
            if (!bra.local.empty())
            {
                bra_transform[A.l](block, bra.local[a].data(), width, out, ld);
            }
            else
            {
                for (int i = 0; i < A.n_cart; ++i)
                {
                    std::copy_n(block + static_cast<std::ptrdiff_t>(i) * width, width,
                                out + static_cast<std::ptrdiff_t>(i) * ld);
                }
            }
        }
    }
    return result;
}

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

    // The diagonal blocks give the self-normalization of rows and columns.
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
#pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < nb; ++b)
    {
        const auto& shell = blocks[b];
        const int nc = shell.n_cart;
        const int ns = 2 * shell.l + 1;
        std::fill_n(c2s.data() + static_cast<std::ptrdiff_t>(shell.ao_start) * nsph, nc * nsph, 0.0);
        normalize_shell(tables, shell, diagonal[b], local[b]);
        for (int i = 0; i < nc; ++i)
            std::copy_n(local[b].data() + static_cast<std::ptrdiff_t>(i) * ns, ns, &c2s(shell.ao_start + i, offset[b]));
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
