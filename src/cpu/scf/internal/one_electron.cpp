/// @file cpu/scf/internal/one_electron.cpp
/// @brief Native-engine implementations of the one-electron integral kernels
///        (internal::IntegralWorkspace private static members) + nuclear repulsion energy.

#include "atomiverse/cpu/scf/internal/one_electron.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

namespace ATV {
namespace cpu {
namespace scf {

namespace {

/// Max buffer needed for a Cartesian (AB) block of 1e integrals: the
/// orbital f shells need 10×10; kMaxNCart also accommodates auxiliary g.
constexpr int kBlockBuf1e = kMaxNCart * kMaxNCart;

/// @brief Scatter a block's result into a symmetric matrix.
///
/// `buf` is the dense A.n_cart × B.n_cart output from a block kernel.
/// For i != j block pairs we also populate the transposed entries; for
/// diagonal block pairs the kernel already produces the whole block.
inline void scatter_block(xt::xtensor<double, 2>& M,
                          const native::ShellBlock& A,
                          const native::ShellBlock& B, const double* buf,
                          bool diag) {
    const int na = A.n_cart, nb = B.n_cart;
    if (diag) {
        for (int ia = 0; ia < na; ++ia) {
            for (int ib = 0; ib < nb; ++ib) {
                M(A.ao_start + ia, B.ao_start + ib) = buf[ia * nb + ib];
            }
        }
    } else {
        for (int ia = 0; ia < na; ++ia) {
            const int i = A.ao_start + ia;
            for (int ib = 0; ib < nb; ++ib) {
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
void for_each_canonical_block_pair(
    xt::xtensor<double, 2>& M, const std::vector<native::ShellBlock>& blocks,
    Kernel&& kernel) {
    const int nb = static_cast<int>(blocks.size());
    double buf[kBlockBuf1e];
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j <= i; ++j) {
            const auto& A = blocks[static_cast<std::size_t>(i)];
            const auto& B = blocks[static_cast<std::size_t>(j)];
            const int nab = A.n_cart * B.n_cart;
            for (int k = 0; k < nab; ++k)
                buf[k] = 0.0;
            kernel(A, B, buf);
            scatter_block(M, A, B, buf, /*diag=*/(i == j));
        }
    }
}

// Transplanted from libcint v6.2.0 src/cart2sph.c, s/p/d/f_bra_cart2spheric
// and _ket_cart2spheric (Apache-2.0).
// Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
// The explicit nonzero expressions are unchanged; coefficients come from
// ATV's normalized row-major local c2s, rather than libcint's raw g_c2s.
// Strides adapt libcint's column-major bra/ket loops to ATV row-major output.
template <int L>
inline void overlap_spherical_vector(const double* cart, const double* c,
                                     int in_stride, double* sph,
                                     int out_stride) {
    constexpr int ns = 2 * L + 1;
    const auto term = [&](int i, int j) {
        return c[i * ns + j] * cart[i * in_stride];
    };
    if constexpr (L <= 1) {
        for (int i = 0; i < ns; ++i)
            sph[i * out_stride] = term(i, i);
    } else if constexpr (L == 2) {
        sph[0] = term(1, 0);
        sph[out_stride] = term(4, 1);
        sph[2 * out_stride] = term(0, 2) + term(3, 2) + term(5, 2);
        sph[3 * out_stride] = term(2, 3);
        sph[4 * out_stride] = term(0, 4) + term(3, 4);
    } else if constexpr (L == 3) {
        sph[0] = term(1, 0) + term(6, 0);
        sph[out_stride] = term(4, 1);
        sph[2 * out_stride] = term(1, 2) + term(6, 2) + term(8, 2);
        sph[3 * out_stride] = term(2, 3) + term(7, 3) + term(9, 3);
        sph[4 * out_stride] = term(0, 4) + term(3, 4) + term(5, 4);
        sph[5 * out_stride] = term(2, 5) + term(7, 5);
        sph[6 * out_stride] = term(0, 6) + term(3, 6);
    } else {
        // Auxiliary g shells retain the generic table contraction.
        constexpr int nc = (L + 1) * (L + 2) / 2;
        for (int j = 0; j < ns; ++j) {
            double value = 0;
            for (int i = 0; i < nc; ++i)
                if (c[i * ns + j] != 0)
                    value += term(i, j);
            sph[j * out_stride] = value;
        }
    }
}

template <int L>
void overlap_ket_transform(const double* cart, const double* c, int nbra,
                           double* sph) {
    constexpr int nc = (L + 1) * (L + 2) / 2, ns = 2 * L + 1;
    for (int i = 0; i < nbra; ++i)
        overlap_spherical_vector<L>(cart + i * nc, c, 1, sph + i * ns, 1);
}

template <int L>
void overlap_bra_transform(const double* ket, const double* c, int nket,
                           double* out, int ld) {
    for (int j = 0; j < nket; ++j)
        overlap_spherical_vector<L>(ket + j, c, nket, out + j, ld);
}

} // anonymous namespace

// Shell-pair scheduling: PySCF 2.15.1 lib/gto/fill_int2c.c GTOint2c
// (Apache-2.0). Local bra/ket transformation: libcint 6.2.0
// src/cart2sph.c c2s_sph_1e (Apache-2.0, Copyright Qiming Sun).
// Source hashes: tests/cpu/scf/pins/def2_tzvppd_overlap.json.
xt::xtensor<double, 2>
internal::IntegralWorkspace::overlap(const ShellList& shells,
                                     xt::xtensor<double, 2>* transform) {
    const auto blocks = blocks_from_shells(shells.shells);
    const int nb = static_cast<int>(blocks.size());
    const int n = shells.n_basis;
    if (!transform) {
        xt::xtensor<double, 2> S = xt::zeros<double>({n, n});
        for_each_canonical_block_pair(S, blocks, native::overlap_block);
        return S;
    }

    // Diagonal blocks determine exactly the same row and column
    // self-normalization as the former complete Cartesian-matrix recipe.
    using Block = std::array<double, kBlockBuf1e>;
    std::vector<Block> diagonal(nb), local(nb);
    std::vector<int> offset(nb + 1, 0);
    for (int i = 0; i < nb; ++i)
        offset[i + 1] = offset[i] + 2 * blocks[i].l + 1;
    const int nsph = offset[nb];
    auto& c2s = *transform;
    // Each normalization worker initializes complete Cartesian rows; all
    // off-shell entries remain exactly zero without a serial first touch.
    c2s = xt::empty<double>({n, nsph});
    const internal::CartToSph tables;
    static constexpr void (*ket_transform[])(const double*, const double*, int,
                                             double*) = {
        overlap_ket_transform<0>, overlap_ket_transform<1>,
        overlap_ket_transform<2>, overlap_ket_transform<3>,
        overlap_ket_transform<4>};
    static constexpr void (*bra_transform[])(const double*, const double*, int,
                                             double*, int) = {
        overlap_bra_transform<0>, overlap_bra_transform<1>,
        overlap_bra_transform<2>, overlap_bra_transform<3>,
        overlap_bra_transform<4>};
#pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < nb; ++b) {
        const auto& shell = blocks[b];
        const int nc = shell.n_cart, ns = 2 * shell.l + 1;
        std::fill_n(c2s.data() + shell.ao_start * nsph, nc * nsph, 0.0);
        auto& diag = diagonal[b];
        native::overlap_block(shell, shell, diag.data());
        const auto& m = tables.block(shell.l);
        for (int j = 0; j < ns; ++j) {
            double v[kMaxNCart];
            for (int i = 0; i < nc; ++i)
                v[i] = m(i, j) / std::sqrt(diag[i * nc + i]);
            double nrm2 = 0;
            for (int i = 0; i < nc; ++i)
                for (int k = 0; k < nc; ++k)
                    nrm2 += v[i] * diag[i * nc + k] * v[k];
            const double inv = 1.0 / std::sqrt(nrm2);
            for (int i = 0; i < nc; ++i) {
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
        double buf[kBlockBuf1e], ket[kBlockBuf1e];
        // A worker owns complete output shell rows. Publish the other
        // triangle after contraction, as in GTOint2c, to avoid competing
        // cache-line writes by unrelated shell-pair workers.
#pragma omp for schedule(dynamic, 1)
        for (int a = 0; a < nb; ++a) {
            for (int b = 0; b <= a; ++b) {
                const auto& A = blocks[a];
                const auto& B = blocks[b];
                const int ns = 2 * B.l + 1;
                const double* block;
                if (a == b) {
                    block = diagonal[a].data();
                } else {
                    std::fill_n(buf, A.n_cart * B.n_cart, 0.0);
                    native::overlap_block(A, B, buf);
                    block = buf;
                }
                // c2s_sph_1e: explicit ket then bra, with normalized local
                // coefficients. The bra writes only this worker's output rows.
                ket_transform[B.l](block, local[b].data(), A.n_cart, ket);
                bra_transform[A.l](ket, local[a].data(), ns,
                                   S.data() + offset[a] * nsph + offset[b],
                                   nsph);
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < nsph; ++i)
        for (int j = i + 1; j < nsph; ++j)
            S(i, j) = S(j, i);
    return S;
}

xt::xtensor<double, 2>
internal::IntegralWorkspace::kinetic(const ShellList& shells) {
    const int n = shells.n_basis;
    xt::xtensor<double, 2> T = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    for_each_canonical_block_pair(
        T, blocks,
        [](const native::ShellBlock& A, const native::ShellBlock& B,
           double* buf) { native::kinetic_block(A, B, buf); });
    return T;
}

xt::xtensor<double, 2>
internal::IntegralWorkspace::nuclear_attraction(const ShellList& shells,
                                                const AtomList& atoms) {
    const int n = shells.n_basis;
    const int natm = static_cast<int>(atoms.atoms.size());
    xt::xtensor<double, 2> V = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    for_each_canonical_block_pair(
        V, blocks,
        [&](const native::ShellBlock& A, const native::ShellBlock& B,
            double* buf) {
            native::nuclear_block(A, B, atoms.atoms.data(), natm, buf);
        });
    return V;
}

namespace {

/// @brief ⟨∂g_a/∂x_d | 1/r_C | ∂g_b/∂x_d⟩ for one Cartesian direction via
///        the Gaussian derivative identity (without −Z).
///
/// ∂_d g(a,α) = 2α g(a+e_d) − a_d g(a−e_d). Expanding the product yields
/// four nuclear-attraction primitives of raised/lowered angular momenta.
inline double pvp_prim_dir(const int a_ang[3], const int b_ang[3], double aa,
                           double ab, double gamma, const double PA[3],
                           const double PB[3], const double PC[3], double K_AB,
                           int d) {
    int a_plus[3] = {a_ang[0], a_ang[1], a_ang[2]};
    int b_plus[3] = {b_ang[0], b_ang[1], b_ang[2]};
    a_plus[d] += 1;
    b_plus[d] += 1;

    // (2α_a)(2α_b) ⟨a+e|1/r|b+e⟩
    double acc =
        4.0 * aa * ab
        * native::nuclear_prim(a_plus, b_plus, gamma, PA, PB, PC, K_AB);

    if (b_ang[d] > 0) {
        int b_minus[3] = {b_ang[0], b_ang[1], b_ang[2]};
        b_minus[d] -= 1;
        // − (2α_a) b_d ⟨a+e|1/r|b−e⟩
        acc -= 2.0 * aa * static_cast<double>(b_ang[d])
               * native::nuclear_prim(a_plus, b_minus, gamma, PA, PB, PC, K_AB);
    }
    if (a_ang[d] > 0) {
        int a_minus[3] = {a_ang[0], a_ang[1], a_ang[2]};
        a_minus[d] -= 1;
        // − a_d (2α_b) ⟨a−e|1/r|b+e⟩
        acc -= static_cast<double>(a_ang[d]) * 2.0 * ab
               * native::nuclear_prim(a_minus, b_plus, gamma, PA, PB, PC, K_AB);
        if (b_ang[d] > 0) {
            int b_minus[3] = {b_ang[0], b_ang[1], b_ang[2]};
            b_minus[d] -= 1;
            // + a_d b_d ⟨a−e|1/r|b−e⟩
            acc += static_cast<double>(a_ang[d] * b_ang[d])
                   * native::nuclear_prim(a_minus, b_minus, gamma, PA, PB, PC,
                                          K_AB);
        }
    }
    return acc;
}

/// @brief Cartesian pVp shell-block: Σ_d ⟨∂A|V|∂B⟩ with V = −Σ Z/r.
void pvp_block(const native::ShellBlock& A, const native::ShellBlock& B,
               const native::Atom* atoms, int natm, double* out) {
    int a_ang[kMaxNCart][3], b_ang[kMaxNCart][3];
    fill_cart_comps(A.l, a_ang);
    fill_cart_comps(B.l, b_ang);

    for (int p = 0; p < A.n_prim; ++p) {
        for (int q = 0; q < B.n_prim; ++q) {
            const double aa = A.alpha[p];
            const double ab = B.alpha[q];
            const double gamma = aa + ab;
            const double mu = aa * ab / gamma;
            const double R2_AB =
                (A.center[0] - B.center[0]) * (A.center[0] - B.center[0])
                + (A.center[1] - B.center[1]) * (A.center[1] - B.center[1])
                + (A.center[2] - B.center[2]) * (A.center[2] - B.center[2]);
            const double K_AB = std::exp(-mu * R2_AB);
            const double cpq = A.coeff[p] * B.coeff[q];

            double P_c[3], PA[3], PB[3];
            for (int d = 0; d < 3; ++d) {
                P_c[d] = (aa * A.center[d] + ab * B.center[d]) / gamma;
                PA[d] = P_c[d] - A.center[d];
                PB[d] = P_c[d] - B.center[d];
            }

            for (int c = 0; c < natm; ++c) {
                if (atoms[c].Z == 0)
                    continue;
                double PC[3];
                for (int d = 0; d < 3; ++d)
                    PC[d] = P_c[d] - atoms[c].pos[d];
                const double mz = -static_cast<double>(atoms[c].Z);

                for (int ia = 0; ia < A.n_cart; ++ia) {
                    for (int ib = 0; ib < B.n_cart; ++ib) {
                        double w_ab = 0.0;
                        for (int d = 0; d < 3; ++d)
                            w_ab += pvp_prim_dir(a_ang[ia], b_ang[ib], aa, ab,
                                                 gamma, PA, PB, PC, K_AB, d);
                        out[ia * B.n_cart + ib] += cpq * mz * w_ab;
                    }
                }
            }
        }
    }
}

} // namespace

xt::xtensor<double, 2> internal::IntegralWorkspace::pvp(const ShellList& shells,
                                                        const AtomList& atoms) {
    const int n = shells.n_basis;
    const int natm = static_cast<int>(atoms.atoms.size());
    xt::xtensor<double, 2> Wmat = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    for_each_canonical_block_pair(
        Wmat, blocks,
        [&](const native::ShellBlock& A, const native::ShellBlock& B,
            double* buf) { pvp_block(A, B, atoms.atoms.data(), natm, buf); });
    return Wmat;
}

double nuclear_repulsion_energy(const AtomList& atoms) {
    const int natm = static_cast<int>(atoms.atoms.size());
    double e = 0.0;
    for (int a = 0; a < natm; ++a) {
        for (int b = a + 1; b < natm; ++b) {
            const double dx = atoms.atoms[a].pos[0] - atoms.atoms[b].pos[0];
            const double dy = atoms.atoms[a].pos[1] - atoms.atoms[b].pos[1];
            const double dz = atoms.atoms[a].pos[2] - atoms.atoms[b].pos[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            e += static_cast<double>(atoms.atoms[a].Z * atoms.atoms[b].Z) / r;
        }
    }
    return e;
}

} // namespace scf
} // namespace cpu
} // namespace ATV

namespace ATV {
namespace cpu {
namespace scf {

namespace {

/// 1D integral I(la, lb, e) = ∫ (x−A)^la (x−B)^lb (x−C)^e exp(−p(x−P)²) dx
/// via binomial expansion about the Gaussian product centre P and the
/// even-moment closed form ∫ x^n e^{−px²} dx = (n−1)!! / (2p)^{n/2} √(π/p).
double moment_1d(int la, int lb, int e, double pa, double pb, double pc,
                 double p) {
    auto binom = [](int n, int k) {
        double r = 1.0;
        for (int i = 1; i <= k; ++i)
            r = r * (n - k + i) / i;
        return r;
    };
    const double spi = std::sqrt(units::pi / p);
    double acc = 0.0;
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            for (int k = 0; k <= e; ++k) {
                const int n = i + j + k;
                if (n % 2)
                    continue;
                double dfac = 1.0; // (n−1)!!
                for (int m = n - 1; m > 1; m -= 2)
                    dfac *= m;
                acc += binom(la, i) * binom(lb, j) * binom(e, k)
                       * std::pow(pa, la - i) * std::pow(pb, lb - j)
                       * std::pow(pc, e - k) * dfac / std::pow(2.0 * p, n / 2.0)
                       * spi;
            }
        }
    }
    return acc;
}

} // namespace

MultipoleIntegrals::MultipoleIntegrals(const native::Shell* shells, int n_ao,
                                       const double* origin_bohr) {
    static const int kPow[9][3] = {// m1: x,y,z; m2: xx,xy,xz,yy,yz,zz
                                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                   {2, 0, 0}, {1, 1, 0}, {1, 0, 1},
                                   {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
    xt::xtensor<double, 2>* out[9];
    for (int a = 0; a < 3; ++a) {
        m1_[a] = xt::zeros<double>({std::size_t(n_ao), std::size_t(n_ao)});
        out[a] = &m1_[a];
    }
    for (int k = 0; k < 6; ++k) {
        m2_[k] = xt::zeros<double>({std::size_t(n_ao), std::size_t(n_ao)});
        out[3 + k] = &m2_[k];
    }

    int ca[3], cb[3];
    for (int i = 0; i < n_ao; ++i) {
        const auto& A = shells[i];
        int compsA[kMaxNCart][3];
        fill_cart_comps(A.l, compsA);
        for (int c = 0; c < 3; ++c)
            ca[c] = compsA[A.cart][c];
        for (int j = 0; j <= i; ++j) {
            const auto& B = shells[j];
            int compsB[kMaxNCart][3];
            fill_cart_comps(B.l, compsB);
            for (int c = 0; c < 3; ++c)
                cb[c] = compsB[B.cart][c];

            double acc[9] = {};
            for (int pa = 0; pa < A.n_prim; ++pa) {
                for (int pb = 0; pb < B.n_prim; ++pb) {
                    const double a = A.alpha[pa];
                    const double b = B.alpha[pb];
                    const double p = a + b;
                    const double cc = A.coeff[pa] * B.coeff[pb];
                    double pre = cc;
                    double P[3], PA[3], PB[3], PC[3];
                    double r2 = 0.0;
                    for (int c = 0; c < 3; ++c) {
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
                        for (int e = 0; e < 3; ++e)
                            I[c][e] = moment_1d(ca[c], cb[c], e, PA[c], PB[c],
                                                PC[c], p);
                    for (int op = 0; op < 9; ++op) {
                        double v = pre;
                        for (int c = 0; c < 3; ++c)
                            v *= I[c][kPow[op][c]];
                        acc[op] += v;
                    }
                }
            }
            for (int op = 0; op < 9; ++op) {
                (*out[op])(i, j) = acc[op];
                (*out[op])(j, i) = acc[op];
            }
        }
    }
}

} // namespace scf
} // namespace cpu
} // namespace ATV

// Shell-pair overlap and independent center derivatives: libcint v6.2.0
// src/g1e.c CINTinit_int1e_EnvVars/CINTg1e_index_xyz/CINTg1e_ovlp/
// CINTnabla1i_1e/CINTnabla1j_1e; src/autocode/grad1.c ipovlp/ovlpip;
// src/cint1e.c CINT1e_loop; src/optimizer.c CINTset_pairdata;
// src/cart2sph.c c2s_sph_1e. Apache-2.0.
// Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
// Scheduling/scratch: PySCF 2.15.1 lib/gto/fill_int2c.c GTOint2c;
// frozen spin-summed W: grad/rhf.py grad_elec, grad/uhf.py grad_elec.
// PySCF is Apache-2.0. ATV adaptation: source-order p/q contraction,
// row-major outputs, stored normalized c2s, explicit shell IDs, no screening.
#include "atomiverse/cpu/scf/internal/overlap_derivatives.h"
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace ATV::cpu::scf::internal {
namespace {
constexpr int kResponseCart = 10;  // orbital s/p/d/f
constexpr int kResponseTable = 45; // (f+1+f+1+1)*(f+1+1)
struct ResponseShell {
    int l, owner, cart, sph;
    double center[3];
    std::vector<double> alpha, coeff;
    std::array<double, 70> c2s{}; // 10 Cartesian x 7 spherical
};
struct ResponsePair {
    int a, b;
    std::size_t cart, sph;
};
struct ResponseLayout {
    int dj, nmax, transferred;
    bool base_a;
    int angular_a[kResponseCart][3], angular_b[kResponseCart][3];
    int index[kResponseCart * kResponseCart][3];
    ResponseLayout(int la, int lb) {
        const int ca = la + 1, cb = lb + 1;
        base_a = ca > cb;
        dj = base_a ? ca + cb + 1 : ca + 1;
        nmax = ca + cb;
        transferred = base_a ? cb : ca;
        fill_cart_comps(la, angular_a);
        fill_cart_comps(lb, angular_b);
        const int na = n_cart_of(la), nb = n_cart_of(lb);
        for (int i = 0; i < na; ++i)
            for (int j = 0; j < nb; ++j)
                for (int d = 0; d < 3; ++d)
                    index[i * nb + j][d] =
                        angular_a[i][d] + dj * angular_b[j][d];
    }
};
struct ResponseWorker {
    // The source HRR can subtract large high-order moments for mixed
    // tight/diffuse pairs. Extended intermediates preserve the independently
    // evaluated legs through that cancellation; published/contracted lanes
    // remain double and primitive accumulation retains source order.
    long double g[3][kResponseTable];
    double ket[kResponseCart * kResponseCart];
};

// CINTg1e_ovlp: build the high-order base once, transfer to the other
// center with HRR. Both +1 derivative spaces share these xyz tables.
void response_pair(const ResponseShell& a, const ResponseShell& b,
                   const ResponseLayout& m, ResponseWorker& scratch,
                   double* out) {
    const int na = n_cart_of(a.l), nb = n_cart_of(b.l), count = na * nb;
    std::fill_n(out, 6 * count, 0.0);
    long double rr = 0;
    for (int d = 0; d < 3; ++d) {
        const long double diff =
            static_cast<long double>(a.center[d]) - b.center[d];
        rr += diff * diff;
    }
    // Source-order accumulation is unchanged for each output component.
    for (std::size_t p = 0; p < a.alpha.size(); ++p)
        for (std::size_t q = 0; q < b.alpha.size(); ++q) {
            const long double aa = a.alpha[p], ab = b.alpha[q], gamma = aa + ab;
            const long double inv = 1.0L / gamma, inv2 = 0.5L * inv;
            const long double factor =
                a.coeff[p] * b.coeff[q] * std::exp(-rr * aa * ab * inv)
                * units::pi * std::sqrt(static_cast<long double>(units::pi))
                * inv * std::sqrt(inv);
            const int di = m.base_a ? 1 : m.dj;
            const int dj = m.base_a ? m.dj : 1;
            for (int d = 0; d < 3; ++d) {
                long double* g = scratch.g[d];
                const long double delta =
                    m.base_a
                        ? static_cast<long double>(a.center[d]) - b.center[d]
                        : static_cast<long double>(b.center[d]) - a.center[d];
                // CINTset_pairdata's weighted displacement, retained in
                // relative coordinates: avoid subtracting two large absolute
                // centers again in CINTg1e_ovlp for tight/diffuse pairs.
                const long double shift = -(m.base_a ? ab : aa) * inv * delta;
                g[0] = d == 2 ? factor : 1.0;
                g[di] = shift * g[0];
                for (int i = 1; i < m.nmax; ++i)
                    g[(i + 1) * di] =
                        i * inv2 * g[(i - 1) * di] + shift * g[i * di];
                for (int j = 1; j <= m.transferred; ++j)
                    for (int i = 0, n = j * dj; i <= m.nmax - j; ++i, n += di)
                        g[n] = g[n + di - dj] + delta * g[n - dj];
            }
            for (int i = 0; i < na; ++i)
                for (int j = 0; j < nb; ++j) {
                    const int ij = i * nb + j;
                    const int* index = m.index[ij];
                    const long double x = scratch.g[0][index[0]],
                                      y = scratch.g[1][index[1]],
                                      z = scratch.g[2][index[2]];
                    const long double other[] = {y * z, x * z, x * y};
                    for (int d = 0; d < 3; ++d) {
                        const long double* g = scratch.g[d];
                        const int n = index[d], la = m.angular_a[i][d],
                                  lb = m.angular_b[j][d];
                        // Minus libcint's spatial nabla = nuclear center derivative.
                        // Evaluate each center; never obtain the second by negation.
                        long double va = 2 * aa * g[n + 1];
                        long double vb = 2 * ab * g[n + m.dj];
                        if (la)
                            va -= la * g[n - 1];
                        if (lb)
                            vb -= lb * g[n - m.dj];
                        out[d * count + ij] += va * other[d];
                        out[(3 + d) * count + ij] += vb * other[d];
                    }
                }
        }
}
} // namespace

struct OverlapDerivatives::Impl {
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

void OverlapDerivatives::build(const std::vector<native::Atom>& atoms,
                               const std::vector<native::Shell>& input,
                               const std::vector<int>& owners, int nout,
                               const std::vector<double>& transform,
                               std::size_t budget) {
    auto p = std::make_unique<Impl>();
    if (input.empty() && owners.empty() && transform.empty() && nout == 0
        && atoms.empty()) {
        p->bytes = sizeof(Impl);
        if (p->bytes > budget)
            throw std::length_error("OverlapDerivatives workspace budget");
        impl_ = std::move(p);
        return;
    }
    if (input.empty() || atoms.empty() || owners.size() != input.size()
        || input.size() > std::size_t(std::numeric_limits<int>::max())
        || nout < 1)
        throw std::invalid_argument(
            "OverlapDerivatives requires atoms, AO shells and owners");
    p->natm = atoms.size();
    p->nc = input.size();
    p->ns = nout;
    p->spherical = !transform.empty();
    if ((!p->spherical && nout != p->nc)
        || (p->spherical && transform.size() != std::size_t(p->nc) * nout))
        throw std::invalid_argument("OverlapDerivatives transform dimensions");
    for (const auto& atom : atoms)
        for (double x : atom.pos)
            if (!std::isfinite(x))
                throw std::invalid_argument(
                    "OverlapDerivatives nonfinite geometry");
    int sloc = 0;
    for (int i = 0; i < p->nc;) {
        const auto& s = input[i];
        if (s.l < 0 || s.l > 3 || s.cart != 0 || s.n_prim < 1 || !s.alpha
            || !s.coeff)
            throw std::invalid_argument(
                "OverlapDerivatives requires complete s/p/d/f shells");
        const int nc = n_cart_of(s.l), ns = 2 * s.l + 1, owner = owners[i];
        if (i + nc > p->nc || owner < 0 || owner >= p->natm
            || (p->spherical && sloc + ns > nout))
            throw std::invalid_argument(
                "OverlapDerivatives shell/owner dimensions");
        ResponseShell shell{
            s.l, owner, i, sloc, {s.center[0], s.center[1], s.center[2]},
            {},  {},    {}};
        for (int d = 0; d < 3; ++d)
            if (!std::isfinite(s.center[d])
                || s.center[d] != atoms[owner].pos[d])
                throw std::invalid_argument(
                    "OverlapDerivatives explicit owner/center mismatch");
        for (int k = 0; k < nc; ++k) {
            const auto& t = input[i + k];
            if (t.l != s.l || t.cart != k || t.n_prim != s.n_prim
                || owners[i + k] != owner || !t.alpha || !t.coeff
                || !std::equal(t.center, t.center + 3, s.center)
                || !std::equal(t.alpha, t.alpha + t.n_prim, s.alpha)
                || !std::equal(t.coeff, t.coeff + t.n_prim, s.coeff))
                throw std::invalid_argument(
                    "OverlapDerivatives malformed shell identity");
            if (p->spherical)
                for (int j = 0; j < nout; ++j) {
                    const double value =
                        transform[std::size_t(i + k) * nout + j];
                    if (!std::isfinite(value)
                        || ((j < sloc || j >= sloc + ns) && value != 0))
                        throw std::invalid_argument(
                            "OverlapDerivatives transform mixes shell "
                            "identities");
                    if (j >= sloc && j < sloc + ns)
                        shell.c2s[k * ns + j - sloc] = value;
                }
        }
        for (int j = 0; p->spherical && j < ns; ++j) {
            bool nonzero = false;
            for (int k = 0; k < nc; ++k)
                nonzero |= shell.c2s[k * ns + j] != 0;
            if (!nonzero)
                throw std::invalid_argument(
                    "OverlapDerivatives empty c2s column");
        }
        for (int k = 0; k < s.n_prim; ++k) {
            if (!(s.alpha[k] > 0) || !std::isfinite(s.alpha[k])
                || !std::isfinite(s.coeff[k]))
                throw std::invalid_argument(
                    "OverlapDerivatives invalid primitive");
            shell.alpha.push_back(s.alpha[k]);
            shell.coeff.push_back(s.coeff[k]);
        }
        p->shells.push_back(std::move(shell));
        sloc += ns;
        i += nc;
    }
    if (p->spherical && sloc != nout)
        throw std::invalid_argument(
            "OverlapDerivatives spherical AO dimension");
    const std::size_t nb = p->shells.size(), np = nb * (nb + 1) / 2;
    if (np > std::size_t(std::numeric_limits<int>::max())
        || np > budget / (sizeof(ResponsePair) + 12 * sizeof(double)))
        throw std::length_error(
            "OverlapDerivatives pair topology exceeds budget");
    std::size_t cart_size = 0, sph_size = 0;
    p->pairs.reserve(np);
    for (int a = 0; a < int(nb); ++a)
        for (int b = 0; b <= a; ++b) {
            p->pairs.push_back({a, b, cart_size, sph_size});
            cart_size +=
                6 * n_cart_of(p->shells[a].l) * n_cart_of(p->shells[b].l);
            if (p->spherical)
                sph_size +=
                    6 * (2 * p->shells[a].l + 1) * (2 * p->shells[b].l + 1);
        }
    p->layouts.reserve(16);
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            p->layouts.emplace_back(a, b);
    // Account capacity, not just logical output lengths. No per-call allocation.
    p->bytes = sizeof(Impl) + p->shells.capacity() * sizeof(ResponseShell)
               + p->pairs.capacity() * sizeof(ResponsePair)
               + p->layouts.capacity() * sizeof(ResponseLayout);
    for (const auto& s : p->shells)
        p->bytes += (s.alpha.capacity() + s.coeff.capacity()) * sizeof(double);
    auto admit = [&](std::size_t count) {
        if (p->bytes > budget || count > (budget - p->bytes) / sizeof(double))
            throw std::length_error("OverlapDerivatives workspace budget");
        p->bytes += count * sizeof(double);
    };
    const std::size_t wc_size = std::size_t(p->nc) * p->nc;
    const std::size_t dual_size = p->spherical ? std::size_t(p->nc) * nout : 0;
    admit(cart_size);
    admit(sph_size);
    admit(3 * nb);
    admit(6 * np);
    admit(wc_size);
    admit(dual_size);
    const int workers = std::max(1, omp_get_max_threads());
    if (std::size_t(workers) > (budget - p->bytes) / sizeof(ResponseWorker))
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

void OverlapDerivatives::refresh_geometry(const double* xyz) {
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    if (impl_->natm && !xyz)
        throw std::invalid_argument("OverlapDerivatives geometry required");
    auto& p = *impl_;
    for (int i = 0; i < 3 * p.natm; ++i)
        if (!std::isfinite(xyz[i]))
            throw std::invalid_argument(
                "OverlapDerivatives nonfinite geometry");
    for (auto& s : p.shells)
        std::copy_n(xyz + 3 * s.owner, 3, s.center);
}

void OverlapDerivatives::compute(const double* w, const double* beta) {
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    if (impl_->ns && !w)
        throw std::invalid_argument("OverlapDerivatives W required");
    auto& p = *impl_;
    const int nb = p.shells.size(), nt = p.workers.size(), nc = p.nc, ns = p.ns;
    if (!nb)
        return;
    // C(Walpha+Wbeta)C^T once per call. The stored c2s is shell diagonal:
    // applying its two exact local factors avoids multiplying structural zeros.
    // No density symmetrization: W_ab + transpose(W_ba) is used below.
    if (p.spherical) {
#pragma omp parallel num_threads(nt)
        {
#pragma omp for schedule(static)
            for (int a = 0; a < nb; ++a) {
                const auto& A = p.shells[a];
                const int ca = n_cart_of(A.l), sa = 2 * A.l + 1;
                for (int i = 0; i < ca; ++i)
                    for (int j = 0; j < ns; ++j) {
                        double value = 0;
                        for (int k = 0; k < sa; ++k) {
                            const double c = A.c2s[i * sa + k];
                            if (c != 0) {
                                const auto index =
                                    std::size_t(A.sph + k) * ns + j;
                                value +=
                                    c * (w[index] + (beta ? beta[index] : 0));
                            }
                        }
                        p.dual[std::size_t(A.cart + i) * ns + j] = value;
                    }
            }
#pragma omp for schedule(static)
            for (int i = 0; i < nc; ++i)
                for (const auto& B : p.shells) {
                    const int cb = n_cart_of(B.l), sb = 2 * B.l + 1;
                    for (int j = 0; j < cb; ++j) {
                        double value = 0;
                        for (int k = 0; k < sb; ++k)
                            value += p.dual[std::size_t(i) * ns + B.sph + k]
                                     * B.c2s[j * sb + k];
                        p.wcart[std::size_t(i) * nc + B.cart + j] = value;
                    }
                }
        }
    } else {
#pragma omp parallel for num_threads(nt) schedule(static)
        for (std::size_t i = 0; i < p.wcart.size(); ++i)
            p.wcart[i] = w[i] + (beta ? beta[i] : 0);
    }
#pragma omp parallel num_threads(nt)
    {
        auto& scratch = p.workers[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 4)
        for (int pair = 0; pair < int(p.pairs.size()); ++pair) {
            const auto& ab = p.pairs[pair];
            const auto& A = p.shells[ab.a];
            const auto& B = p.shells[ab.b];
            const int ca = n_cart_of(A.l), cb = n_cart_of(B.l), count = ca * cb;
            double* out = p.cart.data() + ab.cart;
            response_pair(A, B, p.layouts[4 * A.l + B.l], scratch, out);
            double* partial = p.partial.data() + 6 * pair;
            std::fill_n(partial, 6, 0.0);
            for (int i = 0; i < ca; ++i)
                for (int j = 0; j < cb; ++j) {
                    const double weight =
                        p.wcart[std::size_t(A.cart + i) * nc + B.cart + j]
                        + (ab.a == ab.b ? 0
                                        : p.wcart[std::size_t(B.cart + j) * nc
                                                  + A.cart + i]);
                    for (int k = 0; k < 6; ++k)
                        partial[k] -= weight * out[k * count + i * cb + j];
                }
            if (p.spherical) {
                const int sa = 2 * A.l + 1, sb = 2 * B.l + 1;
                for (int k = 0; k < 6; ++k) {
                    // c2s_sph_1e: ket then bra. Honor every stored local
                    // coefficient, including an independently rotated shell.
                    for (int i = 0; i < ca; ++i)
                        for (int j = 0; j < sb; ++j) {
                            double value = 0;
                            for (int t = 0; t < cb; ++t) {
                                const double c = B.c2s[t * sb + j];
                                if (c != 0)
                                    value += out[k * count + i * cb + t] * c;
                            }
                            scratch.ket[i * sb + j] = value;
                        }
                    for (int i = 0; i < sa; ++i)
                        for (int j = 0; j < sb; ++j) {
                            double value = 0;
                            for (int t = 0; t < ca; ++t) {
                                const double c = A.c2s[t * sa + i];
                                if (c != 0)
                                    value += c * scratch.ket[t * sb + j];
                            }
                            p.sph[ab.sph + k * sa * sb + i * sb + j] = value;
                        }
                }
            }
        }
    }
    // Deterministic source-order reduction BEFORE atom scatter. Diagonal
    // shell pairs contribute both independently evaluated legs to one shell.
    std::fill(p.pulay.begin(), p.pulay.end(), 0.0);
    for (std::size_t i = 0; i < p.pairs.size(); ++i)
        for (int d = 0; d < 3; ++d) {
            p.pulay[3 * p.pairs[i].a + d] += p.partial[6 * i + d];
            p.pulay[3 * p.pairs[i].b + d] += p.partial[6 * i + 3 + d];
        }
}
void OverlapDerivatives::reset() {
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    auto& p = *impl_;
    std::fill(p.cart.begin(), p.cart.end(), 0.0);
    std::fill(p.sph.begin(), p.sph.end(), 0.0);
    std::fill(p.pulay.begin(), p.pulay.end(), 0.0);
}
const double* OverlapDerivatives::block(int a, int b, bool spherical) const {
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    const auto& p = *impl_;
    if (a < 0 || b < 0 || a >= int(p.shells.size()) || b > a)
        throw std::out_of_range("OverlapDerivatives canonical a>=b required");
    if (spherical && !p.spherical)
        throw std::invalid_argument("OverlapDerivatives c2s required");
    const auto& pair = p.pairs[std::size_t(a) * (a + 1) / 2 + b];
    return spherical ? p.sph.data() + pair.sph : p.cart.data() + pair.cart;
}
const double* OverlapDerivatives::cartesian_blocks() const {
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    return impl_->cart.data();
}
const double* OverlapDerivatives::spherical_blocks() const {
    if (!impl_ || !impl_->spherical)
        throw std::logic_error("OverlapDerivatives spherical build required");
    return impl_->sph.data();
}
const double* OverlapDerivatives::shell_pulay() const {
    if (!impl_)
        throw std::logic_error("OverlapDerivatives build required");
    return impl_->pulay.data();
}
std::size_t OverlapDerivatives::cartesian_size() const {
    return impl_ ? impl_->cart.size() : 0;
}
std::size_t OverlapDerivatives::spherical_size() const {
    return impl_ ? impl_->sph.size() : 0;
}
int OverlapDerivatives::block_count() const {
    return impl_ ? impl_->shells.size() : 0;
}
int OverlapDerivatives::pair_count() const {
    return impl_ ? impl_->pairs.size() : 0;
}
std::size_t OverlapDerivatives::workspace_bytes() const {
    return impl_ ? impl_->bytes : 0;
}
} // namespace ATV::cpu::scf::internal
