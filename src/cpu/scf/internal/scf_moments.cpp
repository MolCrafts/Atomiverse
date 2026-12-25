/// @file cpu/scf/internal/scf_moments.cpp
/// Transplanted/adapted from libcint v6.2.0 src/g1e.c CINTg1e_ovlp,
/// CINTx1j_1e; src/g1e.h G1E_RCJ; src/autocode/intor1.c int1e_r/int1e_rr.
/// Copyright (C) 2013 Qiming Sun <osirpt.sun@gmail.com>. Apache-2.0.
/// PySCF 2.15.1 scf/hf.py dip_moment/quad_moment (Apache-2.0): retain
/// nuc_q-elec_q BEFORE its division by two and traceless transform.
/// Adaptations: fixed f+2 tables, engine-normalized coefficients, fused nine
/// operators, triangular shell-pair contraction, one Cartesian density dual.
#include "atomiverse/cpu/scf/internal/scf_moments.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf::internal {
namespace {
constexpr int max_order = 2 * kMaxLOrbital + 2;
constexpr int stride = max_order + 1;
constexpr int size = stride * (kMaxLOrbital + 3);
constexpr int block_size = kMaxNCartOrbital * kMaxNCartOrbital;
constexpr int second_axes[6][2] = {{0, 0}, {0, 1}, {0, 2},
                                   {1, 1}, {1, 2}, {2, 2}};

// CINTg1e_ovlp with a fixed bra base. The original chooses the larger base
// for storage; the vertical and horizontal recurrences below are unchanged.
void overlap_axis(double* g, int li, int lj, double pa, double ab, double inv2g,
                  double base) {
    const int nmax = li + lj;
    g[0] = base;
    g[1] = pa * g[0];
    for (int i = 1; i < nmax; ++i)
        g[i + 1] = i * inv2g * g[i - 1] + pa * g[i];
    for (int j = 1; j <= lj; ++j)
        for (int i = 0; i <= nmax - j; ++i)
            g[i + stride * j] =
                g[i + 1 + stride * (j - 1)] + ab * g[i + stride * (j - 1)];
}
} // namespace

void moment_block(const native::ShellBlock& A, const native::ShellBlock& B,
                  double* out) {
    if (A.l < 0 || B.l < 0 || A.l > kMaxLOrbital || B.l > kMaxLOrbital
        || A.n_cart != n_cart_of(A.l) || B.n_cart != n_cart_of(B.l))
        throw std::invalid_argument(
            "moment_block requires complete orbital shells through f");
    const int count = A.n_cart * B.n_cart;
    std::fill(out, out + 10 * count, 0.0);
    int ac[kMaxNCartOrbital][3], bc[kMaxNCartOrbital][3];
    fill_cart_comps(A.l, ac);
    fill_cart_comps(B.l, bc);
    double ab[3], r2 = 0;
    for (int d = 0; d < 3; ++d) {
        ab[d] = A.center[d] - B.center[d];
        r2 += ab[d] * ab[d];
    }
    for (int p = 0; p < A.n_prim; ++p)
        for (int q = 0; q < B.n_prim; ++q) {
            const double aa = A.alpha[p], bb = B.alpha[q], gamma = aa + bb;
            const double fac =
                A.coeff[p] * B.coeff[q] * std::exp(-aa * bb / gamma * r2)
                * units::pi * std::sqrt(units::pi) / (gamma * std::sqrt(gamma));
            double g[3][size], r[3][size], rr[3][size];
            for (int d = 0; d < 3; ++d) {
                const double pa = -bb / gamma * ab[d];
                overlap_axis(g[d], A.l, B.l + 2, pa, ab[d], .5 / gamma,
                             d == 2 ? fac : 1.0);
                // CINTx1j_1e / G1E_RCJ with rj-common_origin = B.center.
                for (int j = 0; j <= B.l + 1; ++j)
                    for (int i = 0; i <= A.l; ++i) {
                        const int n = i + stride * j;
                        r[d][n] = g[d][n + stride] + B.center[d] * g[d][n];
                    }
                for (int j = 0; j <= B.l; ++j)
                    for (int i = 0; i <= A.l; ++i) {
                        const int n = i + stride * j;
                        rr[d][n] = r[d][n + stride] + B.center[d] * r[d][n];
                    }
            }
            for (int i = 0; i < A.n_cart; ++i)
                for (int j = 0; j < B.n_cart; ++j) {
                    const int n[3] = {ac[i][0] + stride * bc[j][0],
                                      ac[i][1] + stride * bc[j][1],
                                      ac[i][2] + stride * bc[j][2]};
                    const double s[3] = {g[0][n[0]], g[1][n[1]], g[2][n[2]]};
                    const double x[3] = {r[0][n[0]], r[1][n[1]], r[2][n[2]]};
                    const int ij = i * B.n_cart + j;
                    out[ij] += s[0] * s[1] * s[2];
                    out[count + ij] += x[0] * s[1] * s[2];
                    out[2 * count + ij] += s[0] * x[1] * s[2];
                    out[3 * count + ij] += s[0] * s[1] * x[2];
                    out[4 * count + ij] += rr[0][n[0]] * s[1] * s[2];
                    out[5 * count + ij] += x[0] * x[1] * s[2];
                    out[6 * count + ij] += x[0] * s[1] * x[2];
                    out[7 * count + ij] += s[0] * rr[1][n[1]] * s[2];
                    out[8 * count + ij] += s[0] * x[1] * x[2];
                    out[9 * count + ij] += s[0] * s[1] * rr[2][n[2]];
                }
        }
}

ScfMoments::ScfMoments(const std::vector<native::Atom>& atoms,
                       const std::vector<native::Shell>& shells,
                       const RealMatrix& P, const xt::xtensor<double, 2>& c2s) {
    const auto n = shells.size();
    if (P.shape()[0] != P.shape()[1]
        || (c2s.size() ? c2s.shape()[0] != n || c2s.shape()[1] != P.shape()[0]
                       : P.shape()[0] != n))
        throw std::invalid_argument(
            "SCF moments density/transform dimension mismatch");
    // Density dual, once. No determinant reconstruction or operator sandwich.
    RealMatrix cart;
    if (c2s.size()) {
        const int nc = static_cast<int>(n), ns = static_cast<int>(P.shape()[0]);
        RealMatrix tmp = RealMatrix::from_shape({P.shape()[0], n});
        cart = RealMatrix::from_shape({n, n});
        // c2s is row-major [nc,ns], i.e. C^T in column-major storage.
        // Use the shared BLAS primitive explicitly, avoiding the generic
        // cubic xtensor product and layout copies on this build.
        cpu::linalg::internal::gemm('N', 'N', ns, nc, ns, 1., P.data(), ns,
                                    c2s.data(), ns, 0., tmp.data(), ns);
        cpu::linalg::internal::gemm('T', 'N', nc, nc, ns, 1., c2s.data(), ns,
                                    tmp.data(), ns, 0., cart.data(), nc);
    } else
        cart = P;
    const auto blocks = blocks_from_shells(shells);
    double sum[9] = {};
    const int nb = static_cast<int>(blocks.size());
#pragma omp parallel for schedule(dynamic) reduction(+ : sum[ : 9])
    for (int a = 0; a < nb; ++a) {
        double buf[10 * block_size];
        const auto& A = blocks[a];
        for (int b = 0; b <= a; ++b) {
            const auto& B = blocks[b];
            moment_block(A, B, buf);
            const int count = A.n_cart * B.n_cart;
            for (int i = 0; i < A.n_cart; ++i)
                for (int j = 0; j < B.n_cart; ++j) {
                    const int ai = A.ao_start + i, bj = B.ao_start + j;
                    const double weight =
                        cart(bj, ai) + (a == b ? 0.0 : cart(ai, bj));
                    for (int k = 0; k < 9; ++k)
                        sum[k] +=
                            weight * buf[(k + 1) * count + i * B.n_cart + j];
                }
        }
    }
    // atoms are the method's effective nuclei: ECP cores removed, ghosts zero.
    for (const auto& atom : atoms) {
        for (int d = 0; d < 3; ++d)
            dipole[d] += atom.Z * atom.pos[d];
        for (int a = 0; a < 3; ++a)
            for (int b = a; b < 3; ++b)
                quadrupole_raw[3 * a + b] += atom.Z * atom.pos[a] * atom.pos[b];
    }
    for (int d = 0; d < 3; ++d)
        dipole[d] -= sum[d];
    for (int k = 0; k < 6; ++k) {
        const int a = second_axes[k][0], b = second_axes[k][1];
        quadrupole_raw[3 * a + b] -= sum[k + 3];
        if (a != b)
            quadrupole_raw[3 * b + a] = quadrupole_raw[3 * a + b];
    }
}

void ScfMoments::publish(Frame& frame) const {
    auto mu = dipole;
    auto q = quadrupole_raw;
    for (auto& x : mu)
        x *= units::kBohrInAngstrom;
    for (auto& x : q)
        x *= units::kBohrInAngstrom * units::kBohrInAngstrom;
    if (frame.meta.contains(kScfDipole.key))
        frame.meta.set(kScfDipole, mu);
    else
        frame.meta.insert(kScfDipole, mu);
    if (frame.meta.contains(kScfQuadrupoleRaw.key))
        frame.meta.set(kScfQuadrupoleRaw, q);
    else
        frame.meta.insert(kScfQuadrupoleRaw, q);
}
} // namespace ATV::cpu::scf::internal
