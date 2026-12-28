/// @file cpu/scf/rys_eri.cpp
/// @brief Native Rys-quadrature ERI engine — algorithm identical to
///        libcint's `CINTg0_2e` + `CINTg0_2e_2d` + HRR shift.
///
/// Implements `native::rys_eri_block` using the same 2D-VRR and HRR
/// algebra as libcint (see its `src/g2e.c`). The only dependency on
/// libcint is the closed-form Rys roots generator, which has been
/// ported into native code under `native::rys_roots` (see
/// rys_roots.cpp).
///
/// Design choices:
///  * Output buffer layout and normalization conventions match the
///    existing `native::eri_block` so this engine is a drop-in
///    replacement (callers, tests, and contracted coefficients do not
///    need to change).
///  * Shell-level swaps are avoided: we pick `i_base = li >= lj` and
///    `k_base = lk >= ll` and run the 2D-VRR in the base direction,
///    then apply HRR in the shift direction.
///  * Support range: s, p, d, f shells (l ≤ 3) on all four centers;
///    g shells (l = 4) on the 2-/3-center density-fitting paths, where
///    the root demand stays within kRysMaxRoots (see rys_eri.h).
///  * Scalar fast path first; xsimd / xtensor-blas optimisations are
///    layered on top without changing the public API.

#include "atomiverse/cpu/scf/rys_eri.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/rys_roots.h"

#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/eri_derivatives.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "internal/rys_pair.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace cpu {
namespace scf {
namespace native {

namespace {

constexpr double kTwoPi25 = 2.0 * 17.493418327624863; // 2 * π^(5/2)

// Struct wrapper around the generic int[3] layout from cart.h — gives
// `.nx / .ny / .nz` field access inside the hot inner loop.
struct CartComp {
    int nx, ny, nz;
};

// Root-budget gate shared by the plain and derivative public wrappers.
static void check_root_budget(const ShellBlock& A, const ShellBlock& B,
                              const ShellBlock& C, const ShellBlock& D,
                              int extra_l) {
    for (const auto* shell : {&A, &B, &C, &D})
        if (shell->l < 0 || shell->l > kRysMaxL)
            throw std::invalid_argument(
                "rys_eri_block: unsupported angular momentum");
    const int ltot = A.l + B.l + C.l + D.l + extra_l;
    const int nroots = ltot / 2 + 1;
    if (nroots > kRysMaxRoots) {
        throw std::runtime_error(
            "rys_eri_block: shell quartet (l = " + std::to_string(A.l) + ","
            + std::to_string(B.l) + "|" + std::to_string(C.l) + ","
            + std::to_string(D.l) + ") needs " + std::to_string(nroots)
            + " Rys roots (budget " + std::to_string(kRysMaxRoots) + ")");
    }
}

static constexpr void fill_cart_comps_struct(int l, CartComp* out) {
    int tmp[kMaxNCart][3];
    fill_cart_comps(l, tmp);
    const int n = n_cart_of(l);
    for (int c = 0; c < n; ++c) {
        out[c].nx = tmp[c][0];
        out[c].ny = tmp[c][1];
        out[c].nz = tmp[c][2];
    }
}

// ── Rys work buffer layout ───────────────────────────────────────────
//
// The 2D intermediate g_{axis}[i][k] has dimensions
//   dli × dlk  per root, per axis (x / y / z).
// We lay it out flat with root innermost:
//     g[axis * g_size + j*dj + l*dl + k*dk + i*di + root]
// where
//   di = nroots
//   dk = nroots * dli
//   dl = nroots * dli * dlk
//   dj = nroots * dli * dlk * dll
// The bra (i) axis holds li+lj+1 entries before HRR; the ket axis holds
// lk+ll+1 entries. Post-HRR, j / l slots become populated.
//
// All three cartesian axes share the same stride structure, just offset
// by g_size.

struct RysEnv {
    int li, lj, lk, ll;      // angular momenta (i >= j, k >= l assumed).
    int nfi, nfj, nfk, nfl;  // n_cart per shell.
    int nmax, mmax;          // li + lj, lk + ll (bra / ket power sum).
    int nroots;              // Rys order.
    int dli, dlj, dlk, dll;  // g strides per axis.
    int di, dk, dl, dj;      // i/k/l/j multipliers (flat layout).
    int g_size;              // per-axis / per-root buffer length.
    double rirj[3], rkrl[3]; // centre differences used by HRR.
    bool i_base;             // true: 2D-VRR along li direction.
    bool k_base;             // true: 2D-VRR along lk direction.
};

// For a fixed s/p quartet, its four momenta are the four bits of Shape.
template <int Shape = -1>
static constexpr void init_env(RysEnv& env, const ShellBlock& A,
                               const ShellBlock& B, const ShellBlock& C,
                               const ShellBlock& D) {
    env.li = Shape < 0 ? A.l : (Shape >> 3) & 1;
    env.lj = Shape < 0 ? B.l : (Shape >> 2) & 1;
    env.lk = Shape < 0 ? C.l : (Shape >> 1) & 1;
    env.ll = Shape < 0 ? D.l : Shape & 1;
    env.nfi = n_cart_of(env.li);
    env.nfj = n_cart_of(env.lj);
    env.nfk = n_cart_of(env.lk);
    env.nfl = n_cart_of(env.ll);
    env.nmax = env.li + env.lj;
    env.mmax = env.lk + env.ll;
    env.nroots = (env.nmax + env.mmax) / 2 + 1;

    env.i_base = env.li >= env.lj;
    env.k_base = env.lk >= env.ll;

    if (env.i_base) {
        env.dli = env.li + env.lj + 1;
        env.dlj = env.lj + 1;
    } else {
        env.dli = env.li + 1;
        env.dlj = env.li + env.lj + 1;
    }
    if (env.k_base) {
        env.dlk = env.lk + env.ll + 1;
        env.dll = env.ll + 1;
    } else {
        env.dlk = env.lk + 1;
        env.dll = env.lk + env.ll + 1;
    }

    env.di = env.nroots;
    env.dk = env.nroots * env.dli;
    env.dl = env.nroots * env.dli * env.dlk;
    env.dj = env.nroots * env.dli * env.dlk * env.dll;
    env.g_size = env.nroots * env.dli * env.dlk * env.dll * env.dlj;

    for (int d = 0; d < 3; ++d) {
        env.rirj[d] = A.center[d] - B.center[d];
        env.rkrl[d] = C.center[d] - D.center[d];
    }
}

template <int Shape>
static constexpr RysEnv fixed_sp_layout = [] {
    RysEnv env{};
    ShellBlock shell{};
    init_env<Shape>(env, shell, shell, shell, shell);
    return env;
}();

// ── 2D Rys intermediate (VRR) ────────────────────────────────────────
//
// Ports libcint's `CINTg0_2e_2d` almost verbatim, adapted to our layout.
// On entry, gx[root] = gy[root] = 1 and gz[root] = weight[root] * fac.
// Builds g[root + i*di + k*dk] for i ∈ [0, nmax], k ∈ [0, mmax].

struct Rys2eCoeff {
    double c00x[kRysMaxRoots], c00y[kRysMaxRoots], c00z[kRysMaxRoots];
    double c0px[kRysMaxRoots], c0py[kRysMaxRoots], c0pz[kRysMaxRoots];
    double b00[kRysMaxRoots], b10[kRysMaxRoots], b01[kRysMaxRoots];
};

template <int Roots = 0, int Shape = -1>
static void g0_2e_2d(double* g, const Rys2eCoeff& bc,
                     const RysEnv& runtime_env) {
    const auto& env = Shape < 0 ? runtime_env : fixed_sp_layout<Shape>;
    const int nroots = Roots ? Roots : env.nroots;
    const int nmax = env.nmax;
    const int mmax = env.mmax;
    const int di = env.di;
    const int dk = env.dk;
    const int g_size = env.g_size;

    double* gx = g;
    double* gy = g + g_size;
    double* gz = g + g_size * 2;

    for (int i = 0; i < nroots; ++i) {
        gx[i] = 1.0;
        gy[i] = 1.0;
        // gz[i] is weight*fac, set by caller.
    }

    for (int irys = 0; irys < nroots; ++irys) {
        const double c00x = bc.c00x[irys];
        const double c00y = bc.c00y[irys];
        const double c00z = bc.c00z[irys];
        const double c0px = bc.c0px[irys];
        const double c0py = bc.c0py[irys];
        const double c0pz = bc.c0pz[irys];
        const double b10 = bc.b10[irys];
        const double b01 = bc.b01[irys];
        const double b00 = bc.b00[irys];

        // ── i-axis recurrence (k=0) ─────────────────────────────────
        if (nmax > 0) {
            double s0x = gx[irys];
            double s0y = gy[irys];
            double s0z = gz[irys];
            double s1x = c00x * s0x;
            double s1y = c00y * s0y;
            double s1z = c00z * s0z;
            gx[irys + di] = s1x;
            gy[irys + di] = s1y;
            gz[irys + di] = s1z;
            for (int n = 1; n < nmax; ++n) {
                double s2x = c00x * s1x + n * b10 * s0x;
                double s2y = c00y * s1y + n * b10 * s0y;
                double s2z = c00z * s1z + n * b10 * s0z;
                gx[irys + (n + 1) * di] = s2x;
                gy[irys + (n + 1) * di] = s2y;
                gz[irys + (n + 1) * di] = s2z;
                s0x = s1x;
                s0y = s1y;
                s0z = s1z;
                s1x = s2x;
                s1y = s2y;
                s1z = s2z;
            }
        }

        // ── k-axis recurrence (i=0) ─────────────────────────────────
        if (mmax > 0) {
            double s0x = gx[irys];
            double s0y = gy[irys];
            double s0z = gz[irys];
            double s1x = c0px * s0x;
            double s1y = c0py * s0y;
            double s1z = c0pz * s0z;
            gx[irys + dk] = s1x;
            gy[irys + dk] = s1y;
            gz[irys + dk] = s1z;
            for (int m = 1; m < mmax; ++m) {
                double s2x = c0px * s1x + m * b01 * s0x;
                double s2y = c0py * s1y + m * b01 * s0y;
                double s2z = c0pz * s1z + m * b01 * s0z;
                gx[irys + (m + 1) * dk] = s2x;
                gy[irys + (m + 1) * dk] = s2y;
                gz[irys + (m + 1) * dk] = s2z;
                s0x = s1x;
                s0y = s1y;
                s0z = s1z;
                s1x = s2x;
                s1y = s2y;
                s1z = s2z;
            }

            // ── (i=1, k) block seeded from (i=1, 0) and (0, k) ─────
            if (nmax > 0) {
                double s0x2 = gx[irys + di];
                double s0y2 = gy[irys + di];
                double s0z2 = gz[irys + di];
                double s1x2 = c0px * s0x2 + b00 * gx[irys];
                double s1y2 = c0py * s0y2 + b00 * gy[irys];
                double s1z2 = c0pz * s0z2 + b00 * gz[irys];
                gx[irys + di + dk] = s1x2;
                gy[irys + di + dk] = s1y2;
                gz[irys + di + dk] = s1z2;
                for (int m = 1; m < mmax; ++m) {
                    double s2x2 =
                        c0px * s1x2 + m * b01 * s0x2 + b00 * gx[irys + m * dk];
                    double s2y2 =
                        c0py * s1y2 + m * b01 * s0y2 + b00 * gy[irys + m * dk];
                    double s2z2 =
                        c0pz * s1z2 + m * b01 * s0z2 + b00 * gz[irys + m * dk];
                    gx[irys + di + (m + 1) * dk] = s2x2;
                    gy[irys + di + (m + 1) * dk] = s2y2;
                    gz[irys + di + (m + 1) * dk] = s2z2;
                    s0x2 = s1x2;
                    s0y2 = s1y2;
                    s0z2 = s1z2;
                    s1x2 = s2x2;
                    s1y2 = s2y2;
                    s1z2 = s2z2;
                }
            }
        }

        // ── (i>=2, k>=1) ────────────────────────────────────────────
        // The recurrence needs an i=1 seed and produces no terms below i=2.
        if (nmax < 2)
            continue;
        for (int m = 1; m <= mmax; ++m) {
            int off = m * dk;
            int j_idx = off + irys;
            double s0x = gx[j_idx];
            double s0y = gy[j_idx];
            double s0z = gz[j_idx];
            double s1x = gx[j_idx + di];
            double s1y = gy[j_idx + di];
            double s1z = gz[j_idx + di];
            for (int n = 1; n < nmax; ++n) {
                double s2x = c00x * s1x + n * b10 * s0x
                             + m * b00 * gx[j_idx + n * di - dk];
                double s2y = c00y * s1y + n * b10 * s0y
                             + m * b00 * gy[j_idx + n * di - dk];
                double s2z = c00z * s1z + n * b10 * s0z
                             + m * b00 * gz[j_idx + n * di - dk];
                gx[j_idx + (n + 1) * di] = s2x;
                gy[j_idx + (n + 1) * di] = s2y;
                gz[j_idx + (n + 1) * di] = s2z;
                s0x = s1x;
                s0y = s1y;
                s0z = s1z;
                s1x = s2x;
                s1y = s2y;
                s1z = s2z;
            }
        }
    }
}

// ── Horizontal recurrence (HRR / 2D → 4D shift) ──────────────────────
//
// Same algebra as libcint's CINTg0_ik2d_4d: first shift in the l axis
// (fills the ll > 0 slots), then shift in the j axis. Both shifts
// assume the base direction (i, k) already carries li+lj, lk+ll entries
// from the 2D-VRR.
//   g(k,l)     = rkrl · g(k, l-1) + g(k+1, l-1)
//   g(i,j)     = rirj · g(i, j-1) + g(i+1, j-1)

template <int Shape = -1>
static void g_shift_kl(double* gaxis, const RysEnv& runtime_env,
                       double rkrl_d) {
    const auto& env = Shape < 0 ? runtime_env : fixed_sp_layout<Shape>;
    if (env.ll == 0)
        return;
    const int dk = env.dk;
    const int dl = env.dl;
    const int mmax = env.mmax;
    // The roots for consecutive bra indices occupy a contiguous span.
    const int n_end = env.nroots * (env.nmax + 1);

    for (int l = 1; l <= env.ll; ++l) {
        for (int k = 0; k <= mmax - l; ++k) {
            const int ptr = l * dl + k * dk;
            for (int n = 0; n < n_end; ++n) {
                gaxis[ptr + n] =
                    rkrl_d * gaxis[ptr + n - dl] + gaxis[ptr + n - dl + dk];
            }
        }
    }
}

template <int Shape = -1>
static void g_shift_ij(double* gaxis, const RysEnv& runtime_env,
                       double rirj_d) {
    const auto& env = Shape < 0 ? runtime_env : fixed_sp_layout<Shape>;
    if (env.lj == 0)
        return;
    const int di = env.di;
    const int dj = env.dj;
    const int dk = env.dk;
    const int dl = env.dl;
    const int nroots = env.nroots;
    const int nmax = env.nmax;

    for (int j = 1; j <= env.lj; ++j) {
        for (int l = 0; l <= env.ll; ++l) {
            for (int k = 0; k <= env.lk; ++k) {
                const int ptr = j * dj + l * dl + k * dk;
                // i runs from 0 to nmax-j inclusive; each i stride is
                // nroots doubles — flatten the (i, root) loop for the
                // compiler to vectorize.
                const int n_end = nroots * (nmax + 1 - j);
                for (int n = 0; n < n_end; ++n) {
                    gaxis[ptr + n] =
                        rirj_d * gaxis[ptr + n - dj] + gaxis[ptr + n - dj + di];
                }
            }
        }
    }
}

// ── Thread-local scratch buffer ──────────────────────────────────────
// The Rys working buffer is sized per shell-quartet (3 axes × g_size
// doubles). With shell-block direct-SCF calling rys_eri_block millions
// of times, heap allocation on every call is a measurable cost. A
// thread_local vector reuses storage across calls while keeping the
// Fock builder's `#pragma omp parallel` happy — each worker thread has
// its own buffer.
static thread_local std::vector<double> tls_g_buf;

// Each index is an absolute offset in the three-axis recurrence buffer.
// Bound all supported layouts, including the uncached g-shell fallback.
constexpr int kMaxRysAxisWidth = 2 * kRysMaxL + 2;
constexpr int kMaxRysShiftWidth = kRysMaxL + 2;
static_assert(3 * kRysMaxRoots * kMaxRysAxisWidth * kMaxRysAxisWidth
                  * kMaxRysShiftWidth * kMaxRysShiftWidth
              <= std::numeric_limits<std::uint32_t>::max());
struct AngIdx {
    std::uint32_t ox, oy, oz;
};
static thread_local std::vector<AngIdx> tls_ang_idx;

// Reuse an immutable layout table for s/p/d/f shells across geometries and
// threads. Each entry maps the canonical recurrence to the quartet's AO order.
static constexpr void fill_ang_indices(const RysEnv& env, AngIdx* ang_idx,
                                       bool swap_ab = false,
                                       bool swap_cd = false) {
    CartComp ci[kMaxNCart], cj[kMaxNCart], ck[kMaxNCart], cl[kMaxNCart];
    fill_cart_comps_struct(env.li, ci);
    fill_cart_comps_struct(env.lj, cj);
    fill_cart_comps_struct(env.lk, ck);
    fill_cart_comps_struct(env.ll, cl);

    const int nb = env.nfj;
    const int nc = env.nfk;
    const int nd = env.nfl;
    const int out_nb = swap_ab ? env.nfi : nb;
    const int out_nc = swap_cd ? nd : nc;
    const int out_nd = swap_cd ? nc : nd;
    for (int ia = 0; ia < env.nfi; ++ia)
        for (int ib = 0; ib < nb; ++ib)
            for (int ic = 0; ic < nc; ++ic)
                for (int id = 0; id < nd; ++id) {
                    const int a = swap_ab ? ib : ia;
                    const int b = swap_ab ? ia : ib;
                    const int k = swap_cd ? id : ic;
                    const int l = swap_cd ? ic : id;
                    const int out =
                        ((a * out_nb + b) * out_nc + k) * out_nd + l;
                    ang_idx[out] = {
                        static_cast<std::uint32_t>(
                            ci[ia].nx * env.di + cj[ib].nx * env.dj
                            + ck[ic].nx * env.dk + cl[id].nx * env.dl),
                        static_cast<std::uint32_t>(
                            ci[ia].ny * env.di + cj[ib].ny * env.dj
                            + ck[ic].ny * env.dk + cl[id].ny * env.dl
                            + env.g_size),
                        static_cast<std::uint32_t>(
                            ci[ia].nz * env.di + cj[ib].nz * env.dj
                            + ck[ic].nz * env.dk + cl[id].nz * env.dl
                            + 2 * env.g_size),
                    };
                }
}

constexpr int kCachedAngularKinds = 4;
constexpr int angular_key(int a, int b, int c, int d) {
    return ((a * kCachedAngularKinds + b) * kCachedAngularKinds + c)
               * kCachedAngularKinds
           + d;
}

static const auto angular_layouts = [] {
    constexpr int kinds = kCachedAngularKinds;
    constexpr auto pair_width = [] {
        int sum = 0;
        for (int i = 0; i < kinds; ++i)
            for (int j = 0; j < kinds; ++j)
                sum += n_cart_of(i) * n_cart_of(j);
        return sum;
    }();
    struct Table {
        std::array<std::size_t, kinds * kinds * kinds * kinds> offset{};
        std::array<AngIdx, pair_width * pair_width> indices{};
    };
    Table table;
    std::size_t offset = 0;
    ShellBlock A{}, B{}, C{}, D{};
    for (A.l = 0; A.l < kinds; ++A.l)
        for (B.l = 0; B.l < kinds; ++B.l)
            for (C.l = 0; C.l < kinds; ++C.l)
                for (D.l = 0; D.l < kinds; ++D.l) {
                    RysEnv env{};
                    const bool swap_ab = A.l < B.l, swap_cd = C.l < D.l;
                    init_env(env, swap_ab ? B : A, swap_ab ? A : B,
                             swap_cd ? D : C, swap_cd ? C : D);
                    table.offset[angular_key(A.l, B.l, C.l, D.l)] = offset;
                    fill_ang_indices(env, table.indices.data() + offset,
                                     swap_ab, swap_cd);
                    offset += env.nfi * env.nfj * env.nfk * env.nfl;
                }
    return table;
}();

// Scratch for the non-canonical wrapper's canonical-kernel output. Reused
// per thread (resize-if-smaller); the used prefix is zeroed before each
// canonical accumulation.
static thread_local std::vector<double> tls_swap_scratch;

// Pair geometry follows libcint CINTset_pairdata (provenance below).
using PrimitivePair = ATV::cpu::scf::internal::RysPair::Primitive;
static void prepare_pairs(const ShellBlock& a, const ShellBlock& b,
                          std::vector<PrimitivePair>& pairs) {
    pairs.clear();
    pairs.reserve(static_cast<size_t>(a.n_prim) * b.n_prim);
    double r2 = 0.;
    for (int d = 0; d < 3; ++d)
        r2 += (a.center[d] - b.center[d]) * (a.center[d] - b.center[d]);
    for (int i = 0; i < a.n_prim; ++i)
        for (int j = 0; j < b.n_prim; ++j) {
            PrimitivePair p{};
            p.alpha[0] = a.alpha[i];
            p.alpha[1] = b.alpha[j];
            p.exponent = p.alpha[0] + p.alpha[1];
            for (int d = 0; d < 3; ++d)
                p.center[d] =
                    (p.alpha[0] * a.center[d] + p.alpha[1] * b.center[d])
                    / p.exponent;
            p.coefficient =
                a.coeff[i] * b.coeff[j]
                * std::exp(-p.alpha[0] * p.alpha[1] / p.exponent * r2);
            pairs.push_back(p);
        }
}

struct Products {
    const std::vector<PrimitivePair>*bra, *ket;
};

// ── Canonical-order ERI kernel ───────────────────────────────────────
// Runs the 2D-VRR + HRR assuming `li >= lj` and `lk >= ll`. The public
// `rys_eri_block` wrapper swaps shells and transposes the output buffer
// when those invariants are violated.
//
// omega == 0 is the bare 1/r path (bit-identical to the pre-RSH kernel).
// omega > 0 evaluates the erf(ω r)/r operator by the standard ρ-rescale
// (libcint / PySCF): θ = ω²/(ω²+ρ), ρ ← θ ρ. VRR/HRR are unchanged.
enum class SingleP { none, bra, ket };

template <bool Attenuated, int Roots, SingleP P = SingleP::none, int Shape = -1>
static void rys_eri_block_canonical(const ShellBlock& A, const ShellBlock& B,
                                    const ShellBlock& C, const ShellBlock& D,
                                    double omega, double* out,
                                    Products products, int output_key = -1) {
    RysEnv env;
    int nroots = Roots;
    double* g = nullptr;
    int n_out = 0;
    const AngIdx* ang_idx = nullptr;
    if constexpr (P == SingleP::none) {
        init_env<Shape>(env, A, B, C, D);
        nroots = Roots ? Roots : env.nroots;

        const size_t need = static_cast<size_t>(env.g_size) * 3;
        if (tls_g_buf.size() < need)
            tls_g_buf.resize(need);
        g = tls_g_buf.data();

        n_out = env.nfi * env.nfj * env.nfk * env.nfl;
        if (env.li < kCachedAngularKinds && env.lk < kCachedAngularKinds) {
            const int key = output_key >= 0
                                ? output_key
                                : angular_key(env.li, env.lj, env.lk, env.ll);
            ang_idx =
                angular_layouts.indices.data() + angular_layouts.offset[key];
        } else {
            if (tls_ang_idx.size() < static_cast<std::size_t>(n_out))
                tls_ang_idx.resize(n_out);
            fill_ang_indices(env, tls_ang_idx.data());
            ang_idx = tls_ang_idx.data();
        }
    }

    if (!products.bra) {
        static thread_local std::vector<PrimitivePair> bra, ket;
        prepare_pairs(A, B, bra);
        prepare_pairs(C, D, ket);
        products = {&bra, &ket};
    }
    for (const auto& ij : *products.bra) {
        const double aij = ij.exponent;
        const auto* rij = ij.center;
        for (const auto& kl : *products.ket) {
            const double akl = kl.exponent;
            const auto* rkl = kl.center;
            const double prim_coeff = ij.coefficient * kl.coefficient;
            // A zero contraction weight (including Gaussian underflow)
            // contributes nothing to any Cartesian component.
            if (prim_coeff == 0.0)
                continue;

            const double a1 = aij * akl;
            const double delta = aij + akl;
            double a0 = a1 / delta;
            const double theta =
                Attenuated ? 1.0 / (1.0 + a0 / (omega * omega)) : 1.0;
            a0 *= theta;
            const double rijkl[3] = {
                rij[0] - rkl[0],
                rij[1] - rkl[1],
                rij[2] - rkl[2],
            };
            const double rr =
                rijkl[0] * rijkl[0] + rijkl[1] * rijkl[1] + rijkl[2] * rijkl[2];
            const double x = a0 * rr;

            // Native convention prefactor — same structure as the
            // existing McMurchie–Davidson `eri_prim`:
            //   prefactor = 2 π^{5/2} / (g1 g2 √(g1+g2)) · K_AB · K_CD · cp·cq·cr·cs
            // Distribute into the Rys quadrature via fac1 that
            // libcint computes internally (`sqrt(a0/(a1³))`):
            //   fac1  = common_factor · √(a0 / a1³)
            //   common_factor = 2 π^{5/2}
            const double fac1 = kTwoPi25 * std::sqrt(a0 / (a1 * a1 * a1));
            const double gz_seed = fac1 * prim_coeff;

            double u[kRysMaxRoots], w[kRysMaxRoots];
            rys_roots(nroots, x, u, w);

            if constexpr (P != SingleP::none) {
                // With one p shell the first VRR coefficient gives the
                // three Cartesian integrals directly.
                const double u2 = a0 * u[0];
                const double tmp4 = 0.5 / (u2 * delta + a1);
                const double tmp1 = 2.0 * (u2 * tmp4);
                const double weight = w[0] * gz_seed;
                for (int axis = 0; axis < 3; ++axis) {
                    if constexpr (P == SingleP::bra)
                        out[axis] += ((rij[axis] - A.center[axis])
                                      - (tmp1 * akl) * rijkl[axis])
                                     * weight;
                    else
                        out[axis] += ((rkl[axis] - C.center[axis])
                                      + (tmp1 * aij) * rijkl[axis])
                                     * weight;
                }
                continue;
            }

            Rys2eCoeff bc;
            for (int irys = 0; irys < nroots; ++irys) {
                // Rys roots store u=t^2/(1-t^2). Attenuation maps
                // t^2 -> theta*t^2, hence u -> theta*u /
                // (1+(1-theta)*u); rescaling rho alone is insufficient
                // for off-center angular integrals and their derivatives.
                const double u2 =
                    Attenuated ? a0 * u[irys] / (1.0 + (1.0 - theta) * u[irys])
                               : a0 * u[irys];
                const double tmp4 = 0.5 / (u2 * delta + a1);
                const double tmp5 = u2 * tmp4;
                const double tmp1 = 2.0 * tmp5;
                const double tmp2 = tmp1 * akl;
                const double tmp3 = tmp1 * aij;
                bc.b00[irys] = tmp5;
                bc.b10[irys] = tmp5 + tmp4 * akl;
                bc.b01[irys] = tmp5 + tmp4 * aij;
                // i_base / k_base are true → rx_in_rij = ri, rx_in_rkl = rk.
                bc.c00x[irys] = (rij[0] - A.center[0]) - tmp2 * rijkl[0];
                bc.c00y[irys] = (rij[1] - A.center[1]) - tmp2 * rijkl[1];
                bc.c00z[irys] = (rij[2] - A.center[2]) - tmp2 * rijkl[2];
                bc.c0px[irys] = (rkl[0] - C.center[0]) + tmp3 * rijkl[0];
                bc.c0py[irys] = (rkl[1] - C.center[1]) + tmp3 * rijkl[1];
                bc.c0pz[irys] = (rkl[2] - C.center[2]) + tmp3 * rijkl[2];
            }

            // Seed the z-axis weight. g0_2e_2d resets gx/gy at
            // (i=0, k=0) and the VRR / HRR recurrences overwrite
            // every slot they touch, so the rest of the buffer
            // does not need to be memset — stale values live in
            // slots that the final contraction never reads.
            for (int irys = 0; irys < nroots; ++irys) {
                g[env.g_size * 2 + irys] = w[irys] * gz_seed;
            }

            g0_2e_2d<Roots, Shape>(g, bc, env);

            // HRR: first kl-shift (fills ll > 0 slots), then
            // ij-shift (reads all (k,l) slots). Matches the
            // order used by libcint's CINTg0_ik2d_4d.
            if (env.ll)
                for (int ax = 0; ax < 3; ++ax)
                    g_shift_kl<Shape>(g + ax * env.g_size, env, env.rkrl[ax]);
            if (env.lj)
                for (int ax = 0; ax < 3; ++ax)
                    g_shift_ij<Shape>(g + ax * env.g_size, env, env.rirj[ax]);

            // Contract to ERI(a,b,c,d) using precomputed angular indices.
            for (int c = 0; c < n_out; ++c) {
                const double* gx = g + ang_idx[c].ox;
                const double* gy = g + ang_idx[c].oy;
                const double* gz = g + ang_idx[c].oz;
                double val = 0.0;
                for (int irys = 0; irys < nroots; ++irys) {
                    val += gx[irys] * gy[irys] * gz[irys];
                }
                out[c] += val;
            }
        }
    }
}

// end rys_eri_block_canonical

} // namespace

// ── Derivative kernel: ∂(AB|CD)/∂R_X for X ∈ {A, B, C, D} ────────────
//
// Mirrors libcint's `int2e_ip1` algorithm. The plain ERI kernel above
// builds a 2D Rys grid for each primitive quartet; for the derivative
// we extend that grid by one angular step on the deriv side (bra or
// ket) and then read the derivative out via the nabla recurrence
//    ∂/∂R_{X_d} (ab|cd) = 2·α_X · (shift_+1_d | …) - n_{X,d} · (shift_-1_d | …)
// All three Cartesian axes share the same grid (only the axis-specific
// cartesian stride shifts) — a direct port of CINTnabla1i_2e in libcint.

namespace {

// Variant of g_shift_ij that accepts explicit max_j, max_k, max_l. The
// j-range must be bumped when the deriv is on B (j-side); the k-range
// must be bumped when the deriv is on C (k-side of the ket) because
// nabla reads `g[..., k=lk+1, ...]` at j=lj slots; likewise the l-range
// when the deriv is on D. max_k=env.lk and max_l=env.ll give plain HRR.
static void g_shift_ij_to(double* gaxis, const RysEnv& env, double rirj_d,
                          int max_j, int max_k, int max_l) {
    if (max_j <= 0)
        return;
    const int di = env.di;
    const int dj = env.dj;
    const int dl = env.dl;
    const int dk = env.dk;
    const int nroots = env.nroots;
    const int nmax = env.nmax;

    for (int j = 1; j <= max_j; ++j) {
        for (int l = 0; l <= max_l; ++l) {
            for (int k = 0; k <= max_k; ++k) {
                const int ptr = j * dj + l * dl + k * dk;
                const int n_end = nroots * (nmax + 1 - j);
                for (int n = 0; n < n_end; ++n) {
                    gaxis[ptr + n] =
                        rirj_d * gaxis[ptr + n - dj] + gaxis[ptr + n - dj + di];
                }
            }
        }
    }
}

// Variant of g_shift_kl that lets the caller bump the HRR l-range by one
// (needed when the deriv is on D, the l-side shell).
static void g_shift_kl_to(double* gaxis, const RysEnv& env, double rkrl_d,
                          int max_l) {
    if (max_l <= 0)
        return;
    const int di = env.di;
    const int dk = env.dk;
    const int dl = env.dl;
    const int nroots = env.nroots;
    const int nmax = env.nmax;
    const int mmax = env.mmax;

    for (int l = 1; l <= max_l; ++l) {
        for (int k = 0; k <= mmax - l; ++k) {
            for (int i = 0; i <= nmax; ++i) {
                const int ptr = l * dl + k * dk + i * di;
                for (int r = 0; r < nroots; ++r) {
                    gaxis[ptr + r] =
                        rkrl_d * gaxis[ptr + r - dl] + gaxis[ptr + r - dl + dk];
                }
            }
        }
    }
}

// Populate the enlarged-grid env used by the deriv kernel.
// Input env is the plain init_env output (i_base and k_base enforced true
// by the outer wrapper below). We bump one dimension on the appropriate
// side and recompute strides / nroots.
//
// deriv_center semantics:
//   0 → ∂/∂R_A (bra, i-side): VRR extended by 1 on bra  (dli += 1)
//   1 → ∂/∂R_B (bra, j-side): VRR extended by 1 on bra  (dli += 1)
//                              AND HRR extended by 1 on j (dlj += 1)
//   2 → ∂/∂R_C (ket, k-side): VRR extended by 1 on ket  (dlk += 1)
//   3 → ∂/∂R_D (ket, l-side): VRR extended by 1 on ket  (dlk += 1)
//                              AND HRR extended by 1 on l (dll += 1)
static void enlarge_env_for_deriv(RysEnv& env, int deriv_center) {
    const bool bra_deriv = (deriv_center == 0 || deriv_center == 1);
    const bool j_side = (deriv_center == 1);
    const bool l_side = (deriv_center == 3);

    if (bra_deriv) {
        env.nmax += 1; // extend 2D-VRR on i axis
        env.dli = env.li + env.lj + 2;
        if (j_side)
            env.dlj = env.lj + 2; // extend HRR on j axis
    } else {
        env.mmax += 1; // extend 2D-VRR on k axis
        env.dlk = env.lk + env.ll + 2;
        if (l_side)
            env.dll = env.ll + 2; // extend HRR on l axis
    }

    env.nroots = (env.nmax + env.mmax) / 2 + 1;
    env.di = env.nroots;
    env.dk = env.nroots * env.dli;
    env.dl = env.nroots * env.dli * env.dlk;
    env.dj = env.nroots * env.dli * env.dlk * env.dll;
    env.g_size = env.nroots * env.dli * env.dlk * env.dll * env.dlj;
}

// Optimizer structure transplanted from libcint v6.2.0, commit
// 42ec76d6b57d8f0de8e515109c809f67e52040eb, src/optimizer.c:
// CINTOpt_setij/CINTset_pairdata and gen_idx; src/cint2e.c CINT2e_loop;
// src/g2e.c CINTg2e_index_xyz; src/autocode/grad2.c int2e_ip1_optimizer.
// Apache-2.0, Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>.
// Pair geometry and angular offsets are independent of the density. Keep
// all primitives: this transplant introduces no new primitive screening.
struct AngIdxDeriv {
    int ox, oy, oz, n_deriv_x, n_deriv_y, n_deriv_z;
};
struct DerivLayout {
    RysEnv env{};
    int nabla_stride = 0;
    std::vector<AngIdxDeriv> ang_idx;
    DerivLayout(const ShellBlock& A, const ShellBlock& B, const ShellBlock& C,
                const ShellBlock& D, int deriv_center) {
        init_env(env, A, B, C, D);
        enlarge_env_for_deriv(env, deriv_center);

        CartComp ci[kMaxNCart], cj[kMaxNCart], ck[kMaxNCart], cl[kMaxNCart];
        fill_cart_comps_struct(env.li, ci);
        fill_cart_comps_struct(env.lj, cj);
        fill_cart_comps_struct(env.lk, ck);
        fill_cart_comps_struct(env.ll, cl);

        const int nb = env.nfj;
        const int nc = env.nfk;
        const int nd = env.nfl;
        const int n_out = env.nfi * nb * nc * nd;

        // Which shell is the deriv target, and on which Cartesian axis-stride
        // do we shift? For bra_deriv with i-side/j-side we shift by `di`/`dj`
        // on the axis-specific cartesian slot; for ket_deriv by `dk`/`dl`.
        const bool bra_deriv = (deriv_center == 0 || deriv_center == 1);
        const bool j_side = (deriv_center == 1);
        const bool l_side = (deriv_center == 3);
        nabla_stride =
            bra_deriv ? (j_side ? env.dj : env.di) : (l_side ? env.dl : env.dk);

        // Recurrence offsets and derivative exponents in flat output order,
        // shared by every primitive quartet with this angular shape.
        ang_idx.resize(static_cast<size_t>(n_out));
        {
            int c = 0;
            for (int ia = 0; ia < env.nfi; ++ia)
                for (int ib = 0; ib < nb; ++ib)
                    for (int ic = 0; ic < nc; ++ic)
                        for (int id = 0; id < nd; ++id) {
                            AngIdxDeriv& a = ang_idx[c];
                            a.ox = ci[ia].nx * env.di + cj[ib].nx * env.dj
                                   + ck[ic].nx * env.dk + cl[id].nx * env.dl;
                            a.oy = ci[ia].ny * env.di + cj[ib].ny * env.dj
                                   + ck[ic].ny * env.dk + cl[id].ny * env.dl;
                            a.oz = ci[ia].nz * env.di + cj[ib].nz * env.dj
                                   + ck[ic].nz * env.dk + cl[id].nz * env.dl;
                            const CartComp& cd = (deriv_center == 0)   ? ci[ia]
                                                 : (deriv_center == 1) ? cj[ib]
                                                 : (deriv_center == 2) ? ck[ic]
                                                                       : cl[id];
                            a.n_deriv_x = cd.nx;
                            a.n_deriv_y = cd.ny;
                            a.n_deriv_z = cd.nz;
                            ++c;
                        }
        }
    }
};
constexpr int kShellKinds = kRysMaxL + 1;
constexpr int kPairKinds = kShellKinds * kShellKinds;
constexpr int kDerivativeShapes = 4 * kPairKinds * kPairKinds;
static size_t derivative_shape(const ShellBlock& a, const ShellBlock& b,
                               const ShellBlock& c, const ShellBlock& d,
                               int center) {
    return (((a.l * kShellKinds + b.l) * kShellKinds + c.l) * kShellKinds + d.l)
               * 4
           + center;
}
// ── Canonical-order derivative kernel ────────────────────────────────
// Requires A.l >= B.l (i_base) and C.l >= D.l (k_base). The outer
// wrapper `rys_eri_block_deriv` swaps shells to enforce this.
//
// Output layout: out_axes[axis * n_out + ia*nbcd + ib*ncd + ic*nd + id]
// for axis ∈ {0,1,2} = {x,y,z}.
template <int Roots>
static void rys_eri_block_deriv_canonical_impl(
    const ShellBlock& A, const ShellBlock& B, const ShellBlock& C,
    const ShellBlock& D, int deriv_center, double omega, double* out_axes,
    const DerivLayout& layout, const std::vector<PrimitivePair>& bra_pairs,
    const std::vector<PrimitivePair>& ket_pairs, double* g) {
    auto env = layout.env;
    const int nroots = Roots ? Roots : env.nroots;
    if constexpr (Roots)
        env.nroots = Roots; // Propagate the fixed order into HRR as well.
    for (int d = 0; d < 3; ++d) {
        env.rirj[d] = A.center[d] - B.center[d];
        env.rkrl[d] = C.center[d] - D.center[d];
    }
    const auto& ang_idx = layout.ang_idx;
    const int n_out = static_cast<int>(ang_idx.size()),
              nabla_stride = layout.nabla_stride;
    const bool bra_deriv = deriv_center < 2, j_side = deriv_center == 1,
               l_side = deriv_center == 3;
    // HRR ranges — extended on whichever side the deriv lives.
    //   max_j/max_l: the HRR iteration bound in its own shift loop.
    //   max_k/max_l passed into g_shift_ij_to: the set of (k,l) slots at
    //     j=1..max_j that nabla will read. For ket-deriv the nabla
    //     reads beyond env.lk / env.ll so HRR must also cover those
    //     extended slots.
    const bool ket_deriv = !bra_deriv;
    const int hrr_max_j = j_side ? (env.lj + 1) : env.lj;
    const int hrr_max_l = l_side ? (env.ll + 1) : env.ll;
    const int hrr_ij_max_k = ket_deriv ? (env.lk + 1) : env.lk;
    const int hrr_ij_max_l = hrr_max_l;

    for (const auto& ij : bra_pairs) {
        const double aij = ij.exponent;
        const double* rij = ij.center;
        const double bra_coeff = ij.coefficient;
        for (const auto& kl : ket_pairs) {
            const double akl = kl.exponent;
            const double* rkl = kl.center;
            const double prim_coeff = bra_coeff * kl.coefficient;
            const double two_alpha = 2.
                                     * (bra_deriv ? ij.alpha[deriv_center]
                                                  : kl.alpha[deriv_center - 2]);

            const double a1 = aij * akl;
            const double delta = aij + akl;
            double a0 = a1 / delta;
            const double theta =
                omega > 0.0 ? 1.0 / (1.0 + a0 / (omega * omega)) : 1.0;
            a0 *= theta;
            const double rijkl[3] = {
                rij[0] - rkl[0],
                rij[1] - rkl[1],
                rij[2] - rkl[2],
            };
            const double rr =
                rijkl[0] * rijkl[0] + rijkl[1] * rijkl[1] + rijkl[2] * rijkl[2];
            const double x = a0 * rr;

            const double fac1 = kTwoPi25 * std::sqrt(a0 / (a1 * a1 * a1));
            const double gz_seed = fac1 * prim_coeff;

            double u[kRysMaxRoots], w[kRysMaxRoots];
            rys_roots(nroots, x, u, w);

            Rys2eCoeff bc;
            for (int irys = 0; irys < nroots; ++irys) {
                // Rys roots store u=t^2/(1-t^2). Attenuation maps
                // t^2 -> theta*t^2, hence u -> theta*u /
                // (1+(1-theta)*u); rescaling rho alone is insufficient
                // for off-center angular integrals and their derivatives.
                const double u2 =
                    a0 * u[irys] / (1.0 + (1.0 - theta) * u[irys]);
                const double tmp4 = 0.5 / (u2 * delta + a1);
                const double tmp5 = u2 * tmp4;
                const double tmp1 = 2.0 * tmp5;
                const double tmp2 = tmp1 * akl;
                const double tmp3 = tmp1 * aij;
                bc.b00[irys] = tmp5;
                bc.b10[irys] = tmp5 + tmp4 * akl;
                bc.b01[irys] = tmp5 + tmp4 * aij;
                bc.c00x[irys] = (rij[0] - A.center[0]) - tmp2 * rijkl[0];
                bc.c00y[irys] = (rij[1] - A.center[1]) - tmp2 * rijkl[1];
                bc.c00z[irys] = (rij[2] - A.center[2]) - tmp2 * rijkl[2];
                bc.c0px[irys] = (rkl[0] - C.center[0]) + tmp3 * rijkl[0];
                bc.c0py[irys] = (rkl[1] - C.center[1]) + tmp3 * rijkl[1];
                bc.c0pz[irys] = (rkl[2] - C.center[2]) + tmp3 * rijkl[2];
            }

            // Re-seed gx/gy/gz each primitive quartet. g0_2e_2d
            // overwrites the i>=1, k>=0 slots it walks, but the
            // (i=0, k=0) seeds must be fresh; and for the derivative
            // kernel we rely on the full VRR range being built.
            for (int irys = 0; irys < nroots; ++irys) {
                g[0 + irys] = 1.0;
                g[env.g_size + irys] = 1.0;
                g[env.g_size * 2 + irys] = w[irys] * gz_seed;
            }

            g0_2e_2d<Roots>(g, bc, env);

            // HRR (with extended j / k / l ranges when the deriv
            // lives on the corresponding side).
            for (int ax = 0; ax < 3; ++ax) {
                double* ga = g + ax * env.g_size;
                g_shift_kl_to(ga, env, env.rkrl[ax], hrr_max_l);
                g_shift_ij_to(ga, env, env.rirj[ax], hrr_max_j, hrr_ij_max_k,
                              hrr_ij_max_l);
            }

            // Nabla recurrence → 3 axes of derivative. The "raise"
            // term ((a+1_d b|cd) or analogous) shifts one Cartesian
            // index by +nabla_stride on the axis-specific g-channel;
            // the "lower" term shifts by -nabla_stride (only if the
            // target component's Cartesian exponent is > 0).
            const int gs = env.g_size;
            for (int c = 0; c < n_out; ++c) {
                const AngIdxDeriv& a = ang_idx[c];
                const int ox = a.ox, oy = a.oy, oz = a.oz;

                // x-axis: shift the deriv shell's x-component by ±1
                double vx_plus = 0.0, vx_minus = 0.0;
                for (int r = 0; r < nroots; ++r)
                    vx_plus += g[ox + nabla_stride + r] * g[gs + oy + r]
                               * g[gs * 2 + oz + r];
                if (a.n_deriv_x > 0) {
                    for (int r = 0; r < nroots; ++r)
                        vx_minus += g[ox - nabla_stride + r] * g[gs + oy + r]
                                    * g[gs * 2 + oz + r];
                }
                const double dx = two_alpha * vx_plus - a.n_deriv_x * vx_minus;

                // y-axis
                double vy_plus = 0.0, vy_minus = 0.0;
                for (int r = 0; r < nroots; ++r)
                    vy_plus += g[ox + r] * g[gs + oy + nabla_stride + r]
                               * g[gs * 2 + oz + r];
                if (a.n_deriv_y > 0) {
                    for (int r = 0; r < nroots; ++r)
                        vy_minus += g[ox + r] * g[gs + oy - nabla_stride + r]
                                    * g[gs * 2 + oz + r];
                }
                const double dy = two_alpha * vy_plus - a.n_deriv_y * vy_minus;

                // z-axis
                double vz_plus = 0.0, vz_minus = 0.0;
                for (int r = 0; r < nroots; ++r)
                    vz_plus += g[ox + r] * g[gs + oy + r]
                               * g[gs * 2 + oz + nabla_stride + r];
                if (a.n_deriv_z > 0) {
                    for (int r = 0; r < nroots; ++r)
                        vz_minus += g[ox + r] * g[gs + oy + r]
                                    * g[gs * 2 + oz - nabla_stride + r];
                }
                const double dz = two_alpha * vz_plus - a.n_deriv_z * vz_minus;

                out_axes[c] += dx;
                out_axes[1 * n_out + c] += dy;
                out_axes[2 * n_out + c] += dz;
            }
        }
    }
}

// libcint v6.2.0 src/autocode/grad2.c CINTgout2e_int2e_ip1
// explicitly specializes root readout for orders 1..4. Preserve the same
// raise/lower expressions and summation order, making their loop bounds
// immutable for the compiler; higher orders retain the dynamic kernel.
static void rys_eri_block_deriv_canonical(
    const ShellBlock& A, const ShellBlock& B, const ShellBlock& C,
    const ShellBlock& D, int deriv_center, double omega, double* out_axes,
    const DerivLayout& layout, const std::vector<PrimitivePair>& bra_pairs,
    const std::vector<PrimitivePair>& ket_pairs, double* recurrence) {
    switch (layout.env.nroots) {
    case 1:
        return rys_eri_block_deriv_canonical_impl<1>(
            A, B, C, D, deriv_center, omega, out_axes, layout, bra_pairs,
            ket_pairs, recurrence);
    case 2:
        return rys_eri_block_deriv_canonical_impl<2>(
            A, B, C, D, deriv_center, omega, out_axes, layout, bra_pairs,
            ket_pairs, recurrence);
    case 3:
        return rys_eri_block_deriv_canonical_impl<3>(
            A, B, C, D, deriv_center, omega, out_axes, layout, bra_pairs,
            ket_pairs, recurrence);
    case 4:
        return rys_eri_block_deriv_canonical_impl<4>(
            A, B, C, D, deriv_center, omega, out_axes, layout, bra_pairs,
            ket_pairs, recurrence);
    default:
        return rys_eri_block_deriv_canonical_impl<0>(
            A, B, C, D, deriv_center, omega, out_axes, layout, bra_pairs,
            ket_pairs, recurrence);
    }
}

// Three-center shared-quadrature derivative kernel (bare Coulomb): one Rys
// grid serves dA, dB and dC of the same quartet.
// Populate the enlarged-grid env used by the deriv kernel.
// Input env is the plain init_env output (i_base and k_base enforced true
// by the outer wrapper below). We bump one dimension on the appropriate
// side and recompute strides / nroots.
//
// deriv_center semantics:
//   0 → ∂/∂R_A (bra, i-side): VRR extended by 1 on bra  (dli += 1)
//   1 → ∂/∂R_B (bra, j-side): VRR extended by 1 on bra  (dli += 1)
//                              AND HRR extended by 1 on j (dlj += 1)
//   2 → ∂/∂R_C (ket, k-side): VRR extended by 1 on ket  (dlk += 1)
//   3 → ∂/∂R_D (ket, l-side): VRR extended by 1 on ket  (dlk += 1)
//                              AND HRR extended by 1 on l (dll += 1)
static void enlarge_env_for_three_center_deriv(RysEnv& env, int deriv_center,
                                               bool three_centers) {
    const bool bra_deriv = (deriv_center == 0 || deriv_center == 1);
    const bool j_side = three_centers || deriv_center == 1;
    const bool l_side = (deriv_center == 3);

    // The shared grid contains both raises, but each integral uses only one.
    const int derivative_roots = (env.nmax + env.mmax + 1) / 2 + 1;
    if (bra_deriv || three_centers) {
        env.nmax += 1; // extend 2D-VRR on i axis
        env.dli = env.li + env.lj + 2;
        if (j_side)
            env.dlj = env.lj + 2; // extend HRR on j axis
    }
    if (!bra_deriv || three_centers) {
        env.mmax += 1; // extend 2D-VRR on k axis
        env.dlk = env.lk + env.ll + 2;
        if (l_side)
            env.dll = env.ll + 2; // extend HRR on l axis
    }

    env.nroots = derivative_roots;
    env.di = env.nroots;
    env.dk = env.nroots * env.dli;
    env.dl = env.nroots * env.dli * env.dlk;
    env.dj = env.nroots * env.dli * env.dlk * env.dll;
    env.g_size = env.nroots * env.dli * env.dlk * env.dll * env.dlj;
}

// ── Canonical-order derivative kernel ────────────────────────────────
// Requires A.l >= B.l (i_base) and C.l >= D.l (k_base). The outer
// wrapper `rys_eri_block_deriv` swaps shells to enforce this.
//
// Output layout: out_axes[axis * n_out + ia*nbcd + ib*ncd + ic*nd + id]
// for axis ∈ {0,1,2} = {x,y,z}.
// For three centers, deriv_center identifies the original C after swapping.
// out_i and out_j receive the two canonical bra derivatives.
template <int Roots, bool ThreeCenters = false>
static void rys_eri_block_deriv_three_center_canonical(
    const ShellBlock& A, const ShellBlock& B, const ShellBlock& C,
    const ShellBlock& D, int deriv_center, double omega, double* out_axes,
    double* out_i = nullptr, double* out_j = nullptr, bool swap_ab = false,
    bool swap_cd = false) {
    RysEnv env;
    init_env(env, A, B, C, D);
    enlarge_env_for_three_center_deriv(env, deriv_center, ThreeCenters);
    const int nroots = Roots ? Roots : env.nroots;

    const size_t need = static_cast<size_t>(env.g_size) * 3;
    if (tls_g_buf.size() < need)
        tls_g_buf.resize(need);
    double* g = tls_g_buf.data();

    CartComp ci[kMaxNCart], cj[kMaxNCart], ck[kMaxNCart], cl[kMaxNCart];
    fill_cart_comps_struct(env.li, ci);
    fill_cart_comps_struct(env.lj, cj);
    fill_cart_comps_struct(env.lk, ck);
    fill_cart_comps_struct(env.ll, cl);

    const int nb = env.nfj;
    const int nc = env.nfk;
    const int nd = env.nfl;
    const int ncd = nc * nd;
    const int nbcd = nb * ncd;
    const int n_out = env.nfi * nbcd;

    // Which shell is the deriv target, and on which Cartesian axis-stride
    // do we shift? For bra_deriv with i-side/j-side we shift by `di`/`dj`
    // on the axis-specific cartesian slot; for ket_deriv by `dk`/`dl`.
    const bool bra_deriv = (deriv_center == 0 || deriv_center == 1);
    const bool j_side = (deriv_center == 1);
    const bool l_side = (deriv_center == 3);
    const int nabla_stride =
        bra_deriv ? (j_side ? env.dj : env.di) : (l_side ? env.dl : env.dk);
    // Store the powers needed by each lowering term alongside the offsets.
    struct AngIdxDeriv {
        int ox, oy, oz, out_idx;
        CartComp powers[ThreeCenters ? 3 : 1];
    };
    std::vector<AngIdxDeriv> ang_idx(static_cast<size_t>(n_out));
    {
        int c = 0;
        for (int ia = 0; ia < env.nfi; ++ia)
            for (int ib = 0; ib < nb; ++ib)
                for (int ic = 0; ic < nc; ++ic)
                    for (int id = 0; id < nd; ++id) {
                        AngIdxDeriv& a = ang_idx[c];
                        a.ox = ci[ia].nx * env.di + cj[ib].nx * env.dj
                               + ck[ic].nx * env.dk + cl[id].nx * env.dl;
                        a.oy = ci[ia].ny * env.di + cj[ib].ny * env.dj
                               + ck[ic].ny * env.dk + cl[id].ny * env.dl;
                        a.oz = ci[ia].nz * env.di + cj[ib].nz * env.dj
                               + ck[ic].nz * env.dk + cl[id].nz * env.dl;
                        a.out_idx = c;
                        a.powers[0] = (deriv_center == 0)   ? ci[ia]
                                      : (deriv_center == 1) ? cj[ib]
                                      : (deriv_center == 2) ? ck[ic]
                                                            : cl[id];
                        if constexpr (ThreeCenters) {
                            a.powers[1] = ci[ia];
                            a.powers[2] = cj[ib];
                            const int bra =
                                swap_ab ? ib * env.nfi + ia : ia * nb + ib;
                            const int ket =
                                swap_cd ? id * nc + ic : ic * nd + id;
                            a.out_idx = bra * ncd + ket;
                        }
                        ++c;
                    }
    }

    // Precompute ket geometry (invariant across bra primitives).
    struct KetPair {
        double akl, rkl[3], kcd_coeff;
    };
    // Size primitive-pair storage from the actual contraction (libcint
    // CINTset_pairdata); a fixed 8x8 buffer overflows longer shells.
    static thread_local std::vector<KetPair> ket_pairs;
    ket_pairs.resize(static_cast<size_t>(C.n_prim) * D.n_prim);
    const int nket = C.n_prim * D.n_prim;
    {
        int k = 0;
        for (int r = 0; r < C.n_prim; ++r) {
            const double ac = C.alpha[r];
            for (int s = 0; s < D.n_prim; ++s) {
                const double ad = D.alpha[s];
                const double akl = ac + ad;
                ket_pairs[k].akl = akl;
                for (int d = 0; d < 3; ++d)
                    ket_pairs[k].rkl[d] =
                        (ac * C.center[d] + ad * D.center[d]) / akl;
                const double dCD[3] = {C.center[0] - D.center[0],
                                       C.center[1] - D.center[1],
                                       C.center[2] - D.center[2]};
                const double rCD2 =
                    dCD[0] * dCD[0] + dCD[1] * dCD[1] + dCD[2] * dCD[2];
                ket_pairs[k].kcd_coeff =
                    C.coeff[r] * D.coeff[s] * std::exp(-ac * ad / akl * rCD2);
                ++k;
            }
        }
    }

    // HRR ranges — extended on whichever side the deriv lives.
    //   max_j/max_l: the HRR iteration bound in its own shift loop.
    //   max_k/max_l passed into g_shift_ij_to: the set of (k,l) slots at
    //     j=1..max_j that nabla will read. For ket-deriv the nabla
    //     reads beyond env.lk / env.ll so HRR must also cover those
    //     extended slots.
    const int hrr_max_j = env.lj + (ThreeCenters || j_side);
    const int hrr_max_l = env.ll + l_side;
    // Raising l leaves k unchanged. The corner (lk+1,ll+1) is unbuilt.
    const int hrr_ij_max_k = env.lk + (!bra_deriv && !l_side);
    const int hrr_ij_max_l = hrr_max_l;

    for (int p = 0; p < A.n_prim; ++p) {
        const double aa = A.alpha[p];
        const double ca = A.coeff[p];

        for (int q = 0; q < B.n_prim; ++q) {
            const double ab = B.alpha[q];
            const double cb = B.coeff[q];
            const double aij = aa + ab;
            const double rij[3] = {
                (aa * A.center[0] + ab * B.center[0]) / aij,
                (aa * A.center[1] + ab * B.center[1]) / aij,
                (aa * A.center[2] + ab * B.center[2]) / aij,
            };
            const double dAB[3] = {
                A.center[0] - B.center[0],
                A.center[1] - B.center[1],
                A.center[2] - B.center[2],
            };
            const double rAB2 =
                dAB[0] * dAB[0] + dAB[1] * dAB[1] + dAB[2] * dAB[2];
            const double K_AB = std::exp(-aa * ab / aij * rAB2);
            const double bra_coeff = ca * cb * K_AB;

            // Primitive exponent on the deriv shell, picked per primitive.
            // For deriv on A: varies with p. For deriv on B: varies with q.
            // For deriv on C/D: varies inside the ket loop below.
            const double alpha_bra_deriv = (deriv_center == 0)   ? aa
                                           : (deriv_center == 1) ? ab
                                                                 : 0.0;

            for (int kk = 0; kk < nket; ++kk) {
                const double akl = ket_pairs[kk].akl;
                const double* rkl = ket_pairs[kk].rkl;
                const double prim_coeff = bra_coeff * ket_pairs[kk].kcd_coeff;

                // Primitive exponent on the deriv shell for ket targets.
                double alpha_ket_deriv = 0.0;
                if (deriv_center == 2 || deriv_center == 3) {
                    const int r = kk / D.n_prim;
                    const int s = kk % D.n_prim;
                    alpha_ket_deriv =
                        (deriv_center == 2) ? C.alpha[r] : D.alpha[s];
                }
                const double two_alpha = bra_deriv ? (2.0 * alpha_bra_deriv)
                                                   : (2.0 * alpha_ket_deriv);

                const double a1 = aij * akl;
                const double delta = aij + akl;
                double a0 = a1 / delta;
                const double theta =
                    omega > 0.0 ? 1.0 / (1.0 + a0 / (omega * omega)) : 1.0;
                a0 *= theta;
                const double rijkl[3] = {
                    rij[0] - rkl[0],
                    rij[1] - rkl[1],
                    rij[2] - rkl[2],
                };
                const double rr = rijkl[0] * rijkl[0] + rijkl[1] * rijkl[1]
                                  + rijkl[2] * rijkl[2];
                const double x = a0 * rr;

                const double fac1 = kTwoPi25 * std::sqrt(a0 / (a1 * a1 * a1));
                const double gz_seed = fac1 * prim_coeff;

                double u[kRysMaxRoots], w[kRysMaxRoots];
                rys_roots(nroots, x, u, w);

                Rys2eCoeff bc;
                for (int irys = 0; irys < nroots; ++irys) {
                    // Rys roots store u=t^2/(1-t^2). Attenuation maps
                    // t^2 -> theta*t^2, hence u -> theta*u /
                    // (1+(1-theta)*u); rescaling rho alone is insufficient
                    // for off-center angular integrals and their derivatives.
                    const double u2 =
                        ThreeCenters
                            ? a0 * u[irys]
                            : a0 * u[irys] / (1.0 + (1.0 - theta) * u[irys]);
                    const double tmp4 = 0.5 / (u2 * delta + a1);
                    const double tmp5 = u2 * tmp4;
                    const double tmp1 = 2.0 * tmp5;
                    const double tmp2 = tmp1 * akl;
                    const double tmp3 = tmp1 * aij;
                    bc.b00[irys] = tmp5;
                    bc.b10[irys] = tmp5 + tmp4 * akl;
                    bc.b01[irys] = tmp5 + tmp4 * aij;
                    bc.c00x[irys] = (rij[0] - A.center[0]) - tmp2 * rijkl[0];
                    bc.c00y[irys] = (rij[1] - A.center[1]) - tmp2 * rijkl[1];
                    bc.c00z[irys] = (rij[2] - A.center[2]) - tmp2 * rijkl[2];
                    bc.c0px[irys] = (rkl[0] - C.center[0]) + tmp3 * rijkl[0];
                    bc.c0py[irys] = (rkl[1] - C.center[1]) + tmp3 * rijkl[1];
                    bc.c0pz[irys] = (rkl[2] - C.center[2]) + tmp3 * rijkl[2];
                }

                // g0_2e_2d initializes the x and y seeds for every root.
                for (int irys = 0; irys < nroots; ++irys)
                    g[env.g_size * 2 + irys] = w[irys] * gz_seed;

                g0_2e_2d<Roots>(g, bc, env);

                // HRR (with extended j / k / l ranges when the deriv
                // lives on the corresponding side).
                for (int ax = 0; ax < 3; ++ax) {
                    double* ga = g + ax * env.g_size;
                    g_shift_kl_to(ga, env, env.rkrl[ax], hrr_max_l);
                    g_shift_ij_to(ga, env, env.rirj[ax], hrr_max_j,
                                  hrr_ij_max_k, hrr_ij_max_l);
                }

                // Nabla recurrence → 3 axes of derivative. The "raise"
                // term ((a+1_d b|cd) or analogous) shifts one Cartesian
                // index by +nabla_stride on the axis-specific g-channel;
                // the "lower" term shifts by -nabla_stride (only if the
                // target component's Cartesian exponent is > 0).
                const int gs = env.g_size;
                for (int c = 0; c < n_out; ++c) {
                    const AngIdxDeriv& a = ang_idx[c];
                    const double* gx = g + a.ox;
                    const double* gy = g + gs + a.oy;
                    const double* gz = g + 2 * gs + a.oz;

                    // Each center retains its own increasing-root reductions.
                    const auto contract = [&](int stride, double scale,
                                              const CartComp& power,
                                              double* out) {
                        double xp = 0.0, yp = 0.0, zp = 0.0;
                        for (int r = 0; r < nroots; ++r) {
                            const double x0 = gx[r], y0 = gy[r], z0 = gz[r];
                            xp += gx[stride + r] * y0 * z0;
                            yp += x0 * gy[stride + r] * z0;
                            zp += x0 * y0 * gz[stride + r];
                        }
                        double xm = 0.0, ym = 0.0, zm = 0.0;
                        if (power.nx > 0)
                            for (int r = 0; r < nroots; ++r)
                                xm += gx[r - stride] * gy[r] * gz[r];
                        if (power.ny > 0)
                            for (int r = 0; r < nroots; ++r)
                                ym += gx[r] * gy[r - stride] * gz[r];
                        if (power.nz > 0)
                            for (int r = 0; r < nroots; ++r)
                                zm += gx[r] * gy[r] * gz[r - stride];
                        out[a.out_idx] += scale * xp - power.nx * xm;
                        out[n_out + a.out_idx] += scale * yp - power.ny * ym;
                        out[2 * n_out + a.out_idx] +=
                            scale * zp - power.nz * zm;
                    };
                    contract(nabla_stride, two_alpha, a.powers[0], out_axes);
                    if constexpr (ThreeCenters) {
                        contract(env.di, 2.0 * aa, a.powers[1], out_i);
                        contract(env.dj, 2.0 * ab, a.powers[2], out_j);
                    }
                }
            }
        }
    }
}

} // namespace

// ── Public API: rys_eri_block_deriv ──────────────────────────────────

// Helper: map `deriv_center` under a bra-swap (A↔B) or ket-swap (C↔D)
// to the equivalent center in the swapped-shell frame.
//   swap_ab: 0↔1 (A↔B); 2 and 3 unchanged
//   swap_cd: 2↔3 (C↔D); 0 and 1 unchanged
static inline int remap_deriv_center(int dc, bool swap_ab, bool swap_cd) {
    if (swap_ab && (dc == 0 || dc == 1))
        dc ^= 1;
    if (swap_cd && (dc == 2 || dc == 3))
        dc ^= 1;
    return dc;
}

void internal::rys_eri_block_deriv_abc(const ShellBlock& A, const ShellBlock& B,
                                       const ShellBlock& C, const ShellBlock& D,
                                       double* out_a, double* out_b,
                                       double* out_c) {
    check_root_budget(A, B, C, D, /*extra_l=*/1);
    const bool swap_ab = A.l < B.l;
    const bool swap_cd = C.l < D.l;
    const int dc = remap_deriv_center(2, swap_ab, swap_cd);
    const auto evaluate = [&]<int Roots>() {
        rys_eri_block_deriv_three_center_canonical<Roots, true>(
            swap_ab ? B : A, swap_ab ? A : B, swap_cd ? D : C, swap_cd ? C : D,
            dc, 0.0, out_c, swap_ab ? out_b : out_a, swap_ab ? out_a : out_b,
            swap_ab, swap_cd);
    };
    switch ((A.l + B.l + C.l + D.l + 1) / 2 + 1) {
    case 1:
        return evaluate.operator()<1>();
    case 2:
        return evaluate.operator()<2>();
    case 3:
        return evaluate.operator()<3>();
    default:
        return evaluate.operator()<0>();
    }
}

static void rys_eri_deriv_dispatch(const ShellBlock& A, const ShellBlock& B,
                                   const ShellBlock& C, const ShellBlock& D,
                                   int deriv_center, double omega,
                                   double* out_axes) {
    check_root_budget(A, B, C, D, /*extra_l=*/1);
    const bool swap_ab = A.l < B.l;
    const bool swap_cd = C.l < D.l;

    const ShellBlock& Ae = swap_ab ? B : A;
    const ShellBlock& Be = swap_ab ? A : B;
    const ShellBlock& Ce = swap_cd ? D : C;
    const ShellBlock& De = swap_cd ? C : D;

    const int dc_kernel = remap_deriv_center(deriv_center, swap_ab, swap_cd);

    // Standalone blocks refresh their temporary pairs on every call; the
    // geometry-owned direct engine supplies its immutable pairs separately.
    static thread_local std::vector<PrimitivePair> bra_pairs, ket_pairs;
    prepare_pairs(Ae, Be, bra_pairs);
    prepare_pairs(Ce, De, ket_pairs);
    // Finite angular-shape cache; coordinates and coefficients never key it.
    static thread_local std::array<std::unique_ptr<DerivLayout>,
                                   kDerivativeShapes>
        layouts;
    auto& cached_layout = layouts[derivative_shape(Ae, Be, Ce, De, dc_kernel)];
    if (!cached_layout)
        cached_layout =
            std::make_unique<DerivLayout>(Ae, Be, Ce, De, dc_kernel);
    const auto& layout = *cached_layout;
    const size_t need = static_cast<size_t>(layout.env.g_size) * 3;
    if (tls_g_buf.size() < need)
        tls_g_buf.resize(need);

    const int na = A.n_cart;
    const int nb = B.n_cart;
    const int nc = C.n_cart;
    const int nd = D.n_cart;
    const int nae = Ae.n_cart;
    const int nbe = Be.n_cart;
    const int nce = Ce.n_cart;
    const int nde = De.n_cart;

    if (!swap_ab && !swap_cd) {
        rys_eri_block_deriv_canonical(Ae, Be, Ce, De, dc_kernel, omega,
                                      out_axes, layout, bra_pairs, ket_pairs,
                                      tls_g_buf.data());
        return;
    }

    // Non-canonical: run canonical into scratch, then permute output
    // indices back to the caller's (A, B, C, D) ordering. The axis
    // dimension is independent of bra/ket swaps (shell swaps only
    // affect AO indices, not Cartesian directions).
    const size_t n_out_orig = static_cast<size_t>(na) * nb * nc * nd;
    static thread_local std::vector<double> scratch;
    const auto scratch_size = static_cast<size_t>(nae) * nbe * nce * nde * 3;
    scratch.resize(scratch_size);
    std::fill(scratch.begin(), scratch.end(), 0.);
    rys_eri_block_deriv_canonical(Ae, Be, Ce, De, dc_kernel, omega,
                                  scratch.data(), layout, bra_pairs, ket_pairs,
                                  tls_g_buf.data());

    const size_t n_out_kernel = static_cast<size_t>(nae) * nbe * nce * nde;
    for (int axis = 0; axis < 3; ++axis) {
        const double* sa = scratch.data() + axis * n_out_kernel;
        double* oa = out_axes + axis * n_out_orig;
        for (int ia = 0; ia < na; ++ia)
            for (int ib = 0; ib < nb; ++ib)
                for (int ic = 0; ic < nc; ++ic)
                    for (int id = 0; id < nd; ++id) {
                        const int iae = swap_ab ? ib : ia;
                        const int ibe = swap_ab ? ia : ib;
                        const int ice = swap_cd ? id : ic;
                        const int ide = swap_cd ? ic : id;
                        oa[((ia * nb + ib) * nc + ic) * nd + id] +=
                            sa[((iae * nbe + ibe) * nce + ice) * nde + ide];
                    }
    }
}

void rys_eri_block_deriv(const ShellBlock& A, const ShellBlock& B,
                         const ShellBlock& C, const ShellBlock& D,
                         int deriv_center, double* out_axes) {
    rys_eri_deriv_dispatch(A, B, C, D, deriv_center, 0.0, out_axes);
}

void rys_eri_erf_block_deriv(const ShellBlock& A, const ShellBlock& B,
                             const ShellBlock& C, const ShellBlock& D,
                             int deriv_center, double omega, double* out_axes) {
    if (!(omega >= 0.0) || !std::isfinite(omega))
        throw std::invalid_argument(
            "rys_eri_erf_block_deriv: omega must be finite and >= 0");
    if (deriv_center < 0 || deriv_center > 3)
        throw std::invalid_argument(
            "rys_eri_erf_block_deriv: deriv_center must be in [0, 3]");
    rys_eri_deriv_dispatch(A, B, C, D, deriv_center, omega, out_axes);
}

// ── Public API ───────────────────────────────────────────────────────

template <bool Attenuated, int Roots = 0>
static void rys_eri_dispatch(const ShellBlock& A, const ShellBlock& B,
                             const ShellBlock& C, const ShellBlock& D,
                             double omega, double* out,
                             Products products = {}) {
    check_root_budget(A, B, C, D, /*extra_l=*/0);
    const bool swap_ab = A.l < B.l;
    const bool swap_cd = C.l < D.l;

    if constexpr (!Attenuated && Roots == 1) {
        // A single p shell always has the same flat xyz order after
        // canonicalizing either shell pair.
        if (A.l + B.l == 1 && C.l == 0 && D.l == 0)
            return rys_eri_block_canonical<false, 1, SingleP::bra>(
                swap_ab ? B : A, swap_ab ? A : B, C, D, omega, out, products);
        if (C.l + D.l == 1 && A.l == 0 && B.l == 0)
            return rys_eri_block_canonical<false, 1, SingleP::ket>(
                A, B, swap_cd ? D : C, swap_cd ? C : D, omega, out, products);
    }

    if constexpr (!Attenuated && Roots == 2) {
        if ((A.l | B.l | C.l | D.l) <= 1) {
            const ShellBlock& Ae = swap_ab ? B : A;
            const ShellBlock& Be = swap_ab ? A : B;
            const ShellBlock& Ce = swap_cd ? D : C;
            const ShellBlock& De = swap_cd ? C : D;
            const int output_key = angular_key(A.l, B.l, C.l, D.l);
            const int shape = (Ae.l << 3) | (Be.l << 2) | (Ce.l << 1) | De.l;
            switch (shape) {
            case 0b0011: // (ss|pp)
                return rys_eri_block_canonical<false, 2, SingleP::none, 0b0011>(
                    Ae, Be, Ce, De, omega, out, products, output_key);
            case 0b1010: // (ps|ps)
                return rys_eri_block_canonical<false, 2, SingleP::none, 0b1010>(
                    Ae, Be, Ce, De, omega, out, products, output_key);
            case 0b1011: // (ps|pp)
                return rys_eri_block_canonical<false, 2, SingleP::none, 0b1011>(
                    Ae, Be, Ce, De, omega, out, products, output_key);
            case 0b1100: // (pp|ss)
                return rys_eri_block_canonical<false, 2, SingleP::none, 0b1100>(
                    Ae, Be, Ce, De, omega, out, products, output_key);
            case 0b1110: // (pp|ps)
                return rys_eri_block_canonical<false, 2, SingleP::none, 0b1110>(
                    Ae, Be, Ce, De, omega, out, products, output_key);
            }
        }
    }

    if (!swap_ab && !swap_cd) {
        rys_eri_block_canonical<Attenuated, Roots>(A, B, C, D, omega, out,
                                                   products);
        return;
    }

    // Non-canonical shell ordering: run the canonical kernel on the
    // swapped inputs into a scratch buffer, then copy back with the
    // bra / ket indices transposed. Relies on the 8-fold ERI symmetry
    //     (ab|cd) = (ba|cd) = (ab|dc) = (ba|dc)
    // (all bra/ket swaps commute with the integral value).
    const ShellBlock& Ae = swap_ab ? B : A;
    const ShellBlock& Be = swap_ab ? A : B;
    const ShellBlock& Ce = swap_cd ? D : C;
    const ShellBlock& De = swap_cd ? C : D;

    // The layout table maps canonical recurrence offsets to the original
    // output order for s/p/d/f, so these blocks can accumulate directly.
    if (Ae.l < kCachedAngularKinds && Ce.l < kCachedAngularKinds) {
        const int key = angular_key(A.l, B.l, C.l, D.l);
        return rys_eri_block_canonical<Attenuated, Roots>(Ae, Be, Ce, De, omega,
                                                          out, products, key);
    }

    const int nae = Ae.n_cart;
    const int nbe = Be.n_cart;
    const int nce = Ce.n_cart;
    const int nde = De.n_cart;
    // Per-thread reused scratch (resize-if-smaller); the canonical kernel
    // accumulates (+=), so zero the used prefix before the call.
    const size_t sc_need = static_cast<size_t>(nae) * nbe * nce * nde;
    if (tls_swap_scratch.size() < sc_need)
        tls_swap_scratch.resize(sc_need);
    double* scratch = tls_swap_scratch.data();
    std::fill(scratch, scratch + sc_need, 0.0);
    rys_eri_block_canonical<Attenuated, Roots>(Ae, Be, Ce, De, omega, scratch,
                                               products);

    const int na = A.n_cart;
    const int nb = B.n_cart;
    const int nc = C.n_cart;
    const int nd = D.n_cart;
    for (int ia = 0; ia < na; ++ia) {
        for (int ib = 0; ib < nb; ++ib) {
            for (int ic = 0; ic < nc; ++ic) {
                for (int id = 0; id < nd; ++id) {
                    const int iae = swap_ab ? ib : ia;
                    const int ibe = swap_ab ? ia : ib;
                    const int ice = swap_cd ? id : ic;
                    const int ide = swap_cd ? ic : id;
                    const double v =
                        scratch[((iae * nbe + ibe) * nce + ice) * nde + ide];
                    out[((ia * nb + ib) * nc + ic) * nd + id] += v;
                }
            }
        }
    }
}

template <bool Attenuated = false>
static void coulomb_block(const ShellBlock& A, const ShellBlock& B,
                          const ShellBlock& C, const ShellBlock& D, double* out,
                          Products products, double omega = 0.) {
    // A fixed root count lets the compiler unroll the short recurrence
    // and contraction loops without changing quadrature or summation order.
    switch ((A.l + B.l + C.l + D.l) / 2 + 1) {
    case 1:
        return rys_eri_dispatch<Attenuated, 1>(A, B, C, D, omega, out,
                                               products);
    case 2:
        return rys_eri_dispatch<Attenuated, 2>(A, B, C, D, omega, out,
                                               products);
    case 3:
        return rys_eri_dispatch<Attenuated, 3>(A, B, C, D, omega, out,
                                               products);
    case 4:
        return rys_eri_dispatch<Attenuated, 4>(A, B, C, D, omega, out,
                                               products);
    case 5:
        return rys_eri_dispatch<Attenuated, 5>(A, B, C, D, omega, out,
                                               products);
    default:
        return rys_eri_dispatch<Attenuated>(A, B, C, D, omega, out, products);
    }
}

void rys_eri_block(const ShellBlock& A, const ShellBlock& B,
                   const ShellBlock& C, const ShellBlock& D, double* out) {
    coulomb_block(A, B, C, D, out, {});
}

void rys_eri_erf_block(const ShellBlock& A, const ShellBlock& B,
                       const ShellBlock& C, const ShellBlock& D, double omega,
                       double* out) {
    if (!std::isfinite(omega) || omega < 0.0) {
        throw std::invalid_argument(
            "rys_eri_erf_block: omega must be finite and >= 0 [1/Bohr]; "
            "omega = 0 is the bare 1/r operator (identity with rys_eri_block)");
    }
    // omega == 0 is the documented identity: go through the same public
    // 1/r entry so the ω→0 gate is bit-identical, not just numerically close.
    if (!(omega > 0.0)) {
        rys_eri_block(A, B, C, D, out);
        return;
    }
    rys_eri_dispatch<true>(A, B, C, D, omega, out);
}

} // namespace native

namespace internal {
RysPair::RysPair(const native::ShellBlock& first,
                 const native::ShellBlock& second, double schwarz)
    : a(first), b(second) {
    if (a.l < b.l)
        native::prepare_pairs(b, a, products);
    else
        native::prepare_pairs(a, b, products);

    // Bound each Cartesian product by an s Gaussian of exponent g/2.
    // For r = |x-P| and L = la+lb, r^k exp(-g r²/2) <= (L/g)^(k/2)
    // for every k <= L. Expand the two triangle bounds about P. Discard
    // at most one roundoff unit of the pair's total Coulomb norm.
    const double budget =
        schwarz * std::numeric_limits<double>::epsilon() / products.size();
    std::erase_if(products, [&](const Primitive& p) {
        const double g = p.exponent;
        const double radius = std::sqrt((a.l + b.l) / g);
        double envelope = std::abs(p.coefficient);
        for (const auto* shell : {&a, &b}) {
            double r2 = 0.;
            for (int d = 0; d < 3; ++d) {
                const double dx = p.center[d] - shell->center[d];
                r2 += dx * dx;
            }
            for (int l = 0; l < shell->l; ++l)
                envelope *= std::sqrt(r2) + radius;
        }
        return envelope
                   * std::sqrt(4 * native::kTwoPi25 / (g * g * std::sqrt(g)))
               < budget;
    });
}

void RysPair::accumulate(const RysPair& ket, double* out, double omega) const {
    if (omega > 0.)
        return native::coulomb_block<true>(a, b, ket.a, ket.b, out,
                                           {&products, &ket.products}, omega);
    if (!(a.l | b.l | ket.a.l | ket.b.l))
        return native::eri_block(a, b, ket.a, ket.b, out);
    native::coulomb_block(a, b, ket.a, ket.b, out, {&products, &ket.products});
}

// Direct shell-response scheduling/digest transplanted from PySCF 2.15.1,
// grad/rhf.py get_j/get_k/grad_elec and lib/vhf/nr_direct.c
// CVHFshls_block_partition/CVHFnr_direct_drv. Apache-2.0,
// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
// Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
// Screening: PySCF 2.15.1 lib/vhf/hessian_screen.c, Apache-2.0,
// Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
// Geometry pairs/layouts follow libcint v6.2.0 optimizer.c (provenance above).
// No molecular dERI tensor or atomic-ownership assignment is formed.
struct ERIDerivatives::Impl {
    using Shell = native::ShellBlock;
    using Primitive = native::PrimitivePair;
    using Layout = native::DerivLayout;
    struct Pair {
        int a, b;
        double bound;
        std::vector<Primitive> primitives, reversed_primitives;
    };
    struct Scratch {
        std::vector<double> g, block, weights, response;
    };
    std::vector<std::vector<double>> alpha, coeff, transforms;
    std::vector<Shell> shells;
    std::vector<int> cs{0}, ws{0};
    std::vector<Pair> pairs;
    std::array<std::unique_ptr<Layout>, native::kDerivativeShapes> layouts;
    std::vector<Scratch> scratch;
    std::vector<double> pa, pb, result;
    std::vector<std::uint64_t> prefix;
    Statistics stats{};
    size_t max_block = 0, max_g = 0;
    static constexpr size_t batch_size = 32;

    Impl(const std::vector<Shell>& input, bool spherical) {
        if (input.empty())
            throw std::invalid_argument("ERIDerivatives: empty shells");
        alpha.reserve(input.size());
        coeff.reserve(input.size());
        shells.reserve(input.size());
        CartToSph table;
        for (const auto& sh : input) {
            if (sh.l < 0 || sh.l > kMaxLOrbital
                || sh.n_cart != (sh.l + 1) * (sh.l + 2) / 2 || sh.n_prim <= 0
                || !sh.alpha || !sh.coeff)
                throw std::invalid_argument(
                    "ERIDerivatives: requires contracted s/p/d/f/g shells");
            for (int d = 0; d < 3; ++d)
                if (!std::isfinite(sh.center[d]))
                    throw std::invalid_argument(
                        "ERIDerivatives: nonfinite center");
            for (int k = 0; k < sh.n_prim; ++k)
                if (!std::isfinite(sh.alpha[k]) || sh.alpha[k] <= 0.
                    || !std::isfinite(sh.coeff[k]))
                    throw std::invalid_argument(
                        "ERIDerivatives: invalid primitive");
            alpha.emplace_back(sh.alpha, sh.alpha + sh.n_prim);
            coeff.emplace_back(sh.coeff, sh.coeff + sh.n_prim);
            auto owned = sh;
            owned.alpha = alpha.back().data();
            owned.coeff = coeff.back().data();
            owned.ao_start = cs.back();
            shells.push_back(owned);
            cs.push_back(cs.back() + sh.n_cart);
            int n = spherical ? 2 * sh.l + 1 : sh.n_cart;
            ws.push_back(ws.back() + n);
            std::vector<double> t;
            for (int i = 0; i < sh.n_cart; ++i)
                for (int j = 0; j < n; ++j)
                    t.push_back(spherical ? table.matrix(sh.l)(i, j)
                                          : double(i == j));
            transforms.push_back(std::move(t));
        }
        const int ns = shells.size();
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b <= a; ++b) {
                // Canonicalize angular ordering, never deduplicate identities.
                const int i = shells[a].l < shells[b].l ? b : a,
                          j = i == a ? b : a;
                Pair pair{i, j, 0., {}, {}};
                native::prepare_pairs(shells[i], shells[j], pair.primitives);
                if (i != j && shells[i].l == shells[j].l)
                    native::prepare_pairs(shells[j], shells[i],
                                          pair.reversed_primitives);
                pairs.push_back(std::move(pair));
            }
        // A squared derivative bound raises both copies of a shell.
        // Keep the quartet if this would require h or ten roots (gg).
#pragma omp parallel for schedule(dynamic)
        for (size_t at = 0; at < pairs.size(); ++at) {
            auto& p = pairs[at];
            auto a = shells[std::max(p.a, p.b)], b = shells[std::min(p.a, p.b)];
            // Retain the existing unscreened ff contract as well.
            if (std::max(a.l, b.l) == kMaxL || (a.l == 3 && b.l == 3)
                || a.l + b.l + 2 > native::kRysMaxRoots) {
                p.bound = std::numeric_limits<double>::infinity();
                continue;
            }
            auto norm = [](Shell x, Shell y) {
                int n = x.n_cart * y.n_cart;
                std::vector<double> v(size_t(n) * n);
                native::rys_eri_erf_block(x, y, x, y, 0., v.data());
                double bound = 0.;
                for (int i = 0; i < n; ++i)
                    bound = std::max(bound, std::abs(v[size_t(i) * n + i]));
                return std::sqrt(bound);
            };
            double v = norm(a, b);
            for (int center = 0; center < 2; ++center) {
                auto x = center ? b : a, y = center ? a : b;
                std::vector<double> raised_coeff(x.n_prim);
                for (int k = 0; k < x.n_prim; ++k)
                    raised_coeff[k] = 2 * x.alpha[k] * x.coeff[k];
                auto raised = x;
                raised.l++;
                raised.n_cart = (raised.l + 1) * (raised.l + 2) / 2;
                raised.coeff = raised_coeff.data();
                double derivative = norm(raised, y);
                if (x.l) {
                    auto lowered = x;
                    lowered.l--;
                    lowered.n_cart = (lowered.l + 1) * (lowered.l + 2) / 2;
                    derivative += x.l * norm(lowered, y);
                }
                v = std::max(v, derivative);
            }
            p.bound = std::isfinite(v)
                          ? v * a.n_cart * b.n_cart * (1. + 1e-12)
                          : std::numeric_limits<double>::infinity();
        }
        pairs.erase(std::remove_if(pairs.begin(), pairs.end(),
                                   [](const Pair& p) { return p.bound == 0.; }),
                    pairs.end());
        std::stable_sort(
            pairs.begin(), pairs.end(),
            [](const Pair& a, const Pair& b) { return a.bound > b.bound; });
        // Generate only angular shapes present in the geometry, once. No
        // angular-index allocation or pair preparation in the direct loop.
        std::array<const Pair*, native::kPairKinds> shapes{};
        for (const auto& p : pairs)
            shapes[shells[p.a].l * native::kShellKinds + shells[p.b].l] = &p;
        for (const auto* ab : shapes)
            if (ab)
                for (const auto* cd : shapes)
                    if (cd)
                        for (int dc = 0; dc < 2; ++dc) {
                            const auto &a = shells[ab->a], &b = shells[ab->b],
                                       &c = shells[cd->a], &d = shells[cd->b];
                            if (dc == 1 && a.l == b.l)
                                continue;
                            auto layout =
                                std::make_unique<Layout>(a, b, c, d, dc);
                            max_block =
                                std::max(max_block, layout->ang_idx.size());
                            max_g =
                                std::max(max_g, size_t(layout->env.g_size) * 3);
                            layouts[native::derivative_shape(a, b, c, d, dc)] =
                                std::move(layout);
                        }
        const size_t nn = size_t(cs.back()) * cs.back();
        pa.resize(nn);
        pb.resize(nn);
        result.resize(15 * ns);
        prefix.resize(pairs.size() + 1);
        prepare_threads();
    }
    void prepare_threads() {
        scratch.resize(omp_get_max_threads());
        for (auto& w : scratch) {
            w.g.resize(max_g);
            w.block.resize(3 * max_block);
            w.weights.resize(6 * max_block);
            w.response.resize(result.size());
        }
    }
    const std::vector<double>& contract(const double* input_a,
                                        const double* input_b, double omega,
                                        double threshold) {
        if (!input_a || !input_b || !std::isfinite(omega) || omega < 0.
            || !std::isfinite(threshold) || threshold < 0.)
            throw std::invalid_argument(
                "ERIDerivatives: invalid density/operator/screening threshold");
        const int nc = cs.back(), ns = shells.size(), nw = ws.back();
        for (size_t i = 0; i < size_t(nw) * nw; ++i)
            if (!std::isfinite(input_a[i]) || !std::isfinite(input_b[i]))
                throw std::invalid_argument(
                    "ERIDerivatives: nonfinite density");
        // Refresh every input, including shared pointers, signed densities,
        // exact empty spins and changes made in place at a fixed address.
        double maximum = 0.;
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b) {
                int sa = ws[a + 1] - ws[a], sb = ws[b + 1] - ws[b];
                for (int i = 0; i < shells[a].n_cart; ++i)
                    for (int j = 0; j < shells[b].n_cart; ++j) {
                        double va = 0., vb = 0.;
                        for (int x = 0; x < sa; ++x)
                            for (int y = 0; y < sb; ++y) {
                                double t = transforms[a][i * sa + x]
                                           * transforms[b][j * sb + y];
                                size_t at = size_t(ws[a] + x) * nw + ws[b] + y;
                                va += t * input_a[at];
                                vb += t * input_b[at];
                            }
                        size_t at = size_t(cs[a] + i) * nc + cs[b] + j;
                        pa[at] = va;
                        pb[at] = vb;
                        maximum = std::max({maximum, std::abs(va), std::abs(vb),
                                            std::abs(va + vb)});
                    }
            }
        // Compacted bounded shell batches. Sorted bounds make the predicate
        // monotone; unsupported infinite bounds are always retained, even
        // for a zero density. No screened quartet is materialized or visited.
        prefix[0] = 0;
        stats = {};
        stats.significant_pairs = pairs.size();
        for (size_t left = 0; left < pairs.size(); ++left) {
            auto end = std::partition_point(
                pairs.begin(), pairs.end(), [&](const Pair& cd) {
                    double q = pairs[left].bound * cd.bound;
                    return !std::isfinite(q)
                           || !(q * maximum * maximum * 16. < threshold);
                });
            const size_t count = end - pairs.begin();
            prefix[left + 1] =
                prefix[left] + (count + batch_size - 1) / batch_size;
        }
        stats.batches = prefix.back();
        prepare_threads();
        std::fill(result.begin(), result.end(), 0.);
        for (auto& w : scratch)
            std::fill(w.response.begin(), w.response.end(), 0.);
        unsigned long long ordered = 0, primitives = 0;
#pragma omp parallel reduction(+ : ordered, primitives)
        {
            auto& w = scratch[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 8)
            for (std::uint64_t batch = 0; batch < prefix.back(); ++batch) {
                const size_t left =
                    std::upper_bound(prefix.begin(), prefix.end(), batch)
                    - prefix.begin() - 1;
                const auto& ab = pairs[left];
                const auto &A = shells[ab.a], &B = shells[ab.b];
                const size_t begin = (batch - prefix[left]) * batch_size;
                const size_t end = std::min(begin + batch_size, pairs.size());
                for (size_t right = begin; right < end; ++right) {
                    const auto& cd = pairs[right];
                    double bound = ab.bound * cd.bound;
                    if (std::isfinite(bound)
                        && bound * maximum * maximum * 16. < threshold)
                        break;
                    const auto &C = shells[cd.a], &D = shells[cd.b];
                    const size_t count =
                        size_t(A.n_cart) * B.n_cart * C.n_cart * D.n_cart;
                    const int orientations = ab.a == ab.b ? 1 : 2;
                    ordered += orientations;
                    primitives += 2 * orientations * ab.primitives.size()
                                  * cd.primitives.size();
                    // The real symmetric density products are invariant under
                    // bra swaps (ket symmetry is included here). Form once
                    // for both derivative centers and both Coulomb operators.
                    size_t t = 0;
                    for (int ia = 0; ia < A.n_cart; ++ia)
                        for (int ib = 0; ib < B.n_cart; ++ib)
                            for (int ic = 0; ic < C.n_cart; ++ic)
                                for (int id = 0; id < D.n_cart; ++id, ++t) {
                                    const int i = cs[ab.a] + ia,
                                              j = cs[ab.b] + ib,
                                              k = cs[cd.a] + ic,
                                              l = cs[cd.b] + id;
                                    double ja = pa[size_t(i) * nc + j]
                                                + pb[size_t(i) * nc + j],
                                           jb = pa[size_t(k) * nc + l]
                                                + pb[size_t(k) * nc + l];
                                    w.weights[t] =
                                        ja * jb * (cd.a == cd.b ? 1. : 2.);
                                    w.weights[count + t] =
                                        pa[size_t(i) * nc + k]
                                        * pa[size_t(j) * nc + l];
                                    w.weights[2 * count + t] =
                                        pb[size_t(i) * nc + k]
                                        * pb[size_t(j) * nc + l];
                                    if (cd.a != cd.b) {
                                        w.weights[count + t] +=
                                            pa[size_t(i) * nc + l]
                                            * pa[size_t(j) * nc + k];
                                        w.weights[2 * count + t] +=
                                            pb[size_t(i) * nc + l]
                                            * pb[size_t(j) * nc + k];
                                    }
                                }
                    // Equal-l pairs can exchange their centers without an
                    // angular canonicalization. Use the first-center nabla
                    // layout on the reversed geometry, as libcint int2e_ip1
                    // does: a j-side derivative would add unnecessary HRR.
                    const bool reverse_bra = orientations == 2 && A.l == B.l;
                    if (reverse_bra && A.n_cart > 1) {
                        const size_t ket_size = C.n_cart * D.n_cart;
                        for (int leg = 0; leg < 3; ++leg)
                            for (int ia = 0; ia < A.n_cart; ++ia)
                                for (int ib = 0; ib < B.n_cart; ++ib)
                                    std::copy_n(
                                        w.weights.data() + leg * count
                                            + (ia * B.n_cart + ib) * ket_size,
                                        ket_size,
                                        w.weights.data() + (leg + 3) * count
                                            + (ib * A.n_cart + ia) * ket_size);
                    }
                    for (int dc = 0; dc < orientations; ++dc)
                        for (int op = 0; op < 2; ++op) {
                            std::fill_n(w.block.data(), 3 * count, 0.);
                            const bool flip = dc == 1 && reverse_bra;
                            const auto &bra_a = flip ? B : A,
                                       &bra_b = flip ? A : B;
                            const int center = flip ? 0 : dc;
                            const auto* layout =
                                layouts[native::derivative_shape(bra_a, bra_b,
                                                                 C, D, center)]
                                    .get();
                            const auto& primitive_pairs =
                                flip ? ab.reversed_primitives : ab.primitives;
                            native::rys_eri_block_deriv_canonical(
                                bra_a, bra_b, C, D, center, op ? omega : 0.,
                                w.block.data(), *layout, primitive_pairs,
                                cd.primitives, w.g.data());
                            const int shell = dc ? ab.b : ab.a;
                            for (int leg = op ? 1 : 0; leg < 3; ++leg)
                                for (int ax = 0; ax < 3; ++ax) {
                                    double sum = 0.;
                                    const auto* values =
                                        w.block.data() + ax * count;
                                    const auto* weights =
                                        w.weights.data()
                                        + (leg + (flip && A.n_cart > 1 ? 3 : 0))
                                              * count;
                                    for (size_t t = 0; t < count; ++t)
                                        sum += values[t] * weights[t];
                                    w.response[((op ? leg + 2 : leg) * ns
                                                + shell)
                                                   * 3
                                               + ax] += 4. * sum;
                                }
                        }
                }
            }
        }
        // A fixed thread-order reduction. No translation projection.
        for (const auto& w : scratch)
            for (size_t i = 0; i < result.size(); ++i)
                result[i] += w.response[i];
        stats.ordered_quartets = ordered;
        stats.primitive_quartets = primitives;
        return result;
    }
    size_t bytes() const {
        size_t n = sizeof(*this) + shells.capacity() * sizeof(Shell)
                   + pairs.capacity() * sizeof(Pair)
                   + prefix.capacity() * sizeof(std::uint64_t);
        for (const auto* group : {&alpha, &coeff, &transforms}) {
            n += group->capacity() * sizeof(std::vector<double>);
            for (const auto& v : *group)
                n += v.capacity() * sizeof(double);
        }
        for (const auto* v : {&cs, &ws})
            n += v->capacity() * sizeof(int);
        for (const auto* v : {&pa, &pb, &result})
            n += v->capacity() * sizeof(double);
        for (const auto& p : pairs)
            n += (p.primitives.capacity() + p.reversed_primitives.capacity())
                 * sizeof(Primitive);
        for (const auto& p : layouts)
            if (p)
                n += sizeof(Layout)
                     + p->ang_idx.capacity() * sizeof(native::AngIdxDeriv);
        n += scratch.capacity() * sizeof(Scratch);
        for (const auto& w : scratch)
            for (const auto* v : {&w.g, &w.block, &w.weights, &w.response})
                n += v->capacity() * sizeof(double);
        return n;
    }
};
ERIDerivatives::ERIDerivatives(const std::vector<native::ShellBlock>& shells,
                               bool spherical)
    : impl_(std::make_unique<Impl>(shells, spherical)) {}
ERIDerivatives::~ERIDerivatives() = default;
void ERIDerivatives::reset_geometry(
    const std::vector<native::ShellBlock>& shells, bool spherical) {
    auto next = std::make_unique<Impl>(shells, spherical);
    impl_.swap(next);
}
const std::vector<double>& ERIDerivatives::contract(const double* a,
                                                    const double* b,
                                                    double omega,
                                                    double threshold) {
    return impl_->contract(a, b, omega, threshold);
}
int ERIDerivatives::n_ao() const { return impl_->ws.back(); }
size_t ERIDerivatives::workspace_bytes() const { return impl_->bytes(); }
ERIDerivatives::Statistics ERIDerivatives::statistics() const {
    return impl_->stats;
}
} // namespace internal

} // namespace scf
} // namespace cpu
} // namespace ATV
