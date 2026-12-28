/// @file src/cpu/gpw/internal/product_collint.cpp
/// @brief Orthorhombic product collocate/integrate (see product_collint.h).
///
/// Features:
///   - process-wide sphere-bounds cache (keyed by dh + discretized radius)
///   - lp_z-specialized inner contract
///   - SIMD on contiguous z-runs with 4-wide residual (AVX-512 hosts)
///   - integrate residual: short-segment scalar (skip batch zero+reduce),
///     zero-pol skip on reverse, Ltot triangular skip on rectangular monom walks,
///     cab shared-alpha from n≥4
///
/// Axis map onto ATV z-fast layout `g[(ix*ny+iy)*nz+iz]`:
///   Axis order: z is the fast axis, then y, then x.

#include "atomiverse/cpu/gpw/internal/product_collint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <xsimd/xsimd.hpp>

namespace ATV::cpu::gpw::internal
{
namespace
{

constexpr int kMaxL = 12;

// Grow-only thread_local scratch.
thread_local std::vector<double> g_buf;
thread_local std::vector<int> g_imap;
thread_local std::vector<double> g_I;
thread_local std::vector<double> g_powers;

inline void ensure_buf(std::size_t n)
{
    if (g_buf.size() < n)
        g_buf.resize(n);
}
inline void ensure_imap(std::size_t n)
{
    if (g_imap.size() < n)
        g_imap.resize(n);
}
inline void ensure_I(std::size_t n)
{
    if (g_I.size() < n)
        g_I.resize(n);
}

inline int imax(int a, int b) { return a > b ? a : b; }
inline int imin(int a, int b) { return a < b ? a : b; }
inline int modulo(int a, int n) { return ((a % n) + n) % n; }

// Safe size probe: make_sized_batch_t may be void on some arches.
template <typename T, bool Ok = !std::is_void_v<T>>
struct batch_width
{
    static constexpr int value = 0;
};
template <typename T>
struct batch_width<T, true>
{
    static constexpr int value = static_cast<int>(T::size);
};

// 4-wide residual is an AVX-512-only win (native width 8, residual width 4).
// On NEON/aarch64 make_sized_batch_t<double,4> is void — never name it outside
// an #if __AVX512F__ block (if constexpr alone is not enough: the type is
// non-dependent and some hosts still diagnose the discarded arm).
#ifdef __AVX512F__
using batch4_maybe_t = xsimd::make_sized_batch_t<double, 4>;
constexpr bool kHasBatch4 = batch_width<batch4_maybe_t>::value == 4;
constexpr int kNativeBatch = static_cast<int>(xsimd::batch<double>::size);
constexpr bool kUseBatch4Residual = kHasBatch4 && (kNativeBatch > 4);
#else
constexpr bool kUseBatch4Residual = false;
#endif

// Pascal triangle LUT for expand_axis (la,lb ≤ kMaxL).
inline int binom(int n, int k)
{
    static constexpr auto C = [] {
        std::array<std::array<int, kMaxL + 1>, kMaxL + 1> values{};
        for (int i = 0; i <= kMaxL; ++i)
        {
            values[i][0] = values[i][i] = 1;
            for (int j = 1; j < i; ++j)
                values[i][j] = values[i - 1][j - 1] + values[i - 1][j];
        }
        return values;
    }();
    if (k < 0 || k > n || n > kMaxL)
        return 0;
    return C[n][k];
}

inline int expand_axis(int la, int lb, double pc, double ra, double rb, double alpha[kMaxL + 1])
{
    const int lp = la + lb;
    for (int i = 0; i <= lp; ++i)
        alpha[i] = 0.0;
    const double da = pc - ra;
    const double db = pc - rb;
    double da_pow[kMaxL + 1];
    double db_pow[kMaxL + 1];
    da_pow[0] = 1.0;
    for (int i = 1; i <= la; ++i)
        da_pow[i] = da_pow[i - 1] * da;
    db_pow[0] = 1.0;
    for (int i = 1; i <= lb; ++i)
        db_pow[i] = db_pow[i - 1] * db;
    for (int k = 0; k <= la; ++k)
    {
        for (int m = 0; m <= lb; ++m)
            alpha[k + m] += static_cast<double>(binom(la, k) * binom(lb, m)) * da_pow[la - k] * db_pow[lb - m];
    }
    return lp;
}

inline double shape_radius(double mag, double p, int Ltot, double eps)
{
    if (!(mag > 0.0) || !(p > 0.0))
        return 0.0;
    const double lc = std::log(std::max(mag, 1e-300));
    const double leps = std::log(std::max(eps, 1e-300));
    double r2 = std::max(0.0, (lc - leps) / p);
    for (int it = 0; it < 4; ++it)
    {
        const double r = std::sqrt(std::max(r2, 1e-30));
        r2 = std::max(0.0, (lc + Ltot * std::log(r) - leps) / p);
    }
    return std::sqrt(std::max(r2, 0.0));
}

/// Shrink a mag-based radius using the assembled cartesian product
/// coefficients. After the cab expand, max|cxyz| is the true prefactor for r^L
/// exp(-p r²), while the density/geometry `mag` alone often oversizes the
/// sphere. Returns min(r_mag, r_cmax) — only ever shrinks, never enlarges.
inline double refine_radius(double r_mag, const double* cxyz, int n, double p, int Ltot, double eps)
{
    double cmax = 0.0;
    for (int i = 0; i < n; ++i)
        cmax = std::max(cmax, std::abs(cxyz[i]));
    const double r_c = shape_radius(cmax, p, Ltot, eps);
    return (r_c > 0.0) ? std::min(r_mag, r_c) : r_mag;
}

// ─── Sphere-bounds cache ─────────────────────────── One entry per grid
// spacing (di,dj,dk). Storage holds bounds for imr=1..max.
struct SphereEntry
{
    double di = 0;
    double dj = 0;
    double dk = 0;
    double drmin = 0;
    int max_imr = 0;
    std::vector<int> offsets; // size max_imr
    std::vector<int> storage;
};

struct SphereCache
{
    std::mutex mu;
    std::vector<SphereEntry> entries;
    int prev = -1;
};

SphereCache& sphere_cache()
{
    static SphereCache c;
    return c;
}

int single_sphere_bounds(double disr_radius, double di, double dj, double dk, int* bounds)
{
    const double di_inv = 1.0 / di;
    const double dj_inv = 1.0 / dj;
    const double dk_inv = 1.0 / dk;
    int ibound = 0;
    const int kgmin = static_cast<int>(std::ceil(-1e-8 - disr_radius * dk_inv));
    if (bounds)
        bounds[ibound] = kgmin;
    ++ibound;
    for (int kg = kgmin; kg <= 0; ++kg)
    {
        const int kd = (2 * kg - 1) / 2;
        const double kr = kd * dk;
        const double kremain = disr_radius * disr_radius - kr * kr;
        const int jgmin = static_cast<int>(std::ceil(-1e-8 - std::sqrt(std::max(0.0, kremain)) * dj_inv));
        if (bounds)
            bounds[ibound] = jgmin;
        ++ibound;
        for (int jg = jgmin; jg <= 0; ++jg)
        {
            const int jd = (2 * jg - 1) / 2;
            const double jr = jd * dj;
            const double jremain = kremain - jr * jr;
            const int igmin = static_cast<int>(std::ceil(-1e-8 - std::sqrt(std::max(0.0, jremain)) * di_inv));
            if (bounds)
                bounds[ibound] = igmin;
            ++ibound;
        }
    }
    return ibound;
}

void rebuild_sphere_entry(SphereEntry& e, int max_imr)
{
    e.max_imr = max_imr;
    e.offsets.assign(static_cast<std::size_t>(max_imr), 0);
    int total = 0;
    for (int imr = 1; imr <= max_imr; ++imr)
    {
        e.offsets[imr - 1] = total;
        const double rad = e.drmin * static_cast<double>(imr);
        total += single_sphere_bounds(rad, e.di, e.dj, e.dk, nullptr);
    }
    e.storage.resize(static_cast<std::size_t>(total));
    for (int imr = 1; imr <= max_imr; ++imr)
    {
        const double rad = e.drmin * static_cast<double>(imr);
        const int off = e.offsets[imr - 1];
        single_sphere_bounds(rad, e.di, e.dj, e.dk, e.storage.data() + off);
    }
}

/// Lookup discretized sphere bounds into thread_local buffer.
/// Hot path: per-thread (di,dj,dk) entry with per-imr vectors — no lock when
/// the imr was already copied for this spacing. Process cache still fills new
/// (di,dj,dk,imr) once under the mutex.
const int* sphere_bounds_lookup(double radius, double di, double dj, double dk, double* disr_radius_out)
{
    struct TlsSp
    {
        double di = -1;
        double dj = -1;
        double dk = -1;
        double drmin = 0;
        std::vector<std::vector<int>> by_imr; // index imr-1
    };
    thread_local TlsSp tls;

    const double drmin = std::min({di, dj, dk});
    const int imr = std::max(1, static_cast<int>(std::ceil(radius / drmin)));
    *disr_radius_out = drmin * static_cast<double>(imr);

    if (!(tls.di == di && tls.dj == dj && tls.dk == dk))
    {
        tls.di = di;
        tls.dj = dj;
        tls.dk = dk;
        tls.drmin = drmin;
        tls.by_imr.clear();
    }
    if (static_cast<int>(tls.by_imr.size()) >= imr && !tls.by_imr[imr - 1].empty())
    {
        return tls.by_imr[imr - 1].data();
    }

    SphereCache& cache = sphere_cache();
    std::scoped_lock lock(cache.mu);
    SphereEntry* ent = nullptr;
    if (cache.prev >= 0 && cache.prev < static_cast<int>(cache.entries.size()))
    {
        SphereEntry& e = cache.entries[static_cast<std::size_t>(cache.prev)];
        if (e.di == di && e.dj == dj && e.dk == dk)
            ent = &e;
    }
    if (!ent)
    {
        for (std::size_t i = 0; i < cache.entries.size(); ++i)
        {
            SphereEntry& e = cache.entries[i];
            if (e.di == di && e.dj == dj && e.dk == dk)
            {
                cache.prev = static_cast<int>(i);
                ent = &e;
                break;
            }
        }
    }
    if (!ent)
    {
        SphereEntry e;
        e.di = di;
        e.dj = dj;
        e.dk = dk;
        e.drmin = drmin;
        e.max_imr = 0;
        cache.entries.push_back(std::move(e));
        cache.prev = static_cast<int>(cache.entries.size() - 1);
        ent = &cache.entries.back();
    }
    if (ent->max_imr < imr)
        rebuild_sphere_entry(*ent, imr);
    // Copy all imrs up to ent->max_imr into TLS so later radii hit without lock.
    if (static_cast<int>(tls.by_imr.size()) < ent->max_imr)
        tls.by_imr.resize(static_cast<std::size_t>(ent->max_imr));
    for (int r = 1; r <= ent->max_imr; ++r)
    {
        auto& slot = tls.by_imr[r - 1];
        if (!slot.empty())
            continue;
        const int off = ent->offsets[r - 1];
        int n = 0;
        if (r < ent->max_imr)
        {
            n = ent->offsets[static_cast<std::size_t>(r)] - off;
        }
        else
        {
            n = static_cast<int>(ent->storage.size()) - off;
        }
        n = std::max(n, 1);
        slot.resize(static_cast<std::size_t>(n));
        std::memcpy(slot.data(), ent->storage.data() + off, static_cast<std::size_t>(n) * sizeof(int));
    }
    return tls.by_imr[imr - 1].data();
}

/// Largest powers of one product of a group, for each axis and in total.
struct AngularMax
{
    int axis[3] = {0, 0, 0};
    int total = 0;

    [[nodiscard]] bool supported() const { return std::max({axis[0], axis[1], axis[2]}) <= kMaxL; }
    /// Number of monomial coefficients (z runs fastest).
    [[nodiscard]] int coefficients() const { return (axis[0] + 1) * (axis[1] + 1) * (axis[2] + 1); }
    /// Offset of the coefficients of x^lx y^ly.
    [[nodiscard]] std::ptrdiff_t row(int lx, int ly) const
    {
        return static_cast<std::ptrdiff_t>(lx * (axis[1] + 1) + ly) * (axis[2] + 1);
    }
};

/// @param product Returns product i of the group.
template <class ProductAt>
AngularMax angular_max(ProductAt product, int n)
{
    AngularMax most;
    for (int i = 0; i < n; ++i)
    {
        const GridProduct& p = product(i);
        for (int d = 0; d < 3; ++d)
            most.axis[d] = std::max(most.axis[d], p.la[d] + p.lb[d]);
        most.total = std::max(most.total, p.la[0] + p.la[1] + p.la[2] + p.lb[0] + p.lb[1] + p.lb[2]);
    }
    return most;
}

/// Expansion of one product in powers of the distance from its center.
struct ProductAxes
{
    double x[kMaxL + 1];
    double y[kMaxL + 1];
    double z[kMaxL + 1];

    explicit ProductAxes(const GridProduct& p)
    {
        expand_axis(p.la[0], p.lb[0], p.pc[0], p.ra[0], p.rb[0], x);
        expand_axis(p.la[1], p.lb[1], p.pc[1], p.ra[1], p.rb[1], y);
        expand_axis(p.la[2], p.lb[2], p.pc[2], p.ra[2], p.rb[2], z);
    }
};

/// Smallest group for which one expansion table of all powers beats an
/// expansion per product.
constexpr int kTableGroupMin = 4;

/// The same expansions for all products of a group with one geometry.
struct AxisTables
{
    const double* axis[3] = {nullptr, nullptr, nullptr}; ///< Null without a table.
    int powers_a = 0;                                    ///< Powers of the first function.
    int stride = 0;                                      ///< Coefficients per pair of powers.

    [[nodiscard]] explicit operator bool() const { return axis[0] != nullptr; }
    [[nodiscard]] const double* row(int d, const GridProduct& p) const
    {
        return axis[d] + static_cast<std::ptrdiff_t>(p.lb[d] * powers_a + p.la[d]) * stride;
    }
};

/// Coefficients of (r - ra)^la (r - rb)^lb in powers of r - pc on one axis.
/// @param powers_a Number of powers la in a block of the table.
void expand_all_powers(int max_la, int max_lb, double drpa, double drpb, int powers_a, int stride, double* table)
{
    for (int lxa = 0; lxa <= max_la; ++lxa)
    {
        for (int lxb = 0; lxb <= max_lb; ++lxb)
        {
            double* row = table + static_cast<std::ptrdiff_t>(lxb * powers_a + lxa) * stride;
            double binomial_k_lxa = 1.0;
            double a = 1.0;
            for (int k = 0; k <= lxa; ++k)
            {
                double binomial_l_lxb = 1.0;
                double b = 1.0;
                for (int l = 0; l <= lxb; ++l)
                {
                    row[lxa - k + lxb - l] += binomial_k_lxa * binomial_l_lxb * a * b;
                    binomial_l_lxb *= static_cast<double>(lxb - l) / static_cast<double>(l + 1);
                    b *= drpb;
                }
                binomial_k_lxa *= static_cast<double>(lxa - k) / static_cast<double>(k + 1);
                a *= drpa;
            }
        }
    }
}

/// @return Tables that stay valid until the next call of this thread, or none
///         for a small group and for powers beyond the supported ones.
template <class ProductAt>
AxisTables axis_tables(ProductAt product, int n)
{
    if (n < kTableGroupMin)
        return {};
    int max_la[3] = {0, 0, 0};
    int max_lb[3] = {0, 0, 0};
    for (int i = 0; i < n; ++i)
    {
        const GridProduct& p = product(i);
        for (int d = 0; d < 3; ++d)
        {
            max_la[d] = imax(max_la[d], p.la[d]);
            max_lb[d] = imax(max_lb[d], p.lb[d]);
        }
    }
    const int mla = imax(imax(max_la[0], max_la[1]), max_la[2]);
    const int mlb = imax(imax(max_lb[0], max_lb[1]), max_lb[2]);
    if (mla + mlb > kMaxL)
        return {};
    AxisTables tables;
    tables.powers_a = mla + 1;
    tables.stride = mla + mlb + 1;
    const std::size_t block = static_cast<std::size_t>(mlb + 1) * tables.powers_a * tables.stride;
    if (g_powers.size() < 3 * block)
        g_powers.resize(3 * block);
    std::fill_n(g_powers.begin(), 3 * block, 0.0);
    const GridProduct& shared = product(0);
    for (int d = 0; d < 3; ++d)
    {
        double* table = g_powers.data() + d * block;
        expand_all_powers(max_la[d], max_lb[d], shared.pc[d] - shared.ra[d], shared.pc[d] - shared.rb[d],
                          tables.powers_a, tables.stride, table);
        tables.axis[d] = table;
    }
    return tables;
}

/// Add weight · x ⊗ y ⊗ z of one product to the monomial coefficients.
inline void add_product(const GridProduct& p, double weight, const double* ax, const double* ay, const double* az,
                        const AngularMax& most, double* cxyz)
{
    const int lz_max = p.la[2] + p.lb[2];
    for (int lx = 0; lx <= p.la[0] + p.lb[0]; ++lx)
    {
        if (ax[lx] == 0.0)
            continue;
        for (int ly = 0; ly <= p.la[1] + p.lb[1]; ++ly)
        {
            const double axy = weight * ax[lx] * ay[ly];
            if (axy == 0.0)
                continue;
            double* row = cxyz + most.row(lx, ly);
            for (int lz = 0; lz <= lz_max; ++lz)
                row[lz] += axy * az[lz];
        }
    }
}

/// Integral of one product from the integrals of the monomials.
inline double contract_product(const GridProduct& p, const double* ax, const double* ay, const double* az,
                               const AngularMax& most, const double* I)
{
    const int lz_max = p.la[2] + p.lb[2];
    double s = 0.0;
    for (int lx = 0; lx <= p.la[0] + p.lb[0]; ++lx)
    {
        if (ax[lx] == 0.0)
            continue;
        for (int ly = 0; ly <= p.la[1] + p.lb[1]; ++ly)
        {
            const double axy = ax[lx] * ay[ly];
            if (axy == 0.0)
                continue;
            const double* row = I + most.row(lx, ly);
            for (int lz = 0; lz <= lz_max; ++lz)
                s += row[lz] * axy * az[lz];
        }
    }
    return s;
}

// ─── lp_z-specialized cx → grid (collocate) ─────────────────────────────────
// Native batch (AVX-512 = 8 on this host) plus a 4-wide residual pass so short
// sphere segments (common when the cube wraps) still vectorize, without arch
// intrinsics.
template <typename Batch, int LpZ>
inline void collocate_cx_vec_pass(int& i, int istop, int cmax, int pol_len, const double* pol_i, const double* cx,
                                  int cube2grid, long base0, long base1, long base2, long base3, double* grid_io)
{
    constexpr int Wd = static_cast<int>(Batch::size);
    for (; i + Wd - 1 <= istop; i += Wd)
    {
        const int ig = i + cube2grid;
        Batch r0(0.0);
        Batch r1(0.0);
        Batch r2(0.0);
        Batch r3(0.0);
#pragma GCC unroll 10
        for (int lz = 0; lz <= LpZ; ++lz)
        {
            const Batch p = Batch::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
            r0 = xsimd::fma(p, Batch(cx[lz * 4 + 0]), r0);
            r1 = xsimd::fma(p, Batch(cx[lz * 4 + 1]), r1);
            r2 = xsimd::fma(p, Batch(cx[lz * 4 + 2]), r2);
            r3 = xsimd::fma(p, Batch(cx[lz * 4 + 3]), r3);
        }
        (Batch::load_unaligned(grid_io + base0 + ig) + r0).store_unaligned(grid_io + base0 + ig);
        (Batch::load_unaligned(grid_io + base1 + ig) + r1).store_unaligned(grid_io + base1 + ig);
        (Batch::load_unaligned(grid_io + base2 + ig) + r2).store_unaligned(grid_io + base2 + ig);
        (Batch::load_unaligned(grid_io + base3 + ig) + r3).store_unaligned(grid_io + base3 + ig);
    }
}

template <bool Enable, int LpZ>
inline void collocate_cx_4wide_run(int& i, int istop, int cmax, int pol_len, const double* pol_i, const double* cx,
                                   int cube2grid, long base0, long base1, long base2, long base3, double* grid_io)
{
#ifdef __AVX512F__
    if constexpr (Enable)
    {
        using batch4_t = xsimd::make_sized_batch_t<double, 4>;
        collocate_cx_vec_pass<batch4_t, LpZ>(i, istop, cmax, pol_len, pol_i, cx, cube2grid, base0, base1, base2, base3,
                                             grid_io);
    }
#else
    (void)i;
    (void)istop;
    (void)cmax;
    (void)pol_len;
    (void)pol_i;
    (void)cx;
    (void)cube2grid;
    (void)base0;
    (void)base1;
    (void)base2;
    (void)base3;
    (void)grid_io;
#endif
}

template <int LpZ>
inline void collocate_cx_to_grid_lp(int lb, int ub, int cmax, int pol_len, const double* pol_i, const double* cx,
                                    const int* map0, const int* sec0, long base0, long base1, long base2, long base3,
                                    double* grid_io)
{
    using batch_t = xsimd::batch<double>;
    for (int istart = lb; istart <= ub;)
    {
        const int istop = imin(ub, istart + sec0[istart + cmax]);
        const int cube2grid = map0[istart + cmax] - istart;
        int i = istart;
        collocate_cx_vec_pass<batch_t, LpZ>(i, istop, cmax, pol_len, pol_i, cx, cube2grid, base0, base1, base2, base3,
                                            grid_io);
        collocate_cx_4wide_run<kUseBatch4Residual, LpZ>(i, istop, cmax, pol_len, pol_i, cx, cube2grid, base0, base1,
                                                        base2, base3, grid_io);
        for (; i <= istop; ++i)
        {
            const int ig = i + cube2grid;
            double reg0 = 0.0;
            double reg1 = 0.0;
            double reg2 = 0.0;
            double reg3 = 0.0;
#pragma GCC unroll 10
            for (int lz = 0; lz <= LpZ; ++lz)
            {
                const double p = pol_i[lz * pol_len + (i + cmax)];
                reg0 += cx[lz * 4 + 0] * p;
                reg1 += cx[lz * 4 + 1] * p;
                reg2 += cx[lz * 4 + 2] * p;
                reg3 += cx[lz * 4 + 3] * p;
            }
            grid_io[base0 + ig] += reg0;
            grid_io[base1 + ig] += reg1;
            grid_io[base2 + ig] += reg2;
            grid_io[base3 + ig] += reg3;
        }
        istart = istop + 1;
    }
}

template <bool Enable>
inline void collocate_cx_4wide_dyn_run(int& i, int istop, int lp_z, int cmax, int pol_len, const double* pol_i,
                                       const double* cx, int cube2grid, long base0, long base1, long base2, long base3,
                                       double* grid_io)
{
#ifdef __AVX512F__
    if constexpr (Enable)
    {
        using batch4_t = xsimd::make_sized_batch_t<double, 4>;
        for (; i + 3 <= istop; i += 4)
        {
            const int ig = i + cube2grid;
            batch4_t r0(0.0);
            batch4_t r1(0.0);
            batch4_t r2(0.0);
            batch4_t r3(0.0);
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                const batch4_t p =
                    batch4_t::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
                r0 = xsimd::fma(p, batch4_t(cx[lz * 4 + 0]), r0);
                r1 = xsimd::fma(p, batch4_t(cx[lz * 4 + 1]), r1);
                r2 = xsimd::fma(p, batch4_t(cx[lz * 4 + 2]), r2);
                r3 = xsimd::fma(p, batch4_t(cx[lz * 4 + 3]), r3);
            }
            (batch4_t::load_unaligned(grid_io + base0 + ig) + r0).store_unaligned(grid_io + base0 + ig);
            (batch4_t::load_unaligned(grid_io + base1 + ig) + r1).store_unaligned(grid_io + base1 + ig);
            (batch4_t::load_unaligned(grid_io + base2 + ig) + r2).store_unaligned(grid_io + base2 + ig);
            (batch4_t::load_unaligned(grid_io + base3 + ig) + r3).store_unaligned(grid_io + base3 + ig);
        }
    }
#else
    (void)i;
    (void)istop;
    (void)lp_z;
    (void)cmax;
    (void)pol_len;
    (void)pol_i;
    (void)cx;
    (void)cube2grid;
    (void)base0;
    (void)base1;
    (void)base2;
    (void)base3;
    (void)grid_io;
#endif
}

inline void collocate_cx_to_grid_dyn(int lp_z, int lb, int ub, int cmax, int pol_len, const double* pol_i,
                                     const double* cx, const int* map0, const int* sec0, long base0, long base1,
                                     long base2, long base3, double* grid_io)
{
    using batch_t = xsimd::batch<double>;
    constexpr int Wd = static_cast<int>(batch_t::size);
    for (int istart = lb; istart <= ub;)
    {
        const int istop = imin(ub, istart + sec0[istart + cmax]);
        const int cube2grid = map0[istart + cmax] - istart;
        int i = istart;
        for (; i + Wd - 1 <= istop; i += Wd)
        {
            const int ig = i + cube2grid;
            batch_t r0(0.0);
            batch_t r1(0.0);
            batch_t r2(0.0);
            batch_t r3(0.0);
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                const batch_t p =
                    batch_t::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
                r0 = xsimd::fma(p, batch_t(cx[lz * 4 + 0]), r0);
                r1 = xsimd::fma(p, batch_t(cx[lz * 4 + 1]), r1);
                r2 = xsimd::fma(p, batch_t(cx[lz * 4 + 2]), r2);
                r3 = xsimd::fma(p, batch_t(cx[lz * 4 + 3]), r3);
            }
            (batch_t::load_unaligned(grid_io + base0 + ig) + r0).store_unaligned(grid_io + base0 + ig);
            (batch_t::load_unaligned(grid_io + base1 + ig) + r1).store_unaligned(grid_io + base1 + ig);
            (batch_t::load_unaligned(grid_io + base2 + ig) + r2).store_unaligned(grid_io + base2 + ig);
            (batch_t::load_unaligned(grid_io + base3 + ig) + r3).store_unaligned(grid_io + base3 + ig);
        }
        collocate_cx_4wide_dyn_run<kUseBatch4Residual>(i, istop, lp_z, cmax, pol_len, pol_i, cx, cube2grid, base0,
                                                       base1, base2, base3, grid_io);
        for (; i <= istop; ++i)
        {
            const int ig = i + cube2grid;
            double reg0 = 0.0;
            double reg1 = 0.0;
            double reg2 = 0.0;
            double reg3 = 0.0;
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                const double p = pol_i[lz * pol_len + (i + cmax)];
                reg0 += cx[lz * 4 + 0] * p;
                reg1 += cx[lz * 4 + 1] * p;
                reg2 += cx[lz * 4 + 2] * p;
                reg3 += cx[lz * 4 + 3] * p;
            }
            grid_io[base0 + ig] += reg0;
            grid_io[base1 + ig] += reg1;
            grid_io[base2 + ig] += reg2;
            grid_io[base3 + ig] += reg3;
        }
        istart = istop + 1;
    }
}

inline void dispatch_collocate_cx(int lp_z, int lb, int ub, int cmax, int pol_len, const double* pol_i,
                                  const double* cx, const int* map0, const int* sec0, long base0, long base1,
                                  long base2, long base3, double* grid_io)
{
    switch (lp_z)
    {
    case 0:
        collocate_cx_to_grid_lp<0>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 1:
        collocate_cx_to_grid_lp<1>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 2:
        collocate_cx_to_grid_lp<2>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 3:
        collocate_cx_to_grid_lp<3>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 4:
        collocate_cx_to_grid_lp<4>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 5:
        collocate_cx_to_grid_lp<5>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 6:
        collocate_cx_to_grid_lp<6>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 7:
        collocate_cx_to_grid_lp<7>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 8:
        collocate_cx_to_grid_lp<8>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 9:
        collocate_cx_to_grid_lp<9>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    default:
        collocate_cx_to_grid_dyn(lp_z, lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3,
                                 grid_io);
        break;
    }
}

// ─── lp_z-specialized grid → cx (integrate): SIMD lane accumulate, one
// horizontal reduce per (lz, segment) instead of per vector chunk.
template <typename Batch, int LpZ>
inline void integrate_cx_vec_pass(int& i, int istop, int cmax, int pol_len, const double* pol_i, Batch* a0, Batch* a1,
                                  Batch* a2, Batch* a3, int cube2grid, long base0, long base1, long base2, long base3,
                                  const double* grid_io)
{
    constexpr int Wd = static_cast<int>(Batch::size);
    for (; i + Wd - 1 <= istop; i += Wd)
    {
        const int ig = i + cube2grid;
        const Batch v0 = Batch::load_unaligned(grid_io + base0 + ig);
        const Batch v1 = Batch::load_unaligned(grid_io + base1 + ig);
        const Batch v2 = Batch::load_unaligned(grid_io + base2 + ig);
        const Batch v3 = Batch::load_unaligned(grid_io + base3 + ig);
#pragma GCC unroll 10
        for (int lz = 0; lz <= LpZ; ++lz)
        {
            const Batch p = Batch::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
            a0[lz] = xsimd::fma(v0, p, a0[lz]);
            a1[lz] = xsimd::fma(v1, p, a1[lz]);
            a2[lz] = xsimd::fma(v2, p, a2[lz]);
            a3[lz] = xsimd::fma(v3, p, a3[lz]);
        }
    }
}

template <bool Enable, int LpZ>
inline void integrate_cx_4wide_run(int& i, int istop, int cmax, int pol_len, const double* pol_i, double* cx,
                                   int cube2grid, long base0, long base1, long base2, long base3, const double* grid_io)
{
#ifdef __AVX512F__
    if constexpr (Enable)
    {
        using batch4_t = xsimd::make_sized_batch_t<double, 4>;
        batch4_t b0[LpZ + 1];
        batch4_t b1[LpZ + 1];
        batch4_t b2[LpZ + 1];
        batch4_t b3[LpZ + 1];
#pragma GCC unroll 10
        for (int lz = 0; lz <= LpZ; ++lz)
        {
            b0[lz] = batch4_t(0.0);
            b1[lz] = batch4_t(0.0);
            b2[lz] = batch4_t(0.0);
            b3[lz] = batch4_t(0.0);
        }
        integrate_cx_vec_pass<batch4_t, LpZ>(i, istop, cmax, pol_len, pol_i, b0, b1, b2, b3, cube2grid, base0, base1,
                                             base2, base3, grid_io);
#pragma GCC unroll 10
        for (int lz = 0; lz <= LpZ; ++lz)
        {
            cx[lz * 4 + 0] += xsimd::reduce_add(b0[lz]);
            cx[lz * 4 + 1] += xsimd::reduce_add(b1[lz]);
            cx[lz * 4 + 2] += xsimd::reduce_add(b2[lz]);
            cx[lz * 4 + 3] += xsimd::reduce_add(b3[lz]);
        }
    }
#else
    (void)i;
    (void)istop;
    (void)cmax;
    (void)pol_len;
    (void)pol_i;
    (void)cx;
    (void)cube2grid;
    (void)base0;
    (void)base1;
    (void)base2;
    (void)base3;
    (void)grid_io;
#endif
}

template <int LpZ>
inline void integrate_cx_scalar_run(int& i, int istop, int cmax, int pol_len, const double* pol_i, double* cx,
                                    int cube2grid, long base0, long base1, long base2, long base3,
                                    const double* grid_io)
{
    for (; i <= istop; ++i)
    {
        const int ig = i + cube2grid;
        const double v0 = grid_io[base0 + ig];
        const double v1 = grid_io[base1 + ig];
        const double v2 = grid_io[base2 + ig];
        const double v3 = grid_io[base3 + ig];
#pragma GCC unroll 10
        for (int lz = 0; lz <= LpZ; ++lz)
        {
            const double p = pol_i[lz * pol_len + (i + cmax)];
            cx[lz * 4 + 0] += v0 * p;
            cx[lz * 4 + 1] += v1 * p;
            cx[lz * 4 + 2] += v2 * p;
            cx[lz * 4 + 3] += v3 * p;
        }
    }
}

// Integrate prefers width-4 accumulate. On AVX-512 the native width-8 path
// needs 4*(LpZ+1) ZMMs — spills for LpZ≳3 and loses to 4-wide with half the
// live vectors + shorter segments still vectorized.
template <int LpZ>
inline void integrate_cx_from_grid_lp(int lb, int ub, int cmax, int pol_len, const double* pol_i, double* cx,
                                      const int* map0, const int* sec0, long base0, long base1, long base2, long base3,
                                      const double* grid_io)
{
#ifdef __AVX512F__
    // Width-4 primary on AVX-512 hosts (kUseBatch4Residual implies batch4 ok).
    constexpr int Wd = 4;
#else
    using batch_t = xsimd::batch<double>;
    constexpr int Wd = static_cast<int>(batch_t::size);
#endif
    for (int istart = lb; istart <= ub;)
    {
        const int istop = imin(ub, istart + sec0[istart + cmax]);
        const int cube2grid = map0[istart + cmax] - istart;
        int i = istart;
        const int len = istop - istart + 1;
        // Short sphere segments: scalar only (no batch zero+reduce).
        if (len < Wd)
        {
            integrate_cx_scalar_run<LpZ>(i, istop, cmax, pol_len, pol_i, cx, cube2grid, base0, base1, base2, base3,
                                         grid_io);
            istart = istop + 1;
            continue;
        }
#ifdef __AVX512F__
        // Always-on 4-wide segment accumulate (not residual-only).
        {
            using batch4_t = xsimd::make_sized_batch_t<double, 4>;
            batch4_t a0[LpZ + 1];
            batch4_t a1[LpZ + 1];
            batch4_t a2[LpZ + 1];
            batch4_t a3[LpZ + 1];
#pragma GCC unroll 10
            for (int lz = 0; lz <= LpZ; ++lz)
            {
                a0[lz] = batch4_t(0.0);
                a1[lz] = batch4_t(0.0);
                a2[lz] = batch4_t(0.0);
                a3[lz] = batch4_t(0.0);
            }
            integrate_cx_vec_pass<batch4_t, LpZ>(i, istop, cmax, pol_len, pol_i, a0, a1, a2, a3, cube2grid, base0,
                                                 base1, base2, base3, grid_io);
#pragma GCC unroll 10
            for (int lz = 0; lz <= LpZ; ++lz)
            {
                cx[lz * 4 + 0] += xsimd::reduce_add(a0[lz]);
                cx[lz * 4 + 1] += xsimd::reduce_add(a1[lz]);
                cx[lz * 4 + 2] += xsimd::reduce_add(a2[lz]);
                cx[lz * 4 + 3] += xsimd::reduce_add(a3[lz]);
            }
        }
#else
        {
            using batch_t = xsimd::batch<double>;
            batch_t a0[LpZ + 1];
            batch_t a1[LpZ + 1];
            batch_t a2[LpZ + 1];
            batch_t a3[LpZ + 1];
#pragma GCC unroll 10
            for (int lz = 0; lz <= LpZ; ++lz)
            {
                a0[lz] = batch_t(0.0);
                a1[lz] = batch_t(0.0);
                a2[lz] = batch_t(0.0);
                a3[lz] = batch_t(0.0);
            }
            integrate_cx_vec_pass<batch_t, LpZ>(i, istop, cmax, pol_len, pol_i, a0, a1, a2, a3, cube2grid, base0, base1,
                                                base2, base3, grid_io);
#pragma GCC unroll 10
            for (int lz = 0; lz <= LpZ; ++lz)
            {
                cx[lz * 4 + 0] += xsimd::reduce_add(a0[lz]);
                cx[lz * 4 + 1] += xsimd::reduce_add(a1[lz]);
                cx[lz * 4 + 2] += xsimd::reduce_add(a2[lz]);
                cx[lz * 4 + 3] += xsimd::reduce_add(a3[lz]);
            }
        }
#endif
        integrate_cx_scalar_run<LpZ>(i, istop, cmax, pol_len, pol_i, cx, cube2grid, base0, base1, base2, base3,
                                     grid_io);
        istart = istop + 1;
    }
}

template <bool Enable>
inline void integrate_cx_4wide_dyn_run(int& i, int istop, int lp_z, int cmax, int pol_len, const double* pol_i,
                                       double* cx, int cube2grid, long base0, long base1, long base2, long base3,
                                       const double* grid_io)
{
#ifdef __AVX512F__
    if constexpr (Enable)
    {
        using batch4_t = xsimd::make_sized_batch_t<double, 4>;
        constexpr int kDynMax = 24;
        batch4_t b0[kDynMax + 1];
        batch4_t b1[kDynMax + 1];
        batch4_t b2[kDynMax + 1];
        batch4_t b3[kDynMax + 1];
        for (int lz = 0; lz <= lp_z; ++lz)
        {
            b0[lz] = batch4_t(0.0);
            b1[lz] = batch4_t(0.0);
            b2[lz] = batch4_t(0.0);
            b3[lz] = batch4_t(0.0);
        }
        for (; i + 3 <= istop; i += 4)
        {
            const int ig = i + cube2grid;
            const batch4_t v0 = batch4_t::load_unaligned(grid_io + base0 + ig);
            const batch4_t v1 = batch4_t::load_unaligned(grid_io + base1 + ig);
            const batch4_t v2 = batch4_t::load_unaligned(grid_io + base2 + ig);
            const batch4_t v3 = batch4_t::load_unaligned(grid_io + base3 + ig);
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                const batch4_t p =
                    batch4_t::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
                b0[lz] = xsimd::fma(v0, p, b0[lz]);
                b1[lz] = xsimd::fma(v1, p, b1[lz]);
                b2[lz] = xsimd::fma(v2, p, b2[lz]);
                b3[lz] = xsimd::fma(v3, p, b3[lz]);
            }
        }
        for (int lz = 0; lz <= lp_z; ++lz)
        {
            cx[lz * 4 + 0] += xsimd::reduce_add(b0[lz]);
            cx[lz * 4 + 1] += xsimd::reduce_add(b1[lz]);
            cx[lz * 4 + 2] += xsimd::reduce_add(b2[lz]);
            cx[lz * 4 + 3] += xsimd::reduce_add(b3[lz]);
        }
    }
#else
    (void)i;
    (void)istop;
    (void)lp_z;
    (void)cmax;
    (void)pol_len;
    (void)pol_i;
    (void)cx;
    (void)cube2grid;
    (void)base0;
    (void)base1;
    (void)base2;
    (void)base3;
    (void)grid_io;
#endif
}

inline void integrate_cx_from_grid_dyn(int lp_z, int lb, int ub, int cmax, int pol_len, const double* pol_i, double* cx,
                                       const int* map0, const int* sec0, long base0, long base1, long base2, long base3,
                                       const double* grid_io)
{
    using batch_t = xsimd::batch<double>;
    constexpr int Wd = static_cast<int>(batch_t::size);
    // Segment-level accumulators (same shape as lp-specialized path).
    constexpr int kDynMax = 24;
    for (int istart = lb; istart <= ub;)
    {
        const int istop = imin(ub, istart + sec0[istart + cmax]);
        const int cube2grid = map0[istart + cmax] - istart;
        int i = istart;
        const int len = istop - istart + 1;
        if (len < Wd)
        {
            // Short segment: 4-wide residual (AVX-512) + scalar, no batch zero.
            if (lp_z <= kDynMax)
            {
                integrate_cx_4wide_dyn_run<kUseBatch4Residual>(i, istop, lp_z, cmax, pol_len, pol_i, cx, cube2grid,
                                                               base0, base1, base2, base3, grid_io);
            }
            for (; i <= istop; ++i)
            {
                const int ig = i + cube2grid;
                const double v0 = grid_io[base0 + ig];
                const double v1 = grid_io[base1 + ig];
                const double v2 = grid_io[base2 + ig];
                const double v3 = grid_io[base3 + ig];
                for (int lz = 0; lz <= lp_z; ++lz)
                {
                    const double p = pol_i[lz * pol_len + (i + cmax)];
                    cx[lz * 4 + 0] += v0 * p;
                    cx[lz * 4 + 1] += v1 * p;
                    cx[lz * 4 + 2] += v2 * p;
                    cx[lz * 4 + 3] += v3 * p;
                }
            }
            istart = istop + 1;
            continue;
        }
        if (lp_z <= kDynMax)
        {
            batch_t a0[kDynMax + 1];
            batch_t a1[kDynMax + 1];
            batch_t a2[kDynMax + 1];
            batch_t a3[kDynMax + 1];
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                a0[lz] = batch_t(0.0);
                a1[lz] = batch_t(0.0);
                a2[lz] = batch_t(0.0);
                a3[lz] = batch_t(0.0);
            }
            for (; i + Wd - 1 <= istop; i += Wd)
            {
                const int ig = i + cube2grid;
                const batch_t v0 = batch_t::load_unaligned(grid_io + base0 + ig);
                const batch_t v1 = batch_t::load_unaligned(grid_io + base1 + ig);
                const batch_t v2 = batch_t::load_unaligned(grid_io + base2 + ig);
                const batch_t v3 = batch_t::load_unaligned(grid_io + base3 + ig);
                for (int lz = 0; lz <= lp_z; ++lz)
                {
                    const batch_t p =
                        batch_t::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
                    a0[lz] = xsimd::fma(v0, p, a0[lz]);
                    a1[lz] = xsimd::fma(v1, p, a1[lz]);
                    a2[lz] = xsimd::fma(v2, p, a2[lz]);
                    a3[lz] = xsimd::fma(v3, p, a3[lz]);
                }
            }
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                cx[lz * 4 + 0] += xsimd::reduce_add(a0[lz]);
                cx[lz * 4 + 1] += xsimd::reduce_add(a1[lz]);
                cx[lz * 4 + 2] += xsimd::reduce_add(a2[lz]);
                cx[lz * 4 + 3] += xsimd::reduce_add(a3[lz]);
            }
            integrate_cx_4wide_dyn_run<kUseBatch4Residual>(i, istop, lp_z, cmax, pol_len, pol_i, cx, cube2grid, base0,
                                                           base1, base2, base3, grid_io);
        }
        else
        {
            for (; i + Wd - 1 <= istop; i += Wd)
            {
                const int ig = i + cube2grid;
                const batch_t v0 = batch_t::load_unaligned(grid_io + base0 + ig);
                const batch_t v1 = batch_t::load_unaligned(grid_io + base1 + ig);
                const batch_t v2 = batch_t::load_unaligned(grid_io + base2 + ig);
                const batch_t v3 = batch_t::load_unaligned(grid_io + base3 + ig);
                for (int lz = 0; lz <= lp_z; ++lz)
                {
                    const batch_t p =
                        batch_t::load_unaligned(pol_i + static_cast<std::ptrdiff_t>(lz) * pol_len + (i + cmax));
                    cx[lz * 4 + 0] += xsimd::reduce_add(v0 * p);
                    cx[lz * 4 + 1] += xsimd::reduce_add(v1 * p);
                    cx[lz * 4 + 2] += xsimd::reduce_add(v2 * p);
                    cx[lz * 4 + 3] += xsimd::reduce_add(v3 * p);
                }
            }
        }
        for (; i <= istop; ++i)
        {
            const int ig = i + cube2grid;
            const double v0 = grid_io[base0 + ig];
            const double v1 = grid_io[base1 + ig];
            const double v2 = grid_io[base2 + ig];
            const double v3 = grid_io[base3 + ig];
            for (int lz = 0; lz <= lp_z; ++lz)
            {
                const double p = pol_i[lz * pol_len + (i + cmax)];
                cx[lz * 4 + 0] += v0 * p;
                cx[lz * 4 + 1] += v1 * p;
                cx[lz * 4 + 2] += v2 * p;
                cx[lz * 4 + 3] += v3 * p;
            }
        }
        istart = istop + 1;
    }
}

inline void dispatch_integrate_cx(int lp_z, int lb, int ub, int cmax, int pol_len, const double* pol_i, double* cx,
                                  const int* map0, const int* sec0, long base0, long base1, long base2, long base3,
                                  const double* grid_io)
{
    switch (lp_z)
    {
    case 0:
        integrate_cx_from_grid_lp<0>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 1:
        integrate_cx_from_grid_lp<1>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 2:
        integrate_cx_from_grid_lp<2>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 3:
        integrate_cx_from_grid_lp<3>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 4:
        integrate_cx_from_grid_lp<4>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 5:
        integrate_cx_from_grid_lp<5>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 6:
        integrate_cx_from_grid_lp<6>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 7:
        integrate_cx_from_grid_lp<7>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 8:
        integrate_cx_from_grid_lp<8>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    case 9:
        integrate_cx_from_grid_lp<9>(lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3, grid_io);
        break;
    default:
        integrate_cx_from_grid_dyn(lp_z, lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2, base3,
                                   grid_io);
        break;
    }
}

/// Values (r - r0)^l exp(-zetp (r - r0)²) of one axis on both sides of the
/// product center, from recurrences.
/// @param dri Grid step.
/// @param ro Offset of the center from its grid point.
/// @param lowest First step; the last one is 1 - lowest.
void fill_axis_polynomials(double zetp, double dri, double ro, int lp, int lowest, int cmax, int pol_len, double* pol)
{
    const double t_exp_1 = std::exp(-zetp * dri * dri);
    const double t_exp_2 = t_exp_1 * t_exp_1;
    double t_exp_min_1 = std::exp(-zetp * (dri - ro) * (dri - ro));
    double t_exp_min_2 = std::exp(-2.0 * zetp * (dri - ro) * (-dri));
    for (int ig = 0; ig >= lowest; --ig)
    {
        const double rpg = static_cast<double>(ig) * dri - ro;
        t_exp_min_1 *= t_exp_min_2 * t_exp_1;
        t_exp_min_2 *= t_exp_2;
        double pg = t_exp_min_1;
        for (int l = 0; l <= lp; ++l)
        {
            pol[l * pol_len + (ig + cmax)] = pg;
            pg *= rpg;
        }
    }
    double t_exp_plus_1 = std::exp(-zetp * (-ro) * (-ro));
    double t_exp_plus_2 = std::exp(-2.0 * zetp * (-ro) * dri);
    for (int ig = 0; ig >= lowest; --ig)
    {
        const double rpg = static_cast<double>(1 - ig) * dri - ro;
        t_exp_plus_1 *= t_exp_plus_2 * t_exp_1;
        t_exp_plus_2 *= t_exp_2;
        double pg = t_exp_plus_1;
        for (int l = 0; l <= lp; ++l)
        {
            pol[l * pol_len + ((1 - ig) + cmax)] = pg;
            pg *= rpg;
        }
    }
}

/// Grid index of each step along one axis, and how many steps follow it
/// without a jump.
void fill_axis_indices(int center, int n, bool periodic, int cmax, int* map, int* sec)
{
    for (int k = -cmax; k <= cmax; ++k)
        map[k + cmax] = periodic ? modulo(center + k, n) : center + k;
    const int last = 2 * cmax;
    sec[last] = 0;
    for (int kg = last - 1; kg >= 0; --kg)
        sec[kg] = map[kg] == map[kg + 1] - 1 ? sec[kg + 1] + 1 : 0;
}

template <bool Collocate>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): hot walk over the sphere; its sums share the buffers
void ortho_cxyz_to_grid(const UniformGrid& grid, bool periodic, const double pc[3], double zetp, double radius,
                        const AngularMax& most, double* cxyz, double* grid_io)
{
    const double di = grid.L[2] / static_cast<double>(grid.n[2]);
    const double dj = grid.L[1] / static_cast<double>(grid.n[1]);
    const double dk = grid.L[0] / static_cast<double>(grid.n[0]);
    if (!(radius > 0.0) || 2.0 * radius < std::max({di, dj, dk}))
        return;

    const double rp[3] = {pc[2] - grid.origin[2], pc[1] - grid.origin[1], pc[0] - grid.origin[0]};
    int cubecenter[3];
    cubecenter[0] = static_cast<int>(std::floor(rp[0] / di));
    cubecenter[1] = static_cast<int>(std::floor(rp[1] / dj));
    cubecenter[2] = static_cast<int>(std::floor(rp[2] / dk));
    const double roffset[3] = {rp[0] - cubecenter[0] * di, rp[1] - cubecenter[1] * dj, rp[2] - cubecenter[2] * dk};
    const double dr[3] = {di, dj, dk};

    double disr_radius = 0.0;
    const int* sphere = sphere_bounds_lookup(radius, di, dj, dk, &disr_radius);

    int lb_cube[3];
    int ub_cube[3];
    lb_cube[0] = static_cast<int>(std::ceil(-1e-8 - disr_radius / di));
    lb_cube[1] = static_cast<int>(std::ceil(-1e-8 - disr_radius / dj));
    lb_cube[2] = static_cast<int>(std::ceil(-1e-8 - disr_radius / dk));
    for (int d = 0; d < 3; ++d)
        ub_cube[d] = 1 - lb_cube[d];
    const int cmax = imax(imax(ub_cube[0], ub_cube[1]), ub_cube[2]);
    if (cmax <= 0)
        return;

    const int lp_x = most.axis[0];
    const int lp_y = most.axis[1];
    const int lp_z = most.axis[2];
    const int pol_len = 2 * cmax + 1;
    const int pol_lp[3] = {lp_z, lp_y, lp_x};
    int pol_off[3];
    int po = 0;
    for (int d = 0; d < 3; ++d)
    {
        pol_off[d] = po;
        po += (pol_lp[d] + 1) * pol_len;
    }
    const int sy = lp_y + 1;
    const int sz = lp_z + 1;
    const int cxy_n = sy * sz * 2;
    const int cx_n = sz * 4;
    ensure_buf(static_cast<std::size_t>(po) + cxy_n + cx_n);
    ensure_imap(5 * static_cast<std::size_t>(pol_len));

    double* pol_base = g_buf.data();
    double* cxy = g_buf.data() + po;
    double* cx = cxy + cxy_n;

    for (int d = 0; d < 3; ++d)
        fill_axis_polynomials(zetp, dr[d], roffset[d], pol_lp[d], lb_cube[d], cmax, pol_len, pol_base + pol_off[d]);

    const int n_atv[3] = {grid.n[2], grid.n[1], grid.n[0]};
    int* map0 = g_imap.data();
    int* map1 = map0 + pol_len;
    int* map2 = map1 + pol_len;
    int* sec0 = map2 + pol_len;
    fill_axis_indices(cubecenter[0], n_atv[0], periodic, cmax, map0, sec0);
    int* unused_runs = sec0 + pol_len;
    fill_axis_indices(cubecenter[1], n_atv[1], periodic, cmax, map1, unused_runs);
    fill_axis_indices(cubecenter[2], n_atv[2], periodic, cmax, map2, unused_runs);

    const double* pol_i = pol_base + pol_off[0];
    const double* pol_j = pol_base + pol_off[1];
    const double* pol_k = pol_base + pol_off[2];
    const long ny = grid.n[1];
    const long nz = grid.n[2];
    const int* sb = sphere;
    const int kstart = *sb++;

    // Monomials with lx+ly+lz above the largest total power are zero. Skip them in rectangular walks.
    const int Lcap = most.total;

    for (int k1 = kstart; k1 <= 0; ++k1)
    {
        const int k2 = 1 - k1;
        const int kg1 = map2[k1 + cmax];
        const int kg2 = map2[k2 + cmax];
        std::memset(cxy, 0, static_cast<std::size_t>(cxy_n) * sizeof(double));

        if constexpr (Collocate)
        {
            for (int lx = 0; lx <= lp_x; ++lx)
            {
                const double p1 = pol_k[lx * pol_len + (k1 + cmax)];
                const double p2 = pol_k[lx * pol_len + (k2 + cmax)];
                if (p1 == 0.0 && p2 == 0.0)
                    continue;
                const int ly_max = imin(lp_y, Lcap - lx);
                for (int ly = 0; ly <= ly_max; ++ly)
                {
                    const int lz_max = imin(lp_z, Lcap - lx - ly);
                    for (int lz = 0; lz <= lz_max; ++lz)
                    {
                        const double c = cxyz[(lx * sy + ly) * sz + lz];
                        if (c == 0.0)
                            continue;
                        const int cxy_i = (ly * sz + lz) * 2;
                        cxy[cxy_i + 0] += c * p1;
                        cxy[cxy_i + 1] += c * p2;
                    }
                }
            }
        }

        const int jstart = *sb++;
        for (int j1 = jstart; j1 <= 0; ++j1)
        {
            const int j2 = 1 - j1;
            const int jg1 = map1[j1 + cmax];
            const int jg2 = map1[j2 + cmax];
            if constexpr (Collocate)
            {
                // Keep the four reflected rows together through the y sum.
                // Each z coefficient is written once, in the same y order.
                for (int lz = 0; lz <= lp_z; ++lz)
                {
                    double r0 = 0.0;
                    double r1 = 0.0;
                    double r2 = 0.0;
                    double r3 = 0.0;
                    const int ly_max = imin(lp_y, Lcap - lz);
                    for (int ly = 0; ly <= ly_max; ++ly)
                    {
                        const double p1 = pol_j[ly * pol_len + (j1 + cmax)];
                        const double p2 = pol_j[ly * pol_len + (j2 + cmax)];
                        const int cxy_i = (ly * sz + lz) * 2;
                        const double c0 = cxy[cxy_i + 0];
                        const double c1 = cxy[cxy_i + 1];
                        r0 += c0 * p1;
                        r1 += c1 * p1;
                        r2 += c0 * p2;
                        r3 += c1 * p2;
                    }
                    cx[lz * 4 + 0] = r0;
                    cx[lz * 4 + 1] = r1;
                    cx[lz * 4 + 2] = r2;
                    cx[lz * 4 + 3] = r3;
                }
            }
            else
            {
                std::memset(cx, 0, static_cast<std::size_t>(cx_n) * sizeof(double));
            }

            const int start = *sb++;
            const int lb = periodic ? start : std::max(start, -cubecenter[0]);
            const int ub = periodic ? 1 - start : std::min(1 - start, n_atv[0] - 1 - cubecenter[0]);
            if (lb > ub)
                continue;
            const long base0 = (static_cast<long>(kg1) * ny + jg1) * nz;
            const long base1 = (static_cast<long>(kg2) * ny + jg1) * nz;
            const long base2 = (static_cast<long>(kg1) * ny + jg2) * nz;
            const long base3 = (static_cast<long>(kg2) * ny + jg2) * nz;

            // A reflected pair can straddle an isolated face. Contract only
            // physical rows there, leaving the four-row SIMD path intact elsewhere.
            const bool clipped = !periodic && (kg1 < 0 || kg2 >= n_atv[2] || jg1 < 0 || jg2 >= n_atv[1]);
            if (clipped)
            {
                for (int lane = 0; lane < 4; ++lane)
                {
                    const int x = (lane & 1) ? kg2 : kg1;
                    const int y = (lane & 2) ? jg2 : jg1;
                    if (x < 0 || x >= n_atv[2] || y < 0 || y >= n_atv[1])
                        continue;
                    double* row = grid_io + (x * ny + y) * nz;
                    for (int i = lb; i <= ub; ++i)
                    {
                        double& value = row[cubecenter[0] + i];
                        for (int lz = 0; lz <= lp_z; ++lz)
                        {
                            const double p = pol_i[lz * pol_len + i + cmax];
                            if constexpr (Collocate)
                            {
                                value += cx[4 * lz + lane] * p;
                            }
                            else
                            {
                                cx[4 * lz + lane] += value * p;
                            }
                        }
                    }
                }
            }
            if constexpr (Collocate)
            {
                if (!clipped)
                {
                    dispatch_collocate_cx(lp_z, lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2,
                                          base3, grid_io);
                }
            }
            else
            {
                if (!clipped)
                {
                    dispatch_integrate_cx(lp_z, lb, ub, cmax, pol_len, pol_i, cx, map0, sec0, base0, base1, base2,
                                          base3, grid_io);
                }
                // Reverse cxy ← cx: skip zero pol (collocate already does).
                for (int ly = 0; ly <= lp_y; ++ly)
                {
                    const double p1 = pol_j[ly * pol_len + (j1 + cmax)];
                    const double p2 = pol_j[ly * pol_len + (j2 + cmax)];
                    if (p1 == 0.0 && p2 == 0.0)
                        continue;
                    const int lz_max = imin(lp_z, Lcap - ly);
                    for (int lz = 0; lz <= lz_max; ++lz)
                    {
                        const int cxy_i = (ly * sz + lz) * 2;
                        cxy[cxy_i + 0] += cx[lz * 4 + 0] * p1 + cx[lz * 4 + 2] * p2;
                        cxy[cxy_i + 1] += cx[lz * 4 + 1] * p1 + cx[lz * 4 + 3] * p2;
                    }
                }
            }
        }

        if constexpr (!Collocate)
        {
            // Reverse cxyz ← cxy with Ltot triangular skip + zero pol.
            for (int lx = 0; lx <= lp_x; ++lx)
            {
                const double p1 = pol_k[lx * pol_len + (k1 + cmax)];
                const double p2 = pol_k[lx * pol_len + (k2 + cmax)];
                if (p1 == 0.0 && p2 == 0.0)
                    continue;
                const int ly_max = imin(lp_y, Lcap - lx);
                for (int ly = 0; ly <= ly_max; ++ly)
                {
                    const int lz_max = imin(lp_z, Lcap - lx - ly);
                    for (int lz = 0; lz <= lz_max; ++lz)
                    {
                        const int cxy_i = (ly * sz + lz) * 2;
                        cxyz[(lx * sy + ly) * sz + lz] += cxy[cxy_i + 0] * p1 + cxy[cxy_i + 1] * p2;
                    }
                }
            }
        }
    }
}

} // namespace

// Search only the decreasing side. Starting at zero loses diffuse angular terms
// whose prefactor is small but whose maximum exceeds eps.
double gaussian_tail_radius(double c, double alpha, int l, double eps)
{
    if (c == 0)
        return 0;
    const double log_ratio = std::log(std::abs(c)) - std::log(eps);
    if (l == 0)
        return std::sqrt(std::max(0., log_ratio / alpha));
    auto live = [&](double r) { return log_ratio + l * std::log(r) >= alpha * r * r; };
    double lo = std::sqrt(0.5 * l / alpha);
    if (!live(lo))
        return 0;
    double hi = 2 * lo;
    while (live(hi))
        hi *= 2;
    for (int i = 0; i < 48; ++i)
    {
        const double mid = (lo + hi) / 2;
        if (live(mid))
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return hi;
}

double shell_product_radius(const GridProduct& p, int la, int lb, double eps)
{
    if (la + lb > kMaxL)
        throw std::invalid_argument("GPW product exceeds supported angular momentum");
    auto distance = [&](const double* r) { return std::hypot(p.pc[0] - r[0], p.pc[1] - r[1], p.pc[2] - r[2]); };
    const double a = distance(p.ra);
    const double b = distance(p.rb);
    double envelope[kMaxL + 1] = {};
    double coeff[kMaxL + 1];
    for (int i = 0; i <= la; ++i)
    {
        for (int j = 0; j <= lb; ++j)
        {
            expand_axis(i, j, 0, -a, -b, coeff);
            for (int l = 0; l <= i + j; ++l)
                envelope[l] = std::max(envelope[l], coeff[l]);
        }
    }
    double radius = 0;
    for (int l = 0; l <= la + lb; ++l)
        radius = std::max(radius, gaussian_tail_radius(p.k * envelope[l], p.p, l, eps));
    return radius;
}

namespace
{
/// Room for the monomial coefficients of a group, set to zero.
double* zeroed_monomials(const AngularMax& most)
{
    const auto n = static_cast<std::size_t>(most.coefficients());
    ensure_I(n);
    std::fill_n(g_I.begin(), n, 0.0);
    return g_I.data();
}

template <class ProductAt>
void collocate_group(const UniformGrid& grid, ProductAt product, const double* weights, int n, double mag, double eps,
                     double* rho, double fixed_radius)
{
    if (n <= 0 || !(mag > 0.0))
        return;
    const AngularMax most = angular_max(product, n);
    if (!most.supported())
        return;
    const GridProduct& shared = product(0);
    // The radius from `mag` is an outer bound. The assembled coefficients
    // shrink it.
    double radius = fixed_radius >= 0 ? fixed_radius : shape_radius(mag, shared.p, most.total, eps);
    if (!(radius > 0.0))
        return;
    double* cxyz = zeroed_monomials(most);
    const AxisTables tables = axis_tables(product, n);
    for (int i = 0; i < n; ++i)
    {
        if (weights[i] == 0.0)
            continue;
        const GridProduct& p = product(i);
        if (tables)
        {
            add_product(p, weights[i], tables.row(0, p), tables.row(1, p), tables.row(2, p), most, cxyz);
        }
        else
        {
            const ProductAxes axes(p);
            add_product(p, weights[i], axes.x, axes.y, axes.z, most, cxyz);
        }
    }
    if (fixed_radius < 0)
        radius = refine_radius(radius, cxyz, most.coefficients(), shared.p, most.total, eps);
    ortho_cxyz_to_grid<true>(grid, shared.periodic, shared.pc, shared.p, radius, most, cxyz, rho);
}
} // namespace

void collint_collocate_group(const UniformGrid& grid, const GridProduct* prods, const double* weights, int n,
                             double mag, double eps, double* rho, double fixed_radius)
{
    collocate_group(
        grid, [prods](int i) -> const GridProduct& { return prods[i]; }, weights, n, mag, eps, rho, fixed_radius);
}

void collint_collocate_group_idx(const UniformGrid& grid, const GridProduct* prods_base, const int* idx,
                                 const double* weights, int n, double mag, double eps, double* rho)
{
    collocate_group(
        grid, [prods_base, idx](int i) -> const GridProduct& { return prods_base[idx[i]]; }, weights, n, mag, eps, rho,
        -1);
}

void collint_integrate_group(const UniformGrid& grid, const GridProduct* prods, int n, double mag, double eps,
                             const double* V, double* out_acc, double fixed_radius)
{
    std::fill_n(out_acc, std::max(n, 0), 0.0);
    if (n <= 0 || !(mag > 0.0))
        return;
    const auto product = [prods](int i) -> const GridProduct& { return prods[i]; };
    const AngularMax most = angular_max(product, n);
    if (!most.supported())
        return;
    const double radius = fixed_radius >= 0 ? fixed_radius : shape_radius(mag, prods[0].p, most.total, eps);
    if (!(radius > 0.0))
        return;
    double* I = zeroed_monomials(most);
    ortho_cxyz_to_grid<false>(grid, prods[0].periodic, prods[0].pc, prods[0].p, radius, most, I,
                              const_cast<double*>(V));
    const AxisTables tables = axis_tables(product, n);
    for (int i = 0; i < n; ++i)
    {
        const GridProduct& p = prods[i];
        if (tables)
        {
            out_acc[i] = contract_product(p, tables.row(0, p), tables.row(1, p), tables.row(2, p), most, I);
        }
        else
        {
            const ProductAxes axes(p);
            out_acc[i] = contract_product(p, axes.x, axes.y, axes.z, most, I);
        }
    }
}

} // namespace ATV::cpu::gpw::internal
