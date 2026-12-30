/// @file src/cpu/gpw/internal/multigrid.cpp
/// @brief Implementation of the multigrid helpers (see multigrid.h). Level
///        construction, exponent->level assignment, and the adjoint trilinear
///        prolong/restrict transfer operators.

#include "atomiverse/cpu/gpw/internal/multigrid.h"

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include "atomiverse/cpu/gpw/internal/worker_failure.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "atomiverse/cpu/gpw/internal/fft_cache.h"

#include <omp.h>

namespace ATV::cpu::gpw
{

MultiGrid make_multigrid(const double cell_abc[3], double cutoff_ry, int ngrids, double progression_factor,
                         std::span<const double> subgrid_cutoffs_ry, bool commensurate)
{
    if (ngrids < 1)
        throw std::invalid_argument("GPW ngrids must be at least 1");
    if (commensurate)
    {
        if (!subgrid_cutoffs_ry.empty())
            throw std::invalid_argument("GPW commensurate grids cannot have explicit cutoffs");
        auto grid = make_uniform_grid(cell_abc, cutoff_ry, ngrids);
        MultiGrid mg;
        for (int level = 0; level < ngrids; ++level)
        {
            mg.levels.push_back(grid);
            mg.level_cutoff_ry.push_back(cutoff_ry);
            for (int& n : grid.n)
                n /= 2;
            cutoff_ry /= 4;
        }
        return mg;
    }
    if (!subgrid_cutoffs_ry.empty() && subgrid_cutoffs_ry.size() != static_cast<std::size_t>(ngrids - 1))
        throw std::invalid_argument("GPW explicit subgrid cutoffs must supply ngrids - 1 values");
    if (subgrid_cutoffs_ry.empty() && (!std::isfinite(progression_factor) || (ngrids > 1 && progression_factor <= 1.0)))
    {
        throw std::invalid_argument("GPW progression_factor must be finite and "
                                    "exceed 1 for multiple levels");
    }
    MultiGrid mg;
    double cutoff = cutoff_ry;
    for (int level = 0; level < ngrids; ++level)
    {
        if (!(std::isfinite(cutoff) && cutoff > 0.0))
            throw std::invalid_argument("GPW grid cutoff must be finite and positive");
        if (level > 0 && cutoff >= mg.level_cutoff_ry.back())
            throw std::invalid_argument("GPW grid cutoffs must be strictly decreasing");
        mg.levels.push_back(make_uniform_grid(cell_abc, cutoff));
        mg.level_cutoff_ry.push_back(cutoff);
        if (level + 1 < ngrids)
            cutoff = subgrid_cutoffs_ry.empty() ? cutoff / progression_factor : subgrid_cutoffs_ry[level];
    }
    return mg;
}

namespace
{
int level_for_exponent(const MultiGrid& mg, double rel_cutoff, double exponent)
{
    // 1e-6 Hartree is added to each candidate cutoff.
    constexpr double cutoff_tolerance_ry = 2e-6;
    const double need_ry = rel_cutoff * std::abs(exponent);
    for (int level = static_cast<int>(mg.levels.size()) - 1; level > 0; --level)
    {
        if (mg.level_cutoff_ry[level] + cutoff_tolerance_ry >= need_ry)
            return level;
    }
    return 0;
}
} // namespace

namespace
{
// Periodic wrap of an integer grid index into [0, n).
inline int wrap(int i, int n)
{
    i %= n;
    return i < 0 ? i + n : i;
}
} // namespace

std::vector<double> prolong_trilinear(const UniformGrid& coarse, const UniformGrid& fine,
                                      const std::vector<double>& f_coarse, bool periodic)
{
    std::vector<double> out(static_cast<std::size_t>(fine.npts()), 0.0);
    const int cn0 = coarse.n[0];
    const int cn1 = coarse.n[1];
    const int cn2 = coarse.n[2];
    const double cstep0 = coarse.L[0] / cn0;
    const double cstep1 = coarse.L[1] / cn1;
    const double cstep2 = coarse.L[2] / cn2;
#pragma omp parallel for schedule(static)
    for (long g = 0; g < fine.npts(); ++g)
    {
        double r[3];
        fine.point(g, r);
        // Fractional position in coarse-grid index space.
        double fx = (r[0] - coarse.origin[0]) / cstep0;
        double fy = (r[1] - coarse.origin[1]) / cstep1;
        double fz = (r[2] - coarse.origin[2]) / cstep2;
        int i0 = static_cast<int>(std::floor(fx));
        int j0 = static_cast<int>(std::floor(fy));
        int k0 = static_cast<int>(std::floor(fz));
        double tx = fx - i0;
        double ty = fy - j0;
        double tz = fz - k0;
        double val = 0.0;
        for (int di = 0; di < 2; ++di)
        {
            for (int dj = 0; dj < 2; ++dj)
            {
                for (int dk = 0; dk < 2; ++dk)
                {
                    const double w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
                    int ci = periodic ? wrap(i0 + di, cn0) : std::clamp(i0 + di, 0, cn0 - 1);
                    int cj = periodic ? wrap(j0 + dj, cn1) : std::clamp(j0 + dj, 0, cn1 - 1);
                    int ck = periodic ? wrap(k0 + dk, cn2) : std::clamp(k0 + dk, 0, cn2 - 1);
                    const long ci_lin = (static_cast<long>(ci) * cn1 + cj) * cn2 + ck;
                    val += w * f_coarse[static_cast<std::size_t>(ci_lin)];
                }
            }
        }
        out[static_cast<std::size_t>(g)] = val;
    }
    return out;
}

std::vector<double> restrict_transpose(const UniformGrid& fine, const UniformGrid& coarse,
                                       const std::vector<double>& f_fine, bool periodic)
{
    // Exact transpose of prolong_trilinear, times the per-point volume ratio so
    // the operator is the adjoint w.r.t. the grid integration inner products:
    // sum_fine w_f V_f (P g)_f = sum_coarse w_c (R V)_c g_c.
    std::vector<double> out(static_cast<std::size_t>(coarse.npts()), 0.0);
    const int cn0 = coarse.n[0];
    const int cn1 = coarse.n[1];
    const int cn2 = coarse.n[2];
    const double cstep0 = coarse.L[0] / cn0;
    const double cstep1 = coarse.L[1] / cn1;
    const double cstep2 = coarse.L[2] / cn2;
    const double vol_ratio = fine.weight() / coarse.weight();
    // Serial scatter (atomic adds would dominate); coarse grids are small.
    for (long g = 0; g < fine.npts(); ++g)
    {
        double r[3];
        fine.point(g, r);
        double fx = (r[0] - coarse.origin[0]) / cstep0;
        double fy = (r[1] - coarse.origin[1]) / cstep1;
        double fz = (r[2] - coarse.origin[2]) / cstep2;
        int i0 = static_cast<int>(std::floor(fx));
        int j0 = static_cast<int>(std::floor(fy));
        int k0 = static_cast<int>(std::floor(fz));
        double tx = fx - i0;
        double ty = fy - j0;
        double tz = fz - k0;
        const double vf = f_fine[static_cast<std::size_t>(g)] * vol_ratio;
        for (int di = 0; di < 2; ++di)
        {
            for (int dj = 0; dj < 2; ++dj)
            {
                for (int dk = 0; dk < 2; ++dk)
                {
                    const double w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
                    int ci = periodic ? wrap(i0 + di, cn0) : std::clamp(i0 + di, 0, cn0 - 1);
                    int cj = periodic ? wrap(j0 + dj, cn1) : std::clamp(j0 + dj, 0, cn1 - 1);
                    int ck = periodic ? wrap(k0 + dk, cn2) : std::clamp(k0 + dk, 0, cn2 - 1);
                    const long ci_lin = (static_cast<long>(ci) * cn1 + cj) * cn2 + ck;
                    out[static_cast<std::size_t>(ci_lin)] += w * vf;
                }
            }
        }
    }
    return out;
}

namespace
{

// Per-axis mapping of a COARSE c2c frequency index `ic` (in [0,nc)) to the set of
// FINE frequency indices that carry the SAME physical frequency G = 2π m / L
// (signed m). At most two destinations: a Nyquist coarse mode (|m| == nc/2)
// splits half/half between the +nc/2 and -nc/2 fine bins so the interpolant stays
// real; every other mode maps one-to-one. Writes (fine_index, weight) into out
// and returns the count (1 or 2). Requires nf >= nc.
inline int axis_coarse_to_fine(int ic, int nc, int nf, int dst[2], double wt[2])
{
    const int m = (ic <= nc / 2) ? ic : ic - nc; // signed coarse frequency
    if (nc % 2 == 0 && ic == nc / 2 && nf > nc)
    {
        // Nyquist of the coarse grid: split into +nc/2 and -nc/2 on the fine grid.
        dst[0] = nc / 2;      // +nc/2 (in [0,nf), since nf>=nc)
        dst[1] = nf - nc / 2; // -nc/2
        wt[0] = 0.5;
        wt[1] = 0.5;
        return 2;
    }
    dst[0] = (m >= 0) ? m : nf + m; // same signed frequency on the fine grid
    wt[0] = 1.0;
    return 1;
}

// Each coarse (x,y) frequency maps to one, two or four fine rows.
// The last axis stores only nonnegative frequencies in the real FFT.
template <class Transfer>
void transfer_rows(const R2cFft& coarse, const R2cFft& fine, Transfer transfer)
{
    for (int x = 0; x < coarse.n0(); ++x)
    {
        int dx[2];
        double wx[2];
        const int nx = axis_coarse_to_fine(x, coarse.n0(), fine.n0(), dx, wx);
        for (int y = 0; y < coarse.n1(); ++y)
        {
            int dy[2];
            double wy[2];
            const int ny = axis_coarse_to_fine(y, coarse.n1(), fine.n1(), dy, wy);
            const long row = (static_cast<long>(x) * coarse.n1() + y) * coarse.n2c();
            for (int a = 0; a < nx; ++a)
            {
                for (int b = 0; b < ny; ++b)
                    transfer(row, dx[a], dy[b], wx[a] * wy[b]);
            }
        }
    }
}

// Accumulate Σ_l E_l FFT(rho_l)/N_l before the one fine inverse transform.
// Restriction shares the forward transform of V and gathers E_l^T FFT(V)/N_f.
// This saves two fine FFTs per additional coarse level. Keep the fine modes
// in the alternate buffer even when rounding gives two levels the same shape.
// The callbacks use the original level index (zero belongs to the fine grid).
template <class Density>
void add_coarse_density(const UniformGrid& grid, std::span<const UniformGrid> levels, Density density,
                        std::vector<double>& rho)
{
    if (levels.empty())
        return;
    auto& fine = R2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]);
    auto* modes = fine.c2();
    std::memset(modes, 0, fine.ncplx() * sizeof(fftw_complex));
    for (std::size_t l = 0; l < levels.size(); ++l)
    {
        const auto& n = levels[l].n;
        auto& coarse = R2cFft::for_shape(n[0], n[1], n[2]);
        std::copy_n(density(l + 1).data(), coarse.ntot(), coarse.r());
        coarse.execute_r2c();
        const bool split = n[2] % 2 == 0 && n[2] < fine.n2();
        const int count = coarse.n2c() - static_cast<int>(split);
        transfer_rows(coarse, fine, [&](long row, int x, int y, double weight) {
            auto* dst = modes + (static_cast<long>(x) * fine.n1() + y) * fine.n2c();
            const auto* src = coarse.c() + row;
            const double scale = weight / static_cast<double>(coarse.ntot());
            for (int z = 0; z < count; ++z)
            {
                dst[z][0] += scale * src[z][0];
                dst[z][1] += scale * src[z][1];
            }
            if (split)
            {
                // The negative half of the split Nyquist mode is implicit.
                dst[count][0] += 0.5 * scale * src[count][0];
                dst[count][1] += 0.5 * scale * src[count][1];
            }
        });
    }
    fine.execute_c2r(modes, fine.r());
    for (long g = 0; g < fine.ntot(); ++g)
        rho[g] += fine.r()[g];
}

template <class Integrate>
void restrict_potential(const UniformGrid& grid, std::span<const UniformGrid> levels,
                        const std::vector<double>& potential, Integrate integrate)
{
    if (levels.empty())
        return;
    auto& fine = R2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]);
    std::copy_n(potential.data(), fine.ntot(), fine.r());
    auto* modes = fine.c2();
    fine.execute_r2c(fine.r(), modes);
    std::vector<double> values;
    for (std::size_t l = 0; l < levels.size(); ++l)
    {
        const auto& n = levels[l].n;
        auto& coarse = R2cFft::for_shape(n[0], n[1], n[2]);
        std::memset(coarse.c(), 0, coarse.ncplx() * sizeof(fftw_complex));
        const bool split = n[2] % 2 == 0 && n[2] < fine.n2();
        const int count = coarse.n2c() - static_cast<int>(split);
        transfer_rows(coarse, fine, [&](long row, int x, int y, double weight) {
            const auto* src = modes + (static_cast<long>(x) * fine.n1() + y) * fine.n2c();
            auto* dst = coarse.c() + row;
            const double scale = weight / static_cast<double>(fine.ntot());
            for (int z = 0; z < count; ++z)
            {
                dst[z][0] += scale * src[z][0];
                dst[z][1] += scale * src[z][1];
            }
            if (split)
            {
                // F(x,y,-z) = conj(F(-x,-y,z)). Gather both halves.
                const long mx = x == 0 ? 0 : fine.n0() - x;
                const long my = y == 0 ? 0 : fine.n1() - y;
                const auto& mirror = modes[(mx * fine.n1() + my) * fine.n2c() + count];
                dst[count][0] += 0.5 * scale * (src[count][0] + mirror[0]);
                dst[count][1] += 0.5 * scale * (src[count][1] - mirror[1]);
            }
        });
        coarse.execute_c2r();
        values.assign(coarse.r(), coarse.r() + coarse.ntot());
        integrate(l + 1, values);
    }
}

} // namespace

std::vector<double> prolong_fft(const UniformGrid& coarse, const UniformGrid& fine, const std::vector<double>& f_coarse,
                                bool periodic)
{
    if (!periodic)
        return prolong_trilinear(coarse, fine, f_coarse, periodic);
    std::vector<double> result(fine.npts());
    add_coarse_density(fine, {&coarse, 1}, [&](std::size_t) -> const auto& { return f_coarse; }, result);
    return result;
}

std::vector<double> restrict_fft(const UniformGrid& fine, const UniformGrid& coarse, const std::vector<double>& f_fine,
                                 bool periodic)
{
    if (!periodic)
        return restrict_transpose(fine, coarse, f_fine, periodic);
    std::vector<double> result;
    restrict_potential(fine, {&coarse, 1}, f_fine, [&](std::size_t, auto& values) { result = std::move(values); });
    return result;
}

namespace
{

// Derived screen threshold for the PRODUCT path. The caller's eps
// (eps_default) is a per-point VALUE threshold — the compact single-grid path
// drops individual grid-point values below it, so its density bias stays
// ~eps. The product path instead drops WHOLE products (build pair drop,
// per-iteration weight drop) and truncates windows, discarding INTEGRATED
// mass up to (π/p)^{3/2} ≈ 70× the value threshold per diffuse MOLOPT
// product — and a periodic cell holds thousands of image pairs sitting at
// threshold. Without the margin the collocated density loses charge:
// periodic Si bct DZVP-MOLOPT at 95 Ry loses 0.090 of 16 e⁻ at eps 1e-7,
// which shifts the SCF energy 4.1e-2 Ha off the single-grid path; at eps·1e-4
// the gap is 3.5e-5 Ha — the same order as the single grid's own eps
// sensitivity.
constexpr double kProductMassMargin = 1e-4;

// Window eps factor applied to every collocate/integrate entry point. The
// radius is refined from the assembled polynomial coefficients. With 1e-1 the
// SCF fails, so check the forces against finite differences before raising it.
constexpr double kProductWindowEps = 2e-2;

// Radius [Bohr] beyond which |gw·r^(la+lb)·exp(-p r²)| < eps for a product
// Gaussian. Same fixed-point root as basis_function_radius, with the combined
// polynomial order L = |la|+|lb| and prefactor magnitude |gw|.
double product_radius(double gw, double p, int Ltot, double eps)
{
    if (gw == 0.0 || p <= 0.0)
        return 0.0;
    const double leps = std::log(eps);
    const double lc = std::log(std::abs(gw));
    double r2 = std::max(0.0, (lc - leps) / p);
    for (int it = 0; it < 3; ++it)
    {
        const double r = std::sqrt(std::max(r2, 1e-12));
        r2 = std::max(0.0, (lc + Ltot * std::log(r) - leps) / p);
    }
    return std::sqrt(r2);
}

/// Collect the distinct cartesian primitives and the functions they feed. The
/// expansions of the spherical functions of one shell share monomials, so a
/// product of two distinct primitives is collocated once for all its pairs.
void collect_primitives(const std::vector<GridBasisFunction>& basis, ProductSet& ps)
{
    std::map<std::pair<std::array<double, 4>, std::array<int, 3>>, int> index;
    std::vector<int> prim_of;
    std::vector<PrimContrib> contribs;
    prim_of.reserve(basis.size() * 4);
    contribs.reserve(basis.size() * 4);
    for (std::size_t mu = 0; mu < basis.size(); ++mu)
    {
        for (const auto& p : basis[mu])
        {
            if (p.coeff == 0.0)
                continue;
            const auto [entry, added] =
                index.try_emplace({{p.alpha, p.center[0], p.center[1], p.center[2]}, {p.l[0], p.l[1], p.l[2]}},
                                  static_cast<int>(ps.prims.size()));
            if (added)
            {
                PrimRef prim;
                prim.alpha = p.alpha;
                std::ranges::copy(p.center, prim.center);
                std::ranges::copy(p.l, prim.l);
                ps.prims.push_back(prim);
            }
            PrimRef& prim = ps.prims[entry->second];
            ++prim.cn;
            prim.maxc = std::max(prim.maxc, std::abs(p.coeff));
            prim_of.push_back(entry->second);
            contribs.push_back({static_cast<int>(mu), p.coeff});
        }
    }
    std::vector<int> next(ps.prims.size());
    int total = 0;
    for (std::size_t i = 0; i < ps.prims.size(); ++i)
    {
        ps.prims[i].cbeg = next[i] = total;
        total += ps.prims[i].cn;
    }
    ps.contribs.resize(contribs.size());
    for (std::size_t i = 0; i < contribs.size(); ++i)
        ps.contribs[next[prim_of[i]]++] = contribs[i];
}

/// The primitives with one exponent and center. Their products with another
/// group share the prefactor, the center and the images.
struct PrimitiveGroup
{
    std::vector<int> prims;
    double radius = 0.0; ///< Largest support [Bohr].
    double maxc = 0.0;   ///< Largest coefficient.
};

std::vector<PrimitiveGroup> group_primitives(const ProductSet& ps, bool screen_orbitals, double orbital_eps,
                                             double product_eps)
{
    std::map<std::array<double, 4>, std::size_t> index;
    std::vector<PrimitiveGroup> groups;
    for (std::size_t i = 0; i < ps.prims.size(); ++i)
    {
        const PrimRef& prim = ps.prims[i];
        const auto [entry, added] =
            index.try_emplace({prim.alpha, prim.center[0], prim.center[1], prim.center[2]}, groups.size());
        if (added)
            groups.emplace_back();
        PrimitiveGroup& group = groups[entry->second];
        const int l = prim.l[0] + prim.l[1] + prim.l[2];
        group.prims.push_back(static_cast<int>(i));
        group.radius = std::max(group.radius,
                                screen_orbitals ? internal::gaussian_tail_radius(prim.maxc, prim.alpha, l, orbital_eps)
                                                : product_radius(prim.maxc, prim.alpha, l, product_eps));
        group.maxc = std::max(group.maxc, prim.maxc);
    }
    return groups;
}

/// The products of two groups in one image. Sorting batches is far cheaper
/// than sorting products.
struct ProductBatch
{
    double p = 0.0;
    double k = 0.0;
    std::array<double, 3> pc{};
    std::array<double, 3> ra{};
    std::array<double, 3> rb{};
    std::array<int, 3> t{};
    int level = 0;
    std::vector<ProductPair> pairs; ///< Sorted primitives (ua, ub).

    /// Geometry order, so that products with equal geometry are neighbors.
    bool operator<(const ProductBatch& o) const
    {
        return std::tie(p, pc, ra, rb, t) < std::tie(o.p, o.pc, o.ra, o.rb, o.t);
    }
};

/// Append the products of bra group @p a with every image of ket group @p b.
/// @param eps Smallest prefactor that is kept; 0 keeps every product.
void pair_groups(const std::vector<PrimRef>& prims, const PrimitiveGroup& a, const PrimitiveGroup& b, const double L[3],
                 bool periodic, int level, double eps, std::vector<ProductBatch>& batches)
{
    const PrimRef& bra = prims[a.prims.front()];
    const PrimRef& ket = prims[b.prims.front()];
    const double p = bra.alpha + ket.alpha;
    const double reach = a.radius + b.radius;
    int m[3] = {0, 0, 0};
    for (int d = 0; d < 3 && periodic; ++d)
        m[d] = L[d] > 0.0 ? static_cast<int>(std::ceil(reach / L[d] - 1e-12)) : 0;
    const int images = (2 * m[0] + 1) * (2 * m[1] + 1) * (2 * m[2] + 1);
    for (int image = 0; image < images; ++image)
    {
        ProductBatch batch;
        batch.p = p;
        batch.level = level;
        batch.t = {image / (2 * m[2] + 1) / (2 * m[1] + 1) - m[0], image / (2 * m[2] + 1) % (2 * m[1] + 1) - m[1],
                   image % (2 * m[2] + 1) - m[2]};
        double separation2 = 0.0;
        double distance2 = 0.0;
        for (int d = 0; d < 3; ++d)
        {
            const double shift = batch.t[d] * L[d];
            const double separation = bra.center[d] - ket.center[d] - shift;
            separation2 += separation * separation;
            batch.ra[d] = bra.center[d];
            batch.rb[d] = ket.center[d] + shift;
            const double distance = batch.ra[d] - batch.rb[d];
            distance2 += distance * distance;
            batch.pc[d] = (bra.alpha * batch.ra[d] + ket.alpha * batch.rb[d]) / p;
        }
        if (separation2 > reach * reach)
            continue;
        batch.k = std::exp(-bra.alpha * ket.alpha / p * distance2);
        if (a.maxc * b.maxc * batch.k < eps)
            continue;
        batch.pairs.reserve(a.prims.size() * b.prims.size());
        for (int ua : a.prims)
        {
            for (int ub : b.prims)
            {
                if (prims[ua].maxc * prims[ub].maxc * batch.k >= eps)
                    batch.pairs.push_back({ua, ub});
            }
        }
        if (!batch.pairs.empty())
            batches.push_back(std::move(batch));
    }
}

/// Keep the geometry once per shell, with just two primitive indices per
/// monomial. The grid kernels consume one expanded shell at a time, so the
/// working set for its coordinates is independent of the number of images.
CollintTask append_batch(const std::vector<PrimRef>& prims, const ProductBatch& batch, int cell, bool wrapped,
                         std::vector<ProductPair>& products)
{
    CollintTask task;
    auto& prod = task.geometry;
    prod.periodic = wrapped;
    prod.p = batch.p;
    prod.k = batch.k;
    prod.level = batch.level;
    prod.tcell = cell;
    std::ranges::copy(batch.pc, prod.pc);
    std::ranges::copy(batch.ra, prod.ra);
    std::ranges::copy(batch.rb, prod.rb);
    std::ranges::copy(batch.t, prod.t);
    task.beg = static_cast<int>(products.size());
    for (const auto& pair : batch.pairs)
    {
        products.push_back(pair);
        task.geom_mag = std::max(task.geom_mag, prims[pair.ua].maxc * prims[pair.ub].maxc * std::abs(batch.k));
    }
    task.end = static_cast<int>(products.size());
    return task;
}

// Collocation and integration visit one shell at a time. Reuse its
// expanded geometry and density weights or integrals across levels.
thread_local std::vector<GridProduct> group_products;
thread_local std::vector<double> group_values;

/// Window that all angular products of a batch share.
double shared_radius(const std::vector<PrimRef>& prims, const ProductBatch& batch, const GridProduct& product,
                     double eps)
{
    int la = 0;
    int lb = 0;
    for (const auto& [ua, ub] : batch.pairs)
    {
        la = std::max(la, prims[ua].l[0] + prims[ua].l[1] + prims[ua].l[2]);
        lb = std::max(lb, prims[ub].l[0] + prims[ub].l[1] + prims[ub].l[2]);
    }
    return internal::shell_product_radius(product, la, lb, eps);
}

int matrix_slot(std::span<const int> groups, int cell) { return groups.empty() ? cell : groups[cell]; }

bool atomic_basis(const std::vector<GridBasisFunction>& basis)
{
    return std::ranges::all_of(basis, [](const auto& function) {
        return std::ranges::all_of(
            function, [&](const auto& p) { return std::ranges::equal(p.center, function.front().center); });
    });
}

/// Link shells writing the same matrix block, preserving task order within
/// each chain. A basis function belongs to one center in an atomic basis.
/// For contractions spanning centers only the image pair separates writers.
void link_matrix_blocks(std::vector<CollintTask>& tasks, const std::vector<ProductPair>& products,
                        const std::vector<PrimRef>& prims, bool atomic, std::span<const int> groups = {})
{
    using Center = std::array<double, 3>;
    std::map<std::tuple<int, Center, Center>, int> tails;
    for (int i = 0; i < static_cast<int>(tasks.size()); ++i)
    {
        auto& task = tasks[i];
        const auto& p = task.geometry;
        // A folded task writes (a,b,t) and (b,a,-t). The unordered
        // center pair also groups the two orientations in the home cell.
        task.block_head = true;
        task.next_in_block = -1;
        int cell = matrix_slot(groups, p.tcell);
        if (task.transpose_cell >= 0)
            cell = std::min(cell, matrix_slot(groups, task.transpose_cell));
        Center a{};
        Center b{};
        if (atomic)
        {
            const auto [ua, ub] = products[task.beg];
            a = std::to_array(prims[ua].center);
            b = std::to_array(prims[ub].center);
            if (b < a)
                std::swap(a, b);
        }
        auto [tail, first] = tails.try_emplace(std::tuple{cell, a, b}, i);
        if (!first)
        {
            task.block_head = false;
            tasks[tail->second].next_in_block = i;
            tail->second = i;
        }
    }
}

} // namespace

void CollintTask::expand(std::span<const ProductPair> pairs, std::span<const PrimRef> prims,
                         std::vector<GridProduct>& group) const
{
    group.assign(static_cast<std::size_t>(end - beg), geometry);
    for (int i = beg; i < end; ++i)
    {
        auto& prod = group[i - beg];
        prod.ua = pairs[i].ua;
        prod.ub = pairs[i].ub;
        std::ranges::copy(prims[prod.ua].l, prod.la);
        std::ranges::copy(prims[prod.ub].l, prod.lb);
    }
}

std::size_t ProductSet::matrix_count() const
{
    return image_group.empty() ? cells.size() : static_cast<std::size_t>(std::ranges::max(image_group)) + 1;
}

// D(t) depends on t only through the vector of phases over all sampled k.
// The adjoint sums the corresponding V(t) before applying the conjugate phase.
// Keep physical shifts intact for band paths with a different k sampling.
void ProductSet::group_images(std::vector<std::vector<std::complex<double>>>& phases,
                              const std::vector<GridBasisFunction>& basis)
{
    if (std::ranges::any_of(phases, [&](const auto& row) { return row.size() != cells.size(); }))
        throw std::invalid_argument("GPW image grouping requires one phase per cell at every k point");
    if (phases.empty() || cells.empty())
        return;
    std::map<std::vector<double>, int> groups;
    std::vector<double> key(2 * phases.size());
    image_group.resize(cells.size());
    for (std::size_t c = 0; c < cells.size(); ++c)
    {
        for (std::size_t k = 0; k < phases.size(); ++k)
        {
            key[2 * k] = phases[k][c].real();
            key[2 * k + 1] = phases[k][c].imag();
        }
        const auto [it, added] = groups.try_emplace(key, static_cast<int>(groups.size()));
        image_group[c] = it->second;
        if (added)
        {
            for (auto& row : phases)
                row[it->second] = row[c];
        }
    }
    if (groups.size() == cells.size())
    {
        image_group.clear();
        return;
    }
    for (auto& row : phases)
        row.resize(groups.size());
    // Opposite images have conjugate keys. The unordered pair of slots
    // therefore has one writer even when several images share a slot.
    const bool atomic = atomic_basis(basis);
    for (std::size_t l = 0; l < tasks_by_level.size(); ++l)
        link_matrix_blocks(tasks_by_level[l], by_level[l], prims, atomic, image_group);
}

ProductSet build_products(const MultiGrid& mg, const std::vector<GridBasisFunction>& basis, const double L[3],
                          double rel_cutoff, double eps, bool periodic, bool screen_orbitals, bool mt_wrap_products)
{
    // Dropping a whole product discards integrated mass.
    const double product_eps = eps * kProductMassMargin;
    ProductSet ps;
    ps.by_level.resize(mg.levels.size());
    ps.tasks_by_level.resize(mg.levels.size());
    collect_primitives(basis, ps);
    const bool atomic = atomic_basis(basis);
    const std::vector<PrimitiveGroup> groups = group_primitives(ps, screen_orbitals, std::sqrt(eps), product_eps);

    // One list per bra group gives one order at any thread count.
    std::vector<std::vector<ProductBatch>> batches_of(groups.size());
    internal::WorkerFailure failure;
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t a = 0; a < groups.size(); ++a)
    {
        failure.run(a, [&] {
            const double alpha = ps.prims[groups[a].prims.front()].alpha;
            for (const PrimitiveGroup& b : groups)
            {
                const int level = level_for_exponent(mg, rel_cutoff, alpha + ps.prims[b.prims.front()].alpha);
                pair_groups(ps.prims, groups[a], b, L, periodic, level, screen_orbitals ? 0.0 : product_eps,
                            batches_of[a]);
            }
        });
    }
    failure.rethrow();

    std::vector<std::vector<ProductBatch>> batches_by_level(mg.levels.size());
    std::map<std::array<int, 3>, int> cell_of;
    for (auto& batches : batches_of)
    {
        for (ProductBatch& batch : batches)
        {
            cell_of.emplace(batch.t, 0);
            batches_by_level[batch.level].push_back(std::move(batch));
        }
    }
    ps.cells.reserve(cell_of.size());
    for (auto& [t, index] : cell_of)
    {
        index = static_cast<int>(ps.cells.size());
        ps.cells.push_back(t);
    }

    for (std::size_t level = 0; level < mg.levels.size(); ++level)
    {
        auto& batches = batches_by_level[level];
        std::ranges::sort(batches, std::less<>{});
        std::size_t count = 0;
        for (const ProductBatch& batch : batches)
            count += batch.pairs.size();
        auto& products = ps.by_level[level];
        auto& tasks = ps.tasks_by_level[level];
        products.reserve(count);
        tasks.reserve(batches.size());
        double max_radius = 0;
        int max_group = 0;
        for (const ProductBatch& batch : batches)
        {
            const int cell = cell_of.at(batch.t);
            CollintTask task = append_batch(ps.prims, batch, cell, periodic || mt_wrap_products, products);
            if (screen_orbitals && periodic)
            {
                // The reverse pair in image -t is a translated copy: one
                // traversal with both weights serves both. Both tasks stay for
                // the derivatives, which differ in the bra center.
                const int reverse = cell_of.at({-batch.t[0], -batch.t[1], -batch.t[2]});
                const auto [u, v] = batch.pairs.front();
                if (cell != reverse || u != v)
                {
                    task.transposed = cell != reverse ? cell > reverse : u > v;
                    task.transpose_cell = reverse;
                }
            }
            tasks.push_back(task);
        }
        if (screen_orbitals)
        {
            internal::WorkerFailure radii;
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < tasks.size(); ++i)
                radii.run(i, [&] { tasks[i].radius = shared_radius(ps.prims, batches[i], tasks[i].geometry, eps); });
            radii.rethrow();
            for (const auto& task : tasks)
            {
                max_radius = std::max(max_radius, task.radius);
                max_group = std::max(max_group, task.end - task.beg);
            }
        }
        link_matrix_blocks(tasks, products, ps.prims, atomic);
        if (max_group > 0)
        {
            internal::WorkerFailure preparation;
#pragma omp parallel
            {
                preparation.run(omp_get_thread_num(), [&] {
                    internal::prepare_collint(mg.levels[level], max_radius);
                    group_products.reserve(static_cast<std::size_t>(max_group));
                    group_values.reserve(static_cast<std::size_t>(max_group));
                });
            }
            preparation.rethrow();
        }
    }
    return ps;
}

namespace
{
/// Floor on the chunk count of the grid-sized density scatter. Below this the
/// kernel loses its parallelism on large grids; at this value the accumulator
/// footprint is that of per-thread buffers at 8 threads.
constexpr long kMinScatterChunks = 8;

/// @brief Chunk count for a product scatter whose accumulator is a block.
///
/// A function of the accumulator size only: with the OpenMP thread count in it, the grouping of
/// the summands at a grid point and so the result would depend on the runtime.
///
/// `block_reduce_chunks` caps the count from a 64 MiB accumulator budget, which gives 2 on a large
/// grid (~144³ points, ~24 MB per accumulator); `kMinScatterChunks` keeps the scatter parallel. On
/// a node with more threads than chunks the parallel width is the chunk count.
///
/// @param block_bytes Size of one accumulator block [bytes].
/// @return Chunk count (dimensionless), at least `kMinScatterChunks`.
inline long scatter_chunks(std::size_t block_bytes)
{
    return std::max(kMinScatterChunks, device::block_reduce_chunks(block_bytes));
}

// Grow-only flat fixed-chunk scatter pools (levels sequential). Layout
// chunk c starts at c*stride. Capacity grows across SCF iters; workers zero the
// active prefix. Avoids per-call allocate/free of nc full-grid / nb² buffers.
struct FlatChunkPool
{
    std::vector<double> data;
    std::size_t stride = 0;
    void prepare(long nc, std::size_t n)
    {
        const std::size_t need = static_cast<std::size_t>(nc) * n;
        if (data.size() < need)
            data.resize(need);
        stride = n;
    }
    /// Grow to `nc` chunks of `n` and zero the active prefix in parallel, so
    /// each worker first-touches the chunk it will accumulate into.
    void prepare_zeroed(long nc, std::size_t n)
    {
        prepare(nc, n);
#pragma omp parallel for schedule(static)
        for (long c = 0; c < nc; ++c)
            std::fill_n(chunk(c), n, 0.0);
    }
    double* chunk(long c) { return data.data() + static_cast<std::size_t>(c) * stride; }
};

/// Density weight w = K · Σ P[μ,ν] coeff_μ coeff_ν for one product shape.
inline double product_density_weight(int ua, int ub, double prefactor, const std::vector<PrimRef>& prims,
                                     const std::vector<PrimContrib>& contribs, int nb, const std::vector<double>& P)
{
    const PrimRef& A = prims[ua];
    const PrimRef& B = prims[ub];
    double s = 0.0;
    for (int i = 0; i < A.cn; ++i)
    {
        const PrimContrib& ca = contribs[A.cbeg + i];
        const std::size_t row = static_cast<std::size_t>(ca.mu) * nb;
        double rs = 0.0;
        for (int j = 0; j < B.cn; ++j)
        {
            const PrimContrib& cb = contribs[B.cbeg + j];
            rs += P[row + static_cast<std::size_t>(cb.mu)] * cb.coeff;
        }
        s += ca.coeff * rs;
    }
    return s * prefactor;
}

/// Form the weights in the same local order as the expanded shell. Keep
/// only live monomials for an adaptive window, preserving their sum order.
template <class Weight>
void collocate_task_live(const UniformGrid& grid, const std::vector<ProductPair>& pairs,
                         const std::vector<PrimRef>& prims, const CollintTask& task, double eps_drop, double eps_win,
                         std::vector<GridProduct>& group, std::vector<double>& weights, std::vector<int>& live,
                         double* loc, Weight weight)
{
    if (task.end <= task.beg || task.radius == 0)
        return;
    task.expand(pairs, prims, group);
    weights.clear();
    live.clear();
    double mag = task.radius >= 0 ? task.geom_mag : 0.0;
    for (int i = 0; i < task.end - task.beg; ++i)
    {
        const double value = weight(group[i]);
        if (task.radius < 0)
        {
            if (std::abs(value) < eps_drop)
                continue;
            mag = std::max(mag, std::abs(value));
            live.push_back(i);
        }
        weights.push_back(value);
    }
    const int count = static_cast<int>(weights.size());
    if (weights.size() == group.size())
    {
        internal::collint_collocate_group(grid, group.data(), weights.data(), count, mag, eps_win, loc, task.radius);
    }
    else if (count > 0)
    {
        internal::collint_collocate_group_idx(grid, group.data(), live.data(), weights.data(), count, mag, eps_win,
                                              loc);
    }
}
} // namespace

std::vector<double> collocate_products(const UniformGrid& grid, const std::vector<ProductPair>& prods,
                                       const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                                       const std::vector<PrimContrib>& contribs, int nb, const std::vector<double>& P,
                                       double eps, std::vector<double> rho)
{
    // Drop monoms below eps*margin; size windows at eps*kProductWindowEps.
    // Applying the mass margin to the radius too inflated spheres by
    // ~√log(1/margin).
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    const auto npts = static_cast<std::size_t>(grid.npts());
    rho.resize(npts);
    const long nt = static_cast<long>(tasks.size());
    // One accumulator per *chunk* of the task list, folded in ascending chunk
    // order: both the grouping and the order of summands at a grid point are
    // then a function of `nt` alone, so the result is bitwise identical at any
    // thread count. `schedule(dynamic, 1)` stays legal because which thread
    // runs a chunk does not enter the arithmetic.
    const device::ChunkedRange range(nt, scatter_chunks(npts * sizeof(double)));
    const long nc = range.chunks();
    // Concurrent solvers own separate pools. Capture the calling thread's
    // pool by reference so the entire OpenMP team shares that allocation.
    static thread_local FlatChunkPool pool;
    auto& g_rho_scatter = pool;
    g_rho_scatter.prepare_zeroed(nc, npts);
    internal::WorkerFailure failure;
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c)
    {
        failure.run(c, [&] {
            double* loc = g_rho_scatter.chunk(c);
            auto& group = group_products;
            auto& weights = group_values;
            static thread_local std::vector<int> live;
            const long glo = range.begin(c);
            const long ghi = range.end(c);
            for (long g = glo; g < ghi; ++g)
            {
                collocate_task_live(grid, prods, prims, tasks[g], eps_drop, eps_win, group, weights, live, loc,
                                    [&](const GridProduct& prod) {
                                        return product_density_weight(prod.ua, prod.ub, prod.k, prims, contribs, nb, P);
                                    });
            }
        });
    }
    failure.rethrow();
#pragma omp parallel for schedule(static)
    for (long g = 0; g < static_cast<long>(npts); ++g)
    {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_rho_scatter.chunk(c)[static_cast<std::size_t>(g)];
        rho[static_cast<std::size_t>(g)] = s;
    }
    return rho;
}

namespace
{

/// @brief |V| at the product Gaussian centre (wrapped grid index).
///
/// Used to |V|-scale integrate windows: point value is shape·V, so a product
/// far from nuclei (small |V|) gets a smaller window than the density-
/// independent worst case max|coeff|·K (implicit |V|≡1). Floor avoids
/// over-shrinking in near-zero V pockets. O(1) per product.
inline double v_at_product_center(const UniformGrid& grid, const std::vector<double>& V_level, const GridProduct& prod)
{
    std::size_t g = 0;
    for (int d = 0; d < 3; ++d)
    {
        const long n = grid.n[d];
        const long i = static_cast<long>(std::floor((prod.pc[d] - grid.origin[d]) / (grid.L[d] / n)));
        g = g * n + (prod.periodic ? (i % n + n) % n : std::clamp(i, 0L, n - 1));
    }
    return std::abs(V_level[g]);
}

/// @brief Window magnitude for integrate: geom · max(|V(pc)|, floor).
/// Floor 0.02 keeps a safety margin vs pure local |V| without reverting to
/// whole-cell sweeps when |V| is large only near nuclei (global max|V| would
/// inflate every product). Tightened from 0.05 after cxyz-radius refine landed
/// (still pin-safe on MG MAIN; do not drop to 0 without FD).
inline double integrate_window_mag(const UniformGrid& grid, const std::vector<double>& V_level, const GridProduct& prod,
                                   double geom)
{
    constexpr double kVFloor = 0.02;
    return geom * std::max(v_at_product_center(grid, V_level, prod), kVFloor);
}

} // namespace

std::vector<double> integrate_products(const UniformGrid& grid, const std::vector<ProductPair>& prods,
                                       const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                                       const std::vector<PrimContrib>& contribs, int nb,
                                       const std::vector<double>& V_level, double eps, std::vector<double> V)
{
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    V.resize(nn);
    const double w = grid.weight();
    const long nt = static_cast<long>(tasks.size());
    // Shell tasks: |V(pc)| once per task (constant on geometry) × precomputed
    // geom_mag → task-parallel integrate on contiguous monom ranges.
    // One nb² accumulator per chunk of the task list, folded in ascending
    // chunk order — see collocate_products for why the thread count must not
    // enter the partition.
    const device::ChunkedRange range(nt, scatter_chunks(nn * sizeof(double)));
    const long nc = range.chunks();
    // Concurrent solvers own separate pools. Capture the calling thread's
    // pool by reference so the entire OpenMP team shares that allocation.
    static thread_local FlatChunkPool pool;
    auto& g_ks_scatter = pool;
    g_ks_scatter.prepare_zeroed(nc, nn);
    internal::WorkerFailure failure;
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c)
    {
        failure.run(c, [&] {
            double* Vloc = g_ks_scatter.chunk(c);
            auto& group = group_products;
            auto& gacc = group_values;
            const long glo = range.begin(c);
            const long ghi = range.end(c);
            for (long g = glo; g < ghi; ++g)
            {
                const CollintTask& task = tasks[static_cast<std::size_t>(g)];
                const int n = task.end - task.beg;
                if (n <= 0)
                    continue;
                const double mag = integrate_window_mag(grid, V_level, task.geometry, task.geom_mag);
                if (task.radius < 0 && mag < eps_drop)
                    continue;
                gacc.resize(static_cast<std::size_t>(n));
                task.expand(prods, prims, group);
                internal::collint_integrate_group(grid, group.data(), n, mag, eps_win, V_level.data(), gacc.data(),
                                                  task.radius);
                for (int gi = 0; gi < n; ++gi)
                {
                    const double ig = gacc[static_cast<std::size_t>(gi)];
                    if (std::abs(ig) < eps_drop)
                        continue;
                    const GridProduct& prod = group[gi];
                    const PrimRef& A = prims[static_cast<std::size_t>(prod.ua)];
                    const PrimRef& B = prims[static_cast<std::size_t>(prod.ub)];
                    const double sw = prod.k * w * ig;
                    for (int i = 0; i < A.cn; ++i)
                    {
                        const PrimContrib& ca = contribs[A.cbeg + i];
                        const std::size_t row = static_cast<std::size_t>(ca.mu) * nb;
                        const double cas = ca.coeff * sw;
                        for (int j = 0; j < B.cn; ++j)
                        {
                            const PrimContrib& cb = contribs[B.cbeg + j];
                            Vloc[row + static_cast<std::size_t>(cb.mu)] += cas * cb.coeff;
                        }
                    }
                }
            }
        });
    }
    failure.rethrow();
#pragma omp parallel for schedule(static)
    for (long kk = 0; kk < static_cast<long>(nn); ++kk)
    {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_ks_scatter.chunk(c)[static_cast<std::size_t>(kk)];
        V[static_cast<std::size_t>(kk)] = s;
    }
    return V;
}

std::vector<double> collocate_products_cells(const UniformGrid& grid, const std::vector<ProductPair>& prods,
                                             const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                                             const std::vector<PrimContrib>& contribs, int nb,
                                             const std::vector<std::vector<double>>& D, double eps,
                                             std::span<const int> image_group)
{
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    // `collocate_products` with the density weight resolved per image cell:
    // w = K · Σ D[tcell][μ,ν]·coeff. Shell-task collint (shared pol).
    const auto npts = static_cast<std::size_t>(grid.npts());
    std::vector<double> rho(npts, 0.0);
    const long nt = static_cast<long>(tasks.size());
    // Tasks are sorted by exponent. Stripe them across the fixed accumulators
    // so the diffuse products with large grid spheres do not all land in the
    // first chunks. Assignment and fold order remain independent of team size.
    const device::ChunkedRange range(nt, scatter_chunks(npts * sizeof(double)));
    const long nc = range.chunks();
    // Concurrent solvers own separate pools. Capture the calling thread's
    // pool by reference so the entire OpenMP team shares that allocation.
    static thread_local FlatChunkPool pool;
    auto& g_rho_scatter = pool;
    g_rho_scatter.prepare_zeroed(nc, npts);
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c)
    {
        double* loc = g_rho_scatter.chunk(c);
        std::vector<GridProduct> group;
        std::vector<double> weights;
        std::vector<int> live;
        for (long g = c; g < nt; g += nc)
        {
            const auto& task = tasks[g];
            if (task.transposed)
                continue;
            collocate_task_live(
                grid, prods, prims, task, eps_drop, eps_win, group, weights, live, loc, [&](const GridProduct& prod) {
                    double value = product_density_weight(prod.ua, prod.ub, prod.k, prims, contribs, nb,
                                                          D[matrix_slot(image_group, prod.tcell)]);
                    if (task.transpose_cell >= 0)
                    {
                        value += product_density_weight(prod.ub, prod.ua, prod.k, prims, contribs, nb,
                                                        D[matrix_slot(image_group, task.transpose_cell)]);
                    }
                    return value;
                });
        }
    }
#pragma omp parallel for schedule(static)
    for (long g = 0; g < static_cast<long>(npts); ++g)
    {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_rho_scatter.chunk(c)[static_cast<std::size_t>(g)];
        rho[static_cast<std::size_t>(g)] = s;
    }
    return rho;
}

void integrate_products_cells(const UniformGrid& grid, const std::vector<ProductPair>& prods,
                              const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                              const std::vector<PrimContrib>& contribs, int nb, const std::vector<double>& V_level,
                              std::vector<std::vector<double>>& V, double eps, std::span<const int> image_group)
{
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    const double w = grid.weight();
    const long nt = static_cast<long>(tasks.size());
    // Each chain has exclusive access to its matrix block and transpose.
    // Contract each shell immediately, without a level-sized integral array.
#pragma omp parallel
    {
        std::vector<GridProduct> group;
        std::vector<double> integrals;
#pragma omp for schedule(dynamic, 8)
        for (long g = 0; g < nt; ++g)
        {
            if (!tasks[g].block_head)
                continue;
            for (long index = g; index >= 0; index = tasks[index].next_in_block)
            {
                const auto& task = tasks[index];
                if (task.transposed || task.end <= task.beg)
                    continue;
                const double mag = integrate_window_mag(grid, V_level, task.geometry, task.geom_mag);
                if (task.radius < 0 && mag < eps_drop)
                    continue;
                const int n = task.end - task.beg;
                task.expand(prods, prims, group);
                integrals.resize(n);
                internal::collint_integrate_group(grid, group.data(), n, mag, eps_win, V_level.data(), integrals.data(),
                                                  task.radius);
                auto& cell = V[matrix_slot(image_group, task.geometry.tcell)];
                const int reverse = task.transpose_cell < 0 ? -1 : matrix_slot(image_group, task.transpose_cell);
                for (int ip = 0; ip < n; ++ip)
                {
                    const auto& prod = group[ip];
                    const auto& A = prims[prod.ua];
                    const auto& B = prims[prod.ub];
                    const double sw = prod.k * w * integrals[ip];
                    for (int i = 0; i < A.cn; ++i)
                    {
                        const PrimContrib& ca = contribs[A.cbeg + i];
                        const std::size_t row = static_cast<std::size_t>(ca.mu) * nb;
                        const double cas = ca.coeff * sw;
                        for (int j = 0; j < B.cn; ++j)
                        {
                            const PrimContrib& cb = contribs[B.cbeg + j];
                            const double value = cas * cb.coeff;
                            cell[row + cb.mu] += value;
                            if (reverse >= 0)
                                V[reverse][static_cast<std::size_t>(cb.mu) * nb + ca.mu] += value;
                        }
                    }
                }
            }
        }
    }
}

// ── Multi-level MAIN product path ─────────────────────────────────────────

std::vector<double> multigrid_collocate_rho(const MultiGrid& mg, const ProductSet& products, int nb,
                                            const std::vector<double>& P, double eps, std::vector<double> rho)
{
    if (mg.levels.empty())
        return {};
    // The bare-nucleus evaluation primes this grow-only buffer before SCF.
    static thread_local std::vector<double> coarse;
    const auto density = [&](std::size_t l, std::vector<double> values) {
        return collocate_products(mg.levels[l], products.by_level[l], products.tasks_by_level[l], products.prims,
                                  products.contribs, nb, P, eps, std::move(values));
    };
    rho = density(0, std::move(rho));
    add_coarse_density(
        mg.levels.front(), std::span(mg.levels).subspan(1),
        [&](std::size_t l) -> const auto& { return coarse = density(l, std::move(coarse)); }, rho);
    return rho;
}

std::vector<double> multigrid_collocate_rho_cells(const MultiGrid& mg, const ProductSet& products, int nb,
                                                  const std::vector<std::vector<double>>& D, double eps)
{
    if (mg.levels.empty())
        return {};
    const auto density = [&](std::size_t l) {
        return collocate_products_cells(mg.levels[l], products.by_level[l], products.tasks_by_level[l], products.prims,
                                        products.contribs, nb, D, eps, products.image_group);
    };
    auto rho = density(0);
    add_coarse_density(mg.levels.front(), std::span(mg.levels).subspan(1), density, rho);
    return rho;
}

std::vector<double> multigrid_integrate_veff(const MultiGrid& mg, const ProductSet& products, int nb,
                                             const std::vector<double>& veff, double eps, std::vector<double> V_ks)
{
    V_ks.assign(static_cast<std::size_t>(nb) * nb, 0.);
    if (mg.levels.empty())
        return V_ks;
    static thread_local std::vector<double> level;
    const auto integrate = [&](std::size_t l, const std::vector<double>& V_l) {
        level = integrate_products(mg.levels[l], products.by_level[l], products.tasks_by_level[l], products.prims,
                                   products.contribs, nb, V_l, eps, std::move(level));
        for (std::size_t kk = 0; kk < V_ks.size(); ++kk)
            V_ks[kk] += level[kk];
    };
    integrate(0, veff);
    restrict_potential(mg.levels.front(), std::span(mg.levels).subspan(1), veff, integrate);
    return V_ks;
}

std::vector<std::vector<double>> multigrid_integrate_veff_cells(const MultiGrid& mg, const ProductSet& products, int nb,
                                                                const std::vector<double>& veff, double eps,
                                                                ImageResolution resolution)
{
    const bool sampled = resolution == ImageResolution::sampled;
    const std::span<const int> image_group =
        sampled ? std::span<const int>(products.image_group) : std::span<const int>{};
    const std::size_t n_tcells = sampled ? products.matrix_count() : products.cells.size();
    std::vector<std::vector<double>> Vt(n_tcells, std::vector<double>(static_cast<std::size_t>(nb) * nb, 0.0));
    if (mg.levels.empty() || n_tcells == 0)
        return Vt;
    const auto integrate = [&](std::size_t l, const std::vector<double>& values) {
        integrate_products_cells(mg.levels[l], products.by_level[l], products.tasks_by_level[l], products.prims,
                                 products.contribs, nb, values, Vt, eps, image_group);
    };
    integrate(0, veff);
    restrict_potential(mg.levels.front(), std::span(mg.levels).subspan(1), veff, integrate);
    return Vt;
}

namespace
{
/// Products of a task with the power of the bra raised (even blocks) and
/// lowered (odd blocks) along each axis.
void fill_derivative_products(std::span<const GridProduct> products, std::vector<GridProduct>& derivatives)
{
    const std::size_t n = products.size();
    derivatives.resize(6 * n);
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            auto& up = derivatives[2 * axis * n + j];
            auto& down = derivatives[(2 * axis + 1) * n + j];
            up = down = products[j];
            ++up.la[axis];
            if (down.la[axis] > 0)
                --down.la[axis];
        }
    }
}

/// Add the force-like terms of one product to the atoms of its bra functions.
/// @param P Density matrix of the image of the product, row major.
/// @param integral Derivative of the product integral along each axis.
void add_center_gradient(const ProductSet& products, const GridProduct& prod, int nb, const std::vector<double>& P,
                         const std::array<double, 3>& integral, const std::vector<int>& basis_atoms,
                         std::vector<double>& gradient)
{
    const auto& bra = products.prims[prod.ua];
    const auto& ket = products.prims[prod.ub];
    for (int i = 0; i < bra.cn; ++i)
    {
        const auto& ca = products.contribs[bra.cbeg + i];
        double weight = 0;
        for (int k = 0; k < ket.cn; ++k)
        {
            const auto& cb = products.contribs[ket.cbeg + k];
            weight += P[static_cast<std::size_t>(ca.mu) * nb + cb.mu] * cb.coeff;
        }
        // Ordered product pairs and D(-t) = D(t)^T
        // make the ket-center contribution equal the bra term.
        for (int axis = 0; axis < 3; ++axis)
            gradient[3 * basis_atoms[ca.mu] + axis] += 2 * ca.coeff * weight * integral[axis];
    }
}

template <class DensityForProduct>
std::vector<std::array<double, 3>> product_center_gradient(const MultiGrid& mg, const ProductSet& products, int nb,
                                                           DensityForProduct density,
                                                           const std::vector<double>& potential,
                                                           const std::vector<int>& basis_atoms, int n_atoms, double eps)
{
    if (nb < 1 || n_atoms < 1 || mg.levels.empty() || basis_atoms.size() != static_cast<std::size_t>(nb) ||
        potential.size() != static_cast<std::size_t>(mg.levels[0].npts()) ||
        products.by_level.size() != mg.levels.size() || products.tasks_by_level.size() != mg.levels.size())
        throw std::invalid_argument("Product center gradient: incompatible shapes");
    if (std::ranges::any_of(basis_atoms, [n_atoms](int atom) { return atom < 0 || atom >= n_atoms; }))
        throw std::invalid_argument("Product center gradient: invalid AO owner");
    std::vector<std::array<double, 3>> gradient(n_atoms, {0, 0, 0});
    for (std::size_t level = 0; level < mg.levels.size(); ++level)
    {
        const auto& grid = mg.levels[level];
        const auto& tasks = products.tasks_by_level[level];
        const auto V = level == 0 ? potential : restrict_fft(mg.levels[0], grid, potential, true);
        double vmax = 0;
        for (double value : V)
            vmax = std::max(vmax, std::abs(value));
        const device::ChunkedRange range(static_cast<long>(tasks.size()), 64);
        std::vector<std::vector<double>> partial(range.chunks(),
                                                 std::vector<double>(3 * static_cast<std::size_t>(n_atoms), 0));
#pragma omp parallel for schedule(dynamic, 1)
        for (long chunk = 0; chunk < range.chunks(); ++chunk)
        {
            std::vector<GridProduct> prods;
            std::vector<GridProduct> derivatives;
            std::vector<double> integrals;
            auto& accum = partial[static_cast<std::size_t>(chunk)];
            for (long task_index = range.begin(chunk); task_index < range.end(chunk); ++task_index)
            {
                const auto& task = tasks[static_cast<std::size_t>(task_index)];
                task.expand(products.by_level[level], products.prims, prods);
                double magnitude = 0;
                for (const GridProduct& prod : prods)
                {
                    const double weight = std::abs(product_density_weight(prod.ua, prod.ub, prod.k, products.prims,
                                                                          products.contribs, nb, density(prod)));
                    magnitude =
                        std::max(magnitude, weight * vmax *
                                                std::max({1.0, 2 * products.prims[prod.ua].alpha,
                                                          static_cast<double>(prod.la[0] + prod.la[1] + prod.la[2])}));
                }
                if (magnitude == 0)
                    continue;
                fill_derivative_products(prods, derivatives);
                integrals.resize(derivatives.size());
                // One shared polynomial table/grid traversal for all axes.
                internal::collint_integrate_group(grid, derivatives.data(), static_cast<int>(derivatives.size()),
                                                  magnitude, eps * kProductWindowEps, V.data(), integrals.data(),
                                                  task.radius);
                const std::size_t n = prods.size();
                for (std::size_t j = 0; j < n; ++j)
                {
                    const GridProduct& prod = prods[j];
                    std::array<double, 3> integral{};
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        integral[axis] = grid.weight() * prod.k *
                                         (2 * products.prims[prod.ua].alpha * integrals[2 * axis * n + j] -
                                          prod.la[axis] * integrals[(2 * axis + 1) * n + j]);
                    }
                    add_center_gradient(products, prod, nb, density(prod), integral, basis_atoms, accum);
                }
            }
        }
        for (const auto& chunk : partial)
        {
            for (int atom = 0; atom < n_atoms; ++atom)
            {
                for (int axis = 0; axis < 3; ++axis)
                    gradient[atom][axis] += chunk[3 * atom + axis];
            }
        }
    }
    return gradient;
}
} // namespace

namespace internal
{
std::vector<std::array<double, 3>> multigrid_density_center_gradient(const MultiGrid& mg, const ProductSet& products,
                                                                     int nb, const std::vector<double>& P,
                                                                     const std::vector<double>& potential,
                                                                     const std::vector<int>& basis_atoms, int n_atoms,
                                                                     double eps)
{
    if (P.size() != static_cast<std::size_t>(nb) * nb)
        throw std::invalid_argument("Product center gradient: incompatible density shape");
    return product_center_gradient(
        mg, products, nb, [&](const GridProduct&) -> const auto& { return P; }, potential, basis_atoms, n_atoms, eps);
}

std::vector<std::array<double, 3>> multigrid_density_center_gradient_cells(
    const MultiGrid& mg, const ProductSet& products, int nb, const std::vector<std::vector<double>>& D,
    const std::vector<double>& potential, const std::vector<int>& basis_atoms, int n_atoms, double eps)
{
    const auto nn = static_cast<std::size_t>(nb) * nb;
    if (D.size() != products.matrix_count() ||
        std::ranges::any_of(D, [nn](const auto& row) { return row.size() != nn; }))
        throw std::invalid_argument("Product center gradient: incompatible Bloch density stack");
    return product_center_gradient(
        mg, products, nb,
        [&](const GridProduct& prod) -> const auto& { return D[matrix_slot(products.image_group, prod.tcell)]; },
        potential, basis_atoms, n_atoms, eps);
}
} // namespace internal

} // namespace ATV::cpu::gpw
