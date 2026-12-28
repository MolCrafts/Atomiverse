/// @file src/cpu/gpw/internal/multigrid.cpp
/// @brief Implementation of the multigrid helpers (see multigrid.h). Level
///        construction, exponent->level assignment, and the adjoint trilinear
///        prolong/restrict transfer operators.

#include "atomiverse/cpu/gpw/internal/multigrid.h"

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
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

std::vector<int> assign_levels(const MultiGrid& mg, const std::vector<GridBasisFunction>& basis, double rel_cutoff)
{
    std::vector<int> level(basis.size(), 0);
    if (mg.levels.size() <= 1)
        return level;
    // REL_CUTOFF calibrates the required cutoff for unit exponent.
    // A basis function goes on the COARSEST level whose cutoff still meets the
    // need of its SHARPEST primitive (so the function is never under-resolved).
    for (std::size_t u = 0; u < basis.size(); ++u)
    {
        double amax = 0.0;
        for (const auto& p : basis[u])
            amax = std::max(amax, p.alpha);
        level[u] = level_for_exponent(mg, rel_cutoff, amax);
    }
    return level;
}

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

// Forward complex DFT (F(m) = Σ_r f(r) e^{-iG·r}) of a real field laid out as
// nx*ny*nz row-major (z fastest). Plans + scratch are cached by grid shape (see
// fft_cache.h).
std::vector<std::complex<double>> fwd_dft(const std::vector<double>& f, const int n[3])
{
    C2cFft& fft = C2cFft::for_shape(n[0], n[1], n[2]);
    const long ntot = fft.ntot();
    fftw_complex* in = fft.in();
    fftw_complex* out = fft.out();
    for (long i = 0; i < ntot; ++i)
    {
        in[i][0] = f[static_cast<std::size_t>(i)];
        in[i][1] = 0.0;
    }
    fft.execute_fwd();
    std::vector<std::complex<double>> F(static_cast<std::size_t>(ntot));
    for (long i = 0; i < ntot; ++i)
        F[static_cast<std::size_t>(i)] = {out[i][0], out[i][1]};
    return F;
}

// Inverse complex DFT (g(r) = Σ_m F(m) e^{+iG·r}). The transform does NOT
// normalize, so this returns the UNnormalized sum (caller divides by N).
// Returns the real part (the spectra here are Hermitian by construction).
std::vector<double> inv_dft_real(const std::vector<std::complex<double>>& F, const int n[3])
{
    C2cFft& fft = C2cFft::for_shape(n[0], n[1], n[2]);
    const long ntot = fft.ntot();
    fftw_complex* in = fft.in();
    fftw_complex* out = fft.out();
    for (long i = 0; i < ntot; ++i)
    {
        in[i][0] = F[static_cast<std::size_t>(i)].real();
        in[i][1] = F[static_cast<std::size_t>(i)].imag();
    }
    fft.execute_bwd();
    std::vector<double> g(static_cast<std::size_t>(ntot));
    for (long i = 0; i < ntot; ++i)
        g[static_cast<std::size_t>(i)] = out[i][0];
    return g;
}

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

} // namespace

std::vector<double> prolong_fft(const UniformGrid& coarse, const UniformGrid& fine, const std::vector<double>& f_coarse,
                                bool periodic)
{
    if (!periodic)
        return prolong_trilinear(coarse, fine, f_coarse, periodic);
    const int nc[3] = {coarse.n[0], coarse.n[1], coarse.n[2]};
    const int nf[3] = {fine.n[0], fine.n[1], fine.n[2]};
    const long ntot_f = fine.npts();
    const auto Nc = static_cast<double>(coarse.npts());
    const auto Nf = static_cast<double>(ntot_f);

    // Forward DFT on the coarse grid.
    const std::vector<std::complex<double>> Fc = fwd_dft(f_coarse, nc);

    // Embed each coarse mode into the fine spectrum at the same physical
    // frequency, scaled by Nf/Nc so values (and ∫) are preserved on inversion.
    std::vector<std::complex<double>> Ff(static_cast<std::size_t>(ntot_f), std::complex<double>(0.0, 0.0));
    const double scale = Nf / Nc;
    for (int i0 = 0; i0 < nc[0]; ++i0)
    {
        int d0[2];
        double w0[2];
        const int c0 = axis_coarse_to_fine(i0, nc[0], nf[0], d0, w0);
        for (int i1 = 0; i1 < nc[1]; ++i1)
        {
            int d1[2];
            double w1[2];
            const int c1 = axis_coarse_to_fine(i1, nc[1], nf[1], d1, w1);
            for (int i2 = 0; i2 < nc[2]; ++i2)
            {
                int d2[2];
                double w2[2];
                const int c2 = axis_coarse_to_fine(i2, nc[2], nf[2], d2, w2);
                const std::complex<double> v = scale * Fc[(static_cast<std::size_t>(i0) * nc[1] + i1) * nc[2] + i2];
                for (int a = 0; a < c0; ++a)
                {
                    for (int b = 0; b < c1; ++b)
                    {
                        for (int c = 0; c < c2; ++c)
                        {
                            const long idx = (static_cast<long>(d0[a]) * nf[1] + d1[b]) * nf[2] + d2[c];
                            Ff[static_cast<std::size_t>(idx)] += (w0[a] * w1[b] * w2[c]) * v;
                        }
                    }
                }
            }
        }
    }

    // Inverse DFT on the fine grid (unnormalized -> divide by Nf).
    std::vector<double> g = inv_dft_real(Ff, nf);
    const double inv_nf = 1.0 / Nf;
    for (auto& x : g)
        x *= inv_nf;
    return g;
}

std::vector<double> restrict_fft(const UniformGrid& fine, const UniformGrid& coarse, const std::vector<double>& f_fine,
                                 bool periodic)
{
    if (!periodic)
        return restrict_transpose(fine, coarse, f_fine, periodic);
    const int nc[3] = {coarse.n[0], coarse.n[1], coarse.n[2]};
    const int nf[3] = {fine.n[0], fine.n[1], fine.n[2]};
    const long ntot_c = coarse.npts();
    const auto Nf = static_cast<double>(fine.npts());

    // Forward DFT on the fine grid.
    const std::vector<std::complex<double>> Ff = fwd_dft(f_fine, nf);

    // Transpose of the prolong embedding: each coarse mode GATHERS the fine modes
    // it scattered to (same (index,weight) map). Adjointness w.r.t. the grid inner
    // products fixes the overall scalar: with P_{rc} = (1/Nc) Σ E_{m'm} e^{iG'r}
    // e^{-iGc}, R = (w_f/w_c) Pᵀ, and w_f/w_c = Nc/Nf (same box), the coarse field
    // is (1/Nf)·IDFT_coarse(gather(FV)) — i.e. a plain 1/Nf normalization on the
    // unnormalized inverse DFT (NO extra Nf/Nc spectral factor here; that factor
    // lives only on prolong's forward path).
    std::vector<std::complex<double>> Fc(static_cast<std::size_t>(ntot_c), std::complex<double>(0.0, 0.0));
    for (int i0 = 0; i0 < nc[0]; ++i0)
    {
        int d0[2];
        double w0[2];
        const int c0 = axis_coarse_to_fine(i0, nc[0], nf[0], d0, w0);
        for (int i1 = 0; i1 < nc[1]; ++i1)
        {
            int d1[2];
            double w1[2];
            const int c1 = axis_coarse_to_fine(i1, nc[1], nf[1], d1, w1);
            for (int i2 = 0; i2 < nc[2]; ++i2)
            {
                int d2[2];
                double w2[2];
                const int c2 = axis_coarse_to_fine(i2, nc[2], nf[2], d2, w2);
                std::complex<double> acc(0.0, 0.0);
                for (int a = 0; a < c0; ++a)
                {
                    for (int b = 0; b < c1; ++b)
                    {
                        for (int c = 0; c < c2; ++c)
                        {
                            const long idx = (static_cast<long>(d0[a]) * nf[1] + d1[b]) * nf[2] + d2[c];
                            acc += (w0[a] * w1[b] * w2[c]) * Ff[static_cast<std::size_t>(idx)];
                        }
                    }
                }
                Fc[(static_cast<std::size_t>(i0) * nc[1] + i1) * nc[2] + i2] = acc;
            }
        }
    }

    // Inverse DFT on the coarse grid; the adjoint normalization is 1/Nf (see
    // above), NOT the usual 1/Nc, because w_f/w_c = Nc/Nf cancels the 1/Nc.
    std::vector<double> g = inv_dft_real(Fc, nc);
    const double inv_nf = 1.0 / Nf;
    for (auto& x : g)
        x *= inv_nf;
    return g;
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
    std::vector<std::pair<int, int>> pairs; ///< Sorted primitives (ua, ub).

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
                    batch.pairs.emplace_back(ua, ub);
            }
        }
        if (!batch.pairs.empty())
            batches.push_back(std::move(batch));
    }
}

/// Write the products of a batch behind those of the level, as one task.
/// @param cell Index of the image in the cells of the set.
CollintTask expand_batch(const std::vector<PrimRef>& prims, const ProductBatch& batch, int cell, bool wrapped,
                         std::vector<GridProduct>& products)
{
    CollintTask task;
    task.beg = static_cast<int>(products.size());
    for (const auto& [ua, ub] : batch.pairs)
    {
        const PrimRef& A = prims[ua];
        const PrimRef& B = prims[ub];
        GridProduct& prod = products.emplace_back();
        prod.periodic = wrapped;
        prod.p = batch.p;
        prod.k = batch.k;
        prod.ua = ua;
        prod.ub = ub;
        prod.level = batch.level;
        prod.tcell = cell;
        for (int d = 0; d < 3; ++d)
        {
            prod.pc[d] = batch.pc[d];
            prod.ra[d] = batch.ra[d];
            prod.rb[d] = batch.rb[d];
            prod.la[d] = A.l[d];
            prod.lb[d] = B.l[d];
            prod.t[d] = batch.t[d];
        }
        task.lpx = std::max(task.lpx, A.l[0] + B.l[0]);
        task.lpy = std::max(task.lpy, A.l[1] + B.l[1]);
        task.lpz = std::max(task.lpz, A.l[2] + B.l[2]);
        task.Ltot = std::max(task.Ltot, A.l[0] + A.l[1] + A.l[2] + B.l[0] + B.l[1] + B.l[2]);
        task.geom_mag = std::max(task.geom_mag, A.maxc * B.maxc * std::abs(batch.k));
    }
    task.end = static_cast<int>(products.size());
    return task;
}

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

} // namespace

ProductSet build_products(const MultiGrid& mg, const std::vector<GridBasisFunction>& basis, const double L[3],
                          double rel_cutoff, double eps, bool periodic, bool screen_orbitals, bool mt_wrap_products)
{
    // Dropping a whole product discards integrated mass.
    const double product_eps = eps * kProductMassMargin;
    ProductSet ps;
    ps.by_level.resize(mg.levels.size());
    ps.tasks_by_level.resize(mg.levels.size());
    collect_primitives(basis, ps);
    const std::vector<PrimitiveGroup> groups = group_primitives(ps, screen_orbitals, std::sqrt(eps), product_eps);

    // One list per bra group gives one order at any thread count.
    std::vector<std::vector<ProductBatch>> batches_of(groups.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t a = 0; a < groups.size(); ++a)
    {
        const double alpha = ps.prims[groups[a].prims.front()].alpha;
        for (const PrimitiveGroup& b : groups)
        {
            const int level = level_for_exponent(mg, rel_cutoff, alpha + ps.prims[b.prims.front()].alpha);
            pair_groups(ps.prims, groups[a], b, L, periodic, level, screen_orbitals ? 0.0 : product_eps, batches_of[a]);
        }
    }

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
        for (const ProductBatch& batch : batches)
        {
            const int cell = cell_of.at(batch.t);
            CollintTask task = expand_batch(ps.prims, batch, cell, periodic || mt_wrap_products, products);
            if (screen_orbitals)
                task.radius = shared_radius(ps.prims, batch, products[task.beg], eps);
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
/// A function of the accumulator size **only** — the OpenMP thread count must
/// never enter it, or the grouping of summands at a grid point becomes a
/// property of the runtime and the reduction stops being reproducible.
///
/// `block_reduce_chunks` caps the count from a 64 MiB accumulator budget, which
/// on a production grid (CUTOFF 400, ~144³ points ⇒ ~24 MB per accumulator)
/// yields 2 and would strangle parallel width; `kMinScatterChunks` restores the
/// footprint of per-thread buffers at 8 threads. The
/// stated cost: on a node wider than the chunk count, the scatter's effective
/// parallel width is capped there.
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
inline double product_density_weight(const GridProduct& prod, const std::vector<PrimRef>& prims,
                                     const std::vector<PrimContrib>& contribs, int nb, const std::vector<double>& P)
{
    const PrimRef& A = prims[static_cast<std::size_t>(prod.ua)];
    const PrimRef& B = prims[static_cast<std::size_t>(prod.ub)];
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
    return s * prod.k;
}

/// Collocate one shell task, index-filtering monoms whose live weight is below
/// `eps_drop` (no GridProduct copy) so Ltot/radius track live density weight
/// only. `keep_i`/`keep_w` are caller-owned per-thread scratch, grown once per
/// thread. A task that loses nothing takes the contiguous path; the indexed
/// entry point is only paid when the filter actually dropped a monom.
inline void collocate_task_live(const UniformGrid& grid, const std::vector<GridProduct>& prods,
                                const std::vector<double>& wts, const CollintTask& task, double eps_drop,
                                double eps_win, std::vector<int>& keep_i, std::vector<double>& keep_w, double* loc)
{
    const int n = task.end - task.beg;
    if (n <= 0)
        return;
    if (task.radius >= 0)
    {
        internal::collint_collocate_group(grid, prods.data() + task.beg, wts.data() + task.beg, n, task.geom_mag,
                                          eps_win, loc, task.radius);
        return;
    }
    if (static_cast<int>(keep_i.size()) < n)
    {
        keep_i.resize(static_cast<std::size_t>(n));
        keep_w.resize(static_cast<std::size_t>(n));
    }
    int nk = 0;
    double mag = 0.0;
    for (int i = task.beg; i < task.end; ++i)
    {
        const double ww = wts[static_cast<std::size_t>(i)];
        const double aw = std::abs(ww);
        if (aw < eps_drop)
            continue;
        keep_i[static_cast<std::size_t>(nk)] = i;
        keep_w[static_cast<std::size_t>(nk)] = ww;
        mag = std::max(mag, aw);
        ++nk;
    }
    if (nk <= 0)
        return;
    // A zero/NaN mag yields radius 0 and the collint entry points return
    // without writing, so no extra guard is needed here.
    if (nk == n)
    {
        internal::collint_collocate_group(grid, prods.data() + task.beg, wts.data() + task.beg, n, mag, eps_win, loc);
        return;
    }
    internal::collint_collocate_group_idx(grid, prods.data(), keep_i.data(), keep_w.data(), nk, mag, eps_win, loc);
}
} // namespace

std::vector<double> collocate_products(const UniformGrid& grid, const std::vector<GridProduct>& prods,
                                       const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                                       const std::vector<PrimContrib>& contribs, int nb, const std::vector<double>& P,
                                       double eps)
{
    // Drop monoms below eps*margin; size windows at eps*kProductWindowEps.
    // Applying the mass margin to the radius too inflated spheres by
    // ~√log(1/margin).
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    const auto npts = static_cast<std::size_t>(grid.npts());
    std::vector<double> rho(npts, 0.0);
    const long np = static_cast<long>(prods.size());
    const long nt = static_cast<long>(tasks.size());
    // Shell task list (built once in build_products): density weights →
    // task-parallel collocate on contiguous monom ranges (no geometry re-scan,
    // no index packing). Same private-grid reduction as before.
    std::vector<double> wts(static_cast<std::size_t>(np), 0.0);
#pragma omp parallel for schedule(dynamic, 64)
    for (long ip = 0; ip < np; ++ip)
    {
        const GridProduct& prod = prods[static_cast<std::size_t>(ip)];
        wts[static_cast<std::size_t>(ip)] = product_density_weight(prod, prims, contribs, nb, P);
    }
    // One accumulator per *chunk* of the task list, folded in ascending chunk
    // order: both the grouping and the order of summands at a grid point are
    // then a function of `nt` alone, so the result is bitwise identical at any
    // thread count. `schedule(dynamic, 1)` stays legal because which thread
    // runs a chunk no longer enters the arithmetic.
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
        std::vector<int> keep_i;
        std::vector<double> keep_w;
        const long glo = range.begin(c);
        const long ghi = range.end(c);
        for (long g = glo; g < ghi; ++g)
        {
            collocate_task_live(grid, prods, wts, tasks[static_cast<std::size_t>(g)], eps_drop, eps_win, keep_i, keep_w,
                                loc);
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

std::vector<double> integrate_products(const UniformGrid& grid, const std::vector<GridProduct>& prods,
                                       const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                                       const std::vector<PrimContrib>& contribs, int nb,
                                       const std::vector<double>& V_level, double eps)
{
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    std::vector<double> V(nn, 0.0);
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
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c)
    {
        double* Vloc = g_ks_scatter.chunk(c);
        std::vector<double> gacc;
        gacc.reserve(64);
        const long glo = range.begin(c);
        const long ghi = range.end(c);
        for (long g = glo; g < ghi; ++g)
        {
            const CollintTask& task = tasks[static_cast<std::size_t>(g)];
            const int n = task.end - task.beg;
            if (n <= 0)
                continue;
            const double mag =
                integrate_window_mag(grid, V_level, prods[static_cast<std::size_t>(task.beg)], task.geom_mag);
            if (task.radius < 0 && mag < eps_drop)
                continue;
            gacc.resize(static_cast<std::size_t>(n));
            internal::collint_integrate_group(grid, prods.data() + task.beg, n, mag, eps_win, V_level.data(),
                                              gacc.data(), task.radius);
            for (int gi = 0; gi < n; ++gi)
            {
                const double ig = gacc[static_cast<std::size_t>(gi)];
                if (std::abs(ig) < eps_drop)
                    continue;
                const GridProduct& prod = prods[task.beg + gi];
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
    }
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

std::vector<double> collocate_products_cells(const UniformGrid& grid, const std::vector<GridProduct>& prods,
                                             const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
                                             const std::vector<PrimContrib>& contribs, int nb,
                                             const std::vector<std::vector<double>>& D, double eps)
{
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    // `collocate_products` with the density weight resolved per image cell:
    // w = K · Σ D[tcell][μ,ν]·coeff. Shell-task collint (shared pol).
    const auto npts = static_cast<std::size_t>(grid.npts());
    std::vector<double> rho(npts, 0.0);
    const long np = static_cast<long>(prods.size());
    const long nt = static_cast<long>(tasks.size());
    std::vector<double> wts(static_cast<std::size_t>(np), 0.0);
#pragma omp parallel for schedule(dynamic, 64)
    for (long g = 0; g < nt; ++g)
    {
        const auto& task = tasks[g];
        if (task.transposed)
            continue;
        for (int ip = task.beg; ip < task.end; ++ip)
        {
            const auto& prod = prods[ip];
            wts[ip] = product_density_weight(prod, prims, contribs, nb, D[prod.tcell]);
            if (task.transpose_cell >= 0)
            {
                auto swapped = prod;
                std::swap(swapped.ua, swapped.ub);
                wts[ip] += product_density_weight(swapped, prims, contribs, nb, D[task.transpose_cell]);
            }
        }
    }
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
        std::vector<int> keep_i;
        std::vector<double> keep_w;
        for (long g = c; g < nt; g += nc)
        {
            if (!tasks[g].transposed)
            {
                collocate_task_live(grid, prods, wts, tasks[static_cast<std::size_t>(g)], eps_drop, eps_win, keep_i,
                                    keep_w, loc);
            }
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

std::vector<std::vector<double>> integrate_products_cells(
    const UniformGrid& grid, const std::vector<GridProduct>& prods, const std::vector<CollintTask>& tasks,
    const std::vector<PrimRef>& prims, const std::vector<PrimContrib>& contribs, int nb,
    const std::vector<double>& V_level, std::size_t ncells, double eps)
{
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    // KS scatter per image cell; shell-task monom integrate.
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    const std::size_t nnall = nn * ncells;
    std::vector<std::vector<double>> V(ncells, std::vector<double>(nn, 0.0));
    const double w = grid.weight();
    const long nt = static_cast<long>(tasks.size());
    // Stripe diffuse products as in collocate_products_cells and fold the
    // nb²·ncells accumulators in ascending chunk order.
    const device::ChunkedRange range(nt, scatter_chunks(nnall * sizeof(double)));
    const long nc = range.chunks();
    // Concurrent solvers own separate pools. Capture the calling thread's
    // pool by reference so the entire OpenMP team shares that allocation.
    static thread_local FlatChunkPool pool;
    auto& g_ks_cell_scatter = pool;
    g_ks_cell_scatter.prepare_zeroed(nc, nnall);
    // Shell integrals own disjoint product ranges. Let the full team gather
    // them before the memory-limited image scatter, keeping its summation order.
    std::vector<double> integrals(prods.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long g = 0; g < nt; ++g)
    {
        const CollintTask& task = tasks[static_cast<std::size_t>(g)];
        if (task.end <= task.beg || task.transposed)
            continue;
        const double mag =
            integrate_window_mag(grid, V_level, prods[static_cast<std::size_t>(task.beg)], task.geom_mag);
        if (task.radius < 0 && mag < eps_drop)
            continue;
        internal::collint_integrate_group(grid, prods.data() + task.beg, task.end - task.beg, mag, eps_win,
                                          V_level.data(), integrals.data() + task.beg, task.radius);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c)
    {
        double* Vloc = g_ks_cell_scatter.chunk(c);
        for (long g = c; g < nt; g += nc)
        {
            const CollintTask& task = tasks[static_cast<std::size_t>(g)];
            const int n = task.end - task.beg;
            if (n <= 0 || task.transposed)
                continue;
            const double* gacc = integrals.data() + task.beg;
            for (int gi = 0; gi < n; ++gi)
            {
                const GridProduct& prod = prods[task.beg + gi];
                const PrimRef& A = prims[static_cast<std::size_t>(prod.ua)];
                const PrimRef& B = prims[static_cast<std::size_t>(prod.ub)];
                const double sw = prod.k * w * gacc[static_cast<std::size_t>(gi)];
                double* Vcell = Vloc + static_cast<std::size_t>(prod.tcell) * nn;
                for (int i = 0; i < A.cn; ++i)
                {
                    const PrimContrib& ca = contribs[A.cbeg + i];
                    const std::size_t row = static_cast<std::size_t>(ca.mu) * nb;
                    const double cas = ca.coeff * sw;
                    for (int j = 0; j < B.cn; ++j)
                    {
                        const PrimContrib& cb = contribs[B.cbeg + j];
                        const double value = cas * cb.coeff;
                        Vcell[row + static_cast<std::size_t>(cb.mu)] += value;
                        if (task.transpose_cell >= 0)
                            Vloc[task.transpose_cell * nn + static_cast<std::size_t>(cb.mu) * nb + ca.mu] += value;
                    }
                }
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (long kk = 0; kk < static_cast<long>(nnall); ++kk)
    {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_ks_cell_scatter.chunk(c)[static_cast<std::size_t>(kk)];
        V[static_cast<std::size_t>(kk) / nn][static_cast<std::size_t>(kk) % nn] = s;
    }
    return V;
}

// ── Multi-level MAIN product path ─────────────────────────────────────────

std::vector<double> multigrid_collocate_rho(const MultiGrid& mg, const ProductSet& products, int nb,
                                            const std::vector<double>& P, double eps)
{
    if (mg.levels.empty())
        return {};
    std::vector<double> rho(static_cast<std::size_t>(mg.levels[0].npts()), 0.0);
    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        std::vector<double> rho_l = collocate_products(mg.levels[l], products.by_level[l], products.tasks_by_level[l],
                                                       products.prims, products.contribs, nb, P, eps);
        if (l == 0)
        {
            rho = std::move(rho_l);
        }
        else
        {
            const std::vector<double> up = prolong_fft(mg.levels[l], mg.levels[0], rho_l,
                                                       /*spectral*/ true);
            for (std::size_t g = 0; g < rho.size(); ++g)
                rho[g] += up[g];
        }
    }
    return rho;
}

std::vector<double> multigrid_collocate_rho_cells(const MultiGrid& mg, const ProductSet& products, int nb,
                                                  const std::vector<std::vector<double>>& D, double eps)
{
    if (mg.levels.empty())
        return {};
    std::vector<double> rho(static_cast<std::size_t>(mg.levels[0].npts()), 0.0);
    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        std::vector<double> rho_l =
            collocate_products_cells(mg.levels[l], products.by_level[l], products.tasks_by_level[l], products.prims,
                                     products.contribs, nb, D, eps);
        if (l == 0)
        {
            rho = std::move(rho_l);
        }
        else
        {
            const std::vector<double> up = prolong_fft(mg.levels[l], mg.levels[0], rho_l,
                                                       /*spectral*/ true);
            for (std::size_t g = 0; g < rho.size(); ++g)
                rho[g] += up[g];
        }
    }
    return rho;
}

std::vector<double> multigrid_integrate_veff(const MultiGrid& mg, const ProductSet& products, int nb,
                                             const std::vector<double>& veff, double eps)
{
    std::vector<double> V_ks(static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb), 0.0);
    if (mg.levels.empty())
        return V_ks;
    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        std::vector<double> V_l;
        if (l == 0)
        {
            V_l = veff;
        }
        else
        {
            // Exact adjoint of the spectral prolongation used for density.
            V_l = restrict_fft(mg.levels[0], mg.levels[l], veff,
                               /*spectral*/ true);
        }
        const std::vector<double> Vl_ks =
            integrate_products(mg.levels[l], products.by_level[l], products.tasks_by_level[l], products.prims,
                               products.contribs, nb, V_l, eps);
        for (std::size_t kk = 0; kk < V_ks.size(); ++kk)
            V_ks[kk] += Vl_ks[kk];
    }
    return V_ks;
}

std::vector<std::vector<double>> multigrid_integrate_veff_cells(const MultiGrid& mg, const ProductSet& products, int nb,
                                                                const std::vector<double>& veff, double eps)
{
    const std::size_t n_tcells = products.cells.size();
    if (mg.levels.size() == 1)
    {
        return integrate_products_cells(mg.levels.front(), products.by_level.front(), products.tasks_by_level.front(),
                                        products.prims, products.contribs, nb, veff, n_tcells, eps);
    }
    std::vector<std::vector<double>> Vt(
        n_tcells, std::vector<double>(static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb), 0.0));
    if (mg.levels.empty() || n_tcells == 0)
        return Vt;
    for (std::size_t l = 0; l < mg.levels.size(); ++l)
    {
        std::vector<double> V_l;
        if (l == 0)
        {
            V_l = veff;
        }
        else
        {
            V_l = restrict_fft(mg.levels[0], mg.levels[l], veff,
                               /*spectral*/ true);
        }
        const auto Vt_l = integrate_products_cells(mg.levels[l], products.by_level[l], products.tasks_by_level[l],
                                                   products.prims, products.contribs, nb, V_l, n_tcells, eps);
        for (std::size_t c = 0; c < n_tcells; ++c)
        {
            for (std::size_t e = 0; e < Vt[c].size(); ++e)
                Vt[c][e] += Vt_l[c][e];
        }
    }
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
            std::vector<GridProduct> derivatives;
            std::vector<double> integrals;
            auto& accum = partial[static_cast<std::size_t>(chunk)];
            for (long task_index = range.begin(chunk); task_index < range.end(chunk); ++task_index)
            {
                const auto& task = tasks[static_cast<std::size_t>(task_index)];
                const std::span prods(products.by_level[level].data() + task.beg, task.end - task.beg);
                double magnitude = 0;
                for (const GridProduct& prod : prods)
                {
                    const double weight =
                        std::abs(product_density_weight(prod, products.prims, products.contribs, nb, density(prod)));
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
    if (D.size() != products.cells.size() || std::ranges::any_of(D, [nn](const auto& row) { return row.size() != nn; }))
        throw std::invalid_argument("Product center gradient: incompatible Bloch density stack");
    return product_center_gradient(
        mg, products, nb, [&](const GridProduct& prod) -> const auto& { return D[prod.tcell]; }, potential, basis_atoms,
        n_atoms, eps);
}
} // namespace internal

} // namespace ATV::cpu::gpw
