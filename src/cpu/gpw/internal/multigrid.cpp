/// @file src/cpu/gpw/internal/multigrid.cpp
/// @brief Implementation of the CP2K-style CUTOFF/REL_CUTOFF multigrid helpers
///        (see multigrid.h). Level construction, exponent->level assignment, and
///        the adjoint trilinear prolong/restrict transfer operators.

#include "atomiverse/cpu/gpw/internal/multigrid.h"

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include <xsimd/xsimd.hpp>

#include "atomiverse/cpu/gpw/internal/fft_cache.h"

#include <omp.h>

namespace ATV {
namespace cpu {
namespace gpw {

MultiGrid make_multigrid(const double cell_abc[3], double cutoff_ry, int ngrids,
                         double progression_factor,
                         std::span<const double> subgrid_cutoffs_ry,
                         bool commensurate) {
    if (ngrids < 1)
        throw std::invalid_argument("GPW ngrids must be at least 1");
    if (commensurate) {
        if (!subgrid_cutoffs_ry.empty())
            throw std::invalid_argument(
                "GPW commensurate grids cannot have explicit cutoffs");
        auto grid = make_uniform_grid(cell_abc, cutoff_ry, ngrids);
        MultiGrid mg;
        for (int level = 0; level < ngrids; ++level) {
            mg.levels.push_back(grid);
            mg.level_cutoff_ry.push_back(cutoff_ry);
            for (int& n : grid.n)
                n /= 2;
            cutoff_ry /= 4;
        }
        return mg;
    }
    if (!subgrid_cutoffs_ry.empty()
        && subgrid_cutoffs_ry.size() != static_cast<std::size_t>(ngrids - 1))
        throw std::invalid_argument(
            "GPW explicit subgrid cutoffs must supply ngrids - 1 values");
    if (subgrid_cutoffs_ry.empty()
        && (!std::isfinite(progression_factor)
            || (ngrids > 1 && progression_factor <= 1.0)))
        throw std::invalid_argument("GPW progression_factor must be finite and "
                                    "exceed 1 for multiple levels");
    MultiGrid mg;
    double cutoff = cutoff_ry;
    for (int level = 0; level < ngrids; ++level) {
        if (!(std::isfinite(cutoff) && cutoff > 0.0))
            throw std::invalid_argument(
                "GPW grid cutoff must be finite and positive");
        if (level > 0 && cutoff >= mg.level_cutoff_ry.back())
            throw std::invalid_argument(
                "GPW grid cutoffs must be strictly decreasing");
        mg.levels.push_back(make_uniform_grid(cell_abc, cutoff));
        mg.level_cutoff_ry.push_back(cutoff);
        if (level + 1 < ngrids)
            cutoff = subgrid_cutoffs_ry.empty() ? cutoff / progression_factor
                                                : subgrid_cutoffs_ry[level];
    }
    return mg;
}

namespace {
int level_for_exponent(const MultiGrid& mg, double rel_cutoff,
                       double exponent) {
    // CP2K gaussian_gridlevel adds 1e-6 Hartree to each candidate cutoff.
    constexpr double cutoff_tolerance_ry = 2e-6;
    const double need_ry = rel_cutoff * std::abs(exponent);
    for (int level = static_cast<int>(mg.levels.size()) - 1; level > 0;
         --level) {
        if (mg.level_cutoff_ry[level] + cutoff_tolerance_ry >= need_ry)
            return level;
    }
    return 0;
}
} // namespace

std::vector<int> assign_levels(const MultiGrid& mg,
                               const std::vector<GridBasisFunction>& basis,
                               double rel_cutoff) {
    std::vector<int> level(basis.size(), 0);
    if (mg.levels.size() <= 1)
        return level;
    // REL_CUTOFF calibrates the required cutoff for unit exponent.
    // A basis function goes on the COARSEST level whose cutoff still meets the
    // need of its SHARPEST primitive (so the function is never under-resolved).
    for (std::size_t u = 0; u < basis.size(); ++u) {
        double amax = 0.0;
        for (const auto& p : basis[u])
            amax = std::max(amax, p.alpha);
        level[u] = level_for_exponent(mg, rel_cutoff, amax);
    }
    return level;
}

namespace {
// Periodic wrap of an integer grid index into [0, n).
inline int wrap(int i, int n) {
    i %= n;
    return i < 0 ? i + n : i;
}
} // namespace

std::vector<double> prolong_trilinear(const UniformGrid& coarse,
                                      const UniformGrid& fine,
                                      const std::vector<double>& f_coarse,
                                      bool periodic) {
    std::vector<double> out(static_cast<std::size_t>(fine.npts()), 0.0);
    const int cn0 = coarse.n[0], cn1 = coarse.n[1], cn2 = coarse.n[2];
    const double cstep0 = coarse.L[0] / cn0, cstep1 = coarse.L[1] / cn1,
                 cstep2 = coarse.L[2] / cn2;
#pragma omp parallel for schedule(static)
    for (long g = 0; g < fine.npts(); ++g) {
        double r[3];
        fine.point(g, r);
        // Fractional position in coarse-grid index space.
        double fx = (r[0] - coarse.origin[0]) / cstep0;
        double fy = (r[1] - coarse.origin[1]) / cstep1;
        double fz = (r[2] - coarse.origin[2]) / cstep2;
        int i0 = static_cast<int>(std::floor(fx));
        int j0 = static_cast<int>(std::floor(fy));
        int k0 = static_cast<int>(std::floor(fz));
        double tx = fx - i0, ty = fy - j0, tz = fz - k0;
        double val = 0.0;
        for (int di = 0; di < 2; ++di)
            for (int dj = 0; dj < 2; ++dj)
                for (int dk = 0; dk < 2; ++dk) {
                    const double w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty)
                                     * (dk ? tz : 1 - tz);
                    int ci = periodic ? wrap(i0 + di, cn0)
                                      : std::clamp(i0 + di, 0, cn0 - 1);
                    int cj = periodic ? wrap(j0 + dj, cn1)
                                      : std::clamp(j0 + dj, 0, cn1 - 1);
                    int ck = periodic ? wrap(k0 + dk, cn2)
                                      : std::clamp(k0 + dk, 0, cn2 - 1);
                    const long ci_lin =
                        (static_cast<long>(ci) * cn1 + cj) * cn2 + ck;
                    val += w * f_coarse[static_cast<std::size_t>(ci_lin)];
                }
        out[static_cast<std::size_t>(g)] = val;
    }
    return out;
}

std::vector<double> restrict_transpose(const UniformGrid& fine,
                                       const UniformGrid& coarse,
                                       const std::vector<double>& f_fine,
                                       bool periodic) {
    // Exact transpose of prolong_trilinear, times the per-point volume ratio so
    // the operator is the adjoint w.r.t. the grid integration inner products:
    // sum_fine w_f V_f (P g)_f = sum_coarse w_c (R V)_c g_c.
    std::vector<double> out(static_cast<std::size_t>(coarse.npts()), 0.0);
    const int cn0 = coarse.n[0], cn1 = coarse.n[1], cn2 = coarse.n[2];
    const double cstep0 = coarse.L[0] / cn0, cstep1 = coarse.L[1] / cn1,
                 cstep2 = coarse.L[2] / cn2;
    const double vol_ratio = fine.weight() / coarse.weight();
    // Serial scatter (atomic adds would dominate); coarse grids are small.
    for (long g = 0; g < fine.npts(); ++g) {
        double r[3];
        fine.point(g, r);
        double fx = (r[0] - coarse.origin[0]) / cstep0;
        double fy = (r[1] - coarse.origin[1]) / cstep1;
        double fz = (r[2] - coarse.origin[2]) / cstep2;
        int i0 = static_cast<int>(std::floor(fx));
        int j0 = static_cast<int>(std::floor(fy));
        int k0 = static_cast<int>(std::floor(fz));
        double tx = fx - i0, ty = fy - j0, tz = fz - k0;
        const double vf = f_fine[static_cast<std::size_t>(g)] * vol_ratio;
        for (int di = 0; di < 2; ++di)
            for (int dj = 0; dj < 2; ++dj)
                for (int dk = 0; dk < 2; ++dk) {
                    const double w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty)
                                     * (dk ? tz : 1 - tz);
                    int ci = periodic ? wrap(i0 + di, cn0)
                                      : std::clamp(i0 + di, 0, cn0 - 1);
                    int cj = periodic ? wrap(j0 + dj, cn1)
                                      : std::clamp(j0 + dj, 0, cn1 - 1);
                    int ck = periodic ? wrap(k0 + dk, cn2)
                                      : std::clamp(k0 + dk, 0, cn2 - 1);
                    const long ci_lin =
                        (static_cast<long>(ci) * cn1 + cj) * cn2 + ck;
                    out[static_cast<std::size_t>(ci_lin)] += w * vf;
                }
    }
    return out;
}

namespace {

// Forward complex DFT (FFTW c2c, FFTW_FORWARD: F(m) = Σ_r f(r) e^{-iG·r}) of a
// real field laid out as nx*ny*nz row-major (z fastest). Plans + scratch are
// cached by grid shape (see fft_cache.h).
std::vector<std::complex<double>> fwd_dft(const std::vector<double>& f,
                                          const int n[3]) {
    C2cFft& fft = C2cFft::for_shape(n[0], n[1], n[2]);
    const long ntot = fft.ntot();
    fftw_complex* in = fft.in();
    fftw_complex* out = fft.out();
    for (long i = 0; i < ntot; ++i) {
        in[i][0] = f[static_cast<std::size_t>(i)];
        in[i][1] = 0.0;
    }
    fft.execute_fwd();
    std::vector<std::complex<double>> F(static_cast<std::size_t>(ntot));
    for (long i = 0; i < ntot; ++i)
        F[static_cast<std::size_t>(i)] = {out[i][0], out[i][1]};
    return F;
}

// Inverse complex DFT (FFTW c2c, FFTW_BACKWARD: g(r) = Σ_m F(m) e^{+iG·r}); FFTW
// does NOT normalize, so this returns the UNnormalized sum (caller divides by N).
// Returns the real part (the spectra here are Hermitian by construction).
std::vector<double> inv_dft_real(const std::vector<std::complex<double>>& F,
                                 const int n[3]) {
    C2cFft& fft = C2cFft::for_shape(n[0], n[1], n[2]);
    const long ntot = fft.ntot();
    fftw_complex* in = fft.in();
    fftw_complex* out = fft.out();
    for (long i = 0; i < ntot; ++i) {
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
inline int axis_coarse_to_fine(int ic, int nc, int nf, int dst[2],
                               double wt[2]) {
    const int m = (ic <= nc / 2) ? ic : ic - nc; // signed coarse frequency
    if (nc % 2 == 0 && ic == nc / 2 && nf > nc) {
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

std::vector<double> prolong_fft(const UniformGrid& coarse,
                                const UniformGrid& fine,
                                const std::vector<double>& f_coarse,
                                bool periodic) {
    if (!periodic)
        return prolong_trilinear(coarse, fine, f_coarse, periodic);
    const int nc[3] = {coarse.n[0], coarse.n[1], coarse.n[2]};
    const int nf[3] = {fine.n[0], fine.n[1], fine.n[2]};
    const long ntot_f = fine.npts();
    const double Nc = static_cast<double>(coarse.npts());
    const double Nf = static_cast<double>(ntot_f);

    // Forward DFT on the coarse grid.
    const std::vector<std::complex<double>> Fc = fwd_dft(f_coarse, nc);

    // Embed each coarse mode into the fine spectrum at the same physical
    // frequency, scaled by Nf/Nc so values (and ∫) are preserved on inversion.
    std::vector<std::complex<double>> Ff(static_cast<std::size_t>(ntot_f),
                                         std::complex<double>(0.0, 0.0));
    const double scale = Nf / Nc;
    for (int i0 = 0; i0 < nc[0]; ++i0) {
        int d0[2];
        double w0[2];
        const int c0 = axis_coarse_to_fine(i0, nc[0], nf[0], d0, w0);
        for (int i1 = 0; i1 < nc[1]; ++i1) {
            int d1[2];
            double w1[2];
            const int c1 = axis_coarse_to_fine(i1, nc[1], nf[1], d1, w1);
            for (int i2 = 0; i2 < nc[2]; ++i2) {
                int d2[2];
                double w2[2];
                const int c2 = axis_coarse_to_fine(i2, nc[2], nf[2], d2, w2);
                const std::complex<double> v =
                    scale
                    * Fc[(static_cast<std::size_t>(i0) * nc[1] + i1) * nc[2]
                         + i2];
                for (int a = 0; a < c0; ++a)
                    for (int b = 0; b < c1; ++b)
                        for (int c = 0; c < c2; ++c) {
                            const long idx =
                                (static_cast<long>(d0[a]) * nf[1] + d1[b])
                                    * nf[2]
                                + d2[c];
                            Ff[static_cast<std::size_t>(idx)] +=
                                (w0[a] * w1[b] * w2[c]) * v;
                        }
            }
        }
    }

    // Inverse DFT on the fine grid (FFTW unnormalized -> divide by Nf).
    std::vector<double> g = inv_dft_real(Ff, nf);
    const double inv_nf = 1.0 / Nf;
    for (auto& x : g)
        x *= inv_nf;
    return g;
}

std::vector<double> restrict_fft(const UniformGrid& fine,
                                 const UniformGrid& coarse,
                                 const std::vector<double>& f_fine,
                                 bool periodic) {
    if (!periodic)
        return restrict_transpose(fine, coarse, f_fine, periodic);
    const int nc[3] = {coarse.n[0], coarse.n[1], coarse.n[2]};
    const int nf[3] = {fine.n[0], fine.n[1], fine.n[2]};
    const long ntot_c = coarse.npts();
    const double Nc = static_cast<double>(ntot_c);
    const double Nf = static_cast<double>(fine.npts());

    // Forward DFT on the fine grid.
    const std::vector<std::complex<double>> Ff = fwd_dft(f_fine, nf);

    // Transpose of the prolong embedding: each coarse mode GATHERS the fine modes
    // it scattered to (same (index,weight) map). Adjointness w.r.t. the grid inner
    // products fixes the overall scalar: with P_{rc} = (1/Nc) Σ E_{m'm} e^{iG'r}
    // e^{-iGc}, R = (w_f/w_c) Pᵀ, and w_f/w_c = Nc/Nf (same box), the coarse field
    // is (1/Nf)·IDFT_coarse(gather(FV)) — i.e. a plain 1/Nf normalization on the
    // unnormalized inverse DFT (NO extra Nf/Nc spectral factor here; that factor
    // lives only on prolong's forward path).
    std::vector<std::complex<double>> Fc(static_cast<std::size_t>(ntot_c),
                                         std::complex<double>(0.0, 0.0));
    for (int i0 = 0; i0 < nc[0]; ++i0) {
        int d0[2];
        double w0[2];
        const int c0 = axis_coarse_to_fine(i0, nc[0], nf[0], d0, w0);
        for (int i1 = 0; i1 < nc[1]; ++i1) {
            int d1[2];
            double w1[2];
            const int c1 = axis_coarse_to_fine(i1, nc[1], nf[1], d1, w1);
            for (int i2 = 0; i2 < nc[2]; ++i2) {
                int d2[2];
                double w2[2];
                const int c2 = axis_coarse_to_fine(i2, nc[2], nf[2], d2, w2);
                std::complex<double> acc(0.0, 0.0);
                for (int a = 0; a < c0; ++a)
                    for (int b = 0; b < c1; ++b)
                        for (int c = 0; c < c2; ++c) {
                            const long idx =
                                (static_cast<long>(d0[a]) * nf[1] + d1[b])
                                    * nf[2]
                                + d2[c];
                            acc += (w0[a] * w1[b] * w2[c])
                                   * Ff[static_cast<std::size_t>(idx)];
                        }
                Fc[(static_cast<std::size_t>(i0) * nc[1] + i1) * nc[2] + i2] =
                    acc;
            }
        }
    }

    // Inverse DFT on the coarse grid; the adjoint normalization is 1/Nf (see
    // above), NOT the usual 1/Nc, because w_f/w_c = Nc/Nf cancels the 1/Nc.
    std::vector<double> g = inv_dft_real(Fc, nc);
    const double inv_nf = 1.0 / Nf;
    for (auto& x : g)
        x *= inv_nf;
    (void)Nc;
    return g;
}

namespace {

// Derived screen threshold for the PRODUCT path. The caller's eps
// (eps_default) is a per-point VALUE threshold — the compact single-grid path
// drops individual grid-point values below it, so its density bias stays
// ~eps. The product path instead drops WHOLE products (build pair drop,
// per-iteration weight drop) and truncates windows, discarding INTEGRATED
// mass up to (π/p)^{3/2} ≈ 70× the value threshold per diffuse MOLOPT
// product — and a periodic cell holds thousands of image pairs sitting at
// threshold. Without the margin the collocated density loses charge:
// periodic Si bct DZVP-MOLOPT at 95 Ry lost 0.090 of 16 e⁻ at eps 1e-7,
// shifting the SCF energy 4.1e-2 Ha off the single-grid path; at eps·1e-4
// the gap is 3.5e-5 Ha — the same order as the single grid's own eps
// sensitivity (gpw-multigrid-kpoints, 2026-07-31).
constexpr double kProductMassMargin = 1e-4;

// Window eps factor applied to every collocate/integrate entry point. The
// radius is refined from max|cxyz| after the cab expand (collint), so a looser
// window than bare eps is pin-safe and shrinks work where the mag-only radius
// previously oversized the sphere. 2e-2 keeps energy within the historical pin
// class; 1e-1 broke SCF — do not raise without an FD check.
constexpr double kProductWindowEps = 2e-2;

// Radius [Bohr] beyond which |gw·r^(la+lb)·exp(-p r²)| < eps for a product
// Gaussian. Same fixed-point root as basis_function_radius, with the combined
// polynomial order L = |la|+|lb| and prefactor magnitude |gw|.
double product_radius(double gw, double p, int Ltot, double eps) {
    if (gw == 0.0 || p <= 0.0)
        return 0.0;
    const double leps = std::log(eps);
    const double lc = std::log(std::abs(gw));
    double r2 = std::max(0.0, (lc - leps) / p);
    for (int it = 0; it < 3; ++it) {
        const double r = std::sqrt(std::max(r2, 1e-12));
        r2 = std::max(0.0, (lc + Ltot * std::log(r) - leps) / p);
    }
    return std::sqrt(r2);
}

} // namespace

ProductSet build_products(const MultiGrid& mg,
                          const std::vector<GridBasisFunction>& basis,
                          const double L[3], double rel_cutoff, double eps,
                          bool periodic, bool screen_orbitals) {
    const double orbital_eps = std::sqrt(eps);
    const double density_eps = eps;
    eps *= kProductMassMargin; // whole-product drops discard integrated mass
    const int nb = static_cast<int>(basis.size());
    const int nlev = static_cast<int>(mg.levels.size());

    ProductSet ps;
    ps.by_level.resize(static_cast<std::size_t>(nlev));
    ps.tasks_by_level.resize(static_cast<std::size_t>(nlev));

    // ---- 1. Deduplicate cartesian primitives + flat contrib packing --------
    // Each spherical basis function μ is stored as its real-solid-harmonic
    // cartesian expansion, so the SAME (α, center, l) primitive recurs across the
    // shell (e.g. x² in both d_z² and d_x²-y²). Collapse to UNIQUE cartesian
    // primitives, each tagged with the (μ, coeff) spherical functions it feeds, so
    // a product between two unique primitives is collocated ONCE and scattered to
    // all contributor (μ,ν) pairs — no per-monomial window recompute, no sort.
    struct PrimKey {
        double a, cx, cy, cz;
        int lx, ly, lz;
        bool operator==(const PrimKey& o) const {
            return a == o.a && cx == o.cx && cy == o.cy && cz == o.cz
                   && lx == o.lx && ly == o.ly && lz == o.lz;
        }
    };
    struct KeyHash {
        std::size_t operator()(const PrimKey& k) const {
            std::size_t h = std::hash<double>()(k.a);
            auto mix = [&h](std::size_t x) {
                h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            };
            mix(std::hash<double>()(k.cx));
            mix(std::hash<double>()(k.cy));
            mix(std::hash<double>()(k.cz));
            mix(std::hash<int>()(k.lx));
            mix(std::hash<int>()(k.ly));
            mix(std::hash<int>()(k.lz));
            return h;
        }
    };
    // Single scan: unique prims + (prim, contrib) pairs; then exclusive-scan
    // pack into a flat contrib pool (no vector-of-vectors churn).
    std::unordered_map<PrimKey, int, KeyHash> uniq;
    std::vector<int> raw_prim;
    std::vector<PrimContrib> raw_contribs;
    raw_prim.reserve(static_cast<std::size_t>(nb) * 4);
    raw_contribs.reserve(static_cast<std::size_t>(nb) * 4);
    for (int mu = 0; mu < nb; ++mu) {
        for (const auto& p : basis[static_cast<std::size_t>(mu)]) {
            if (p.coeff == 0.0)
                continue;
            PrimKey key{p.alpha, p.center[0], p.center[1], p.center[2],
                        p.l[0],  p.l[1],      p.l[2]};
            auto it = uniq.find(key);
            int pi;
            if (it == uniq.end()) {
                pi = static_cast<int>(ps.prims.size());
                PrimRef pr;
                pr.alpha = p.alpha;
                for (int d = 0; d < 3; ++d) {
                    pr.center[d] = p.center[d];
                    pr.l[d] = p.l[d];
                }
                ps.prims.push_back(pr);
                uniq.emplace(key, pi);
            } else {
                pi = it->second;
            }
            raw_prim.push_back(pi);
            raw_contribs.push_back({mu, p.coeff});
        }
    }
    {
        const int nprim_tmp = static_cast<int>(ps.prims.size());
        std::vector<int> contrib_count(static_cast<std::size_t>(nprim_tmp), 0);
        for (int pi : raw_prim)
            ++contrib_count[static_cast<std::size_t>(pi)];
        int total_c = 0;
        for (int pi = 0; pi < nprim_tmp; ++pi) {
            PrimRef& pr = ps.prims[static_cast<std::size_t>(pi)];
            pr.cbeg = total_c;
            pr.cn = contrib_count[static_cast<std::size_t>(pi)];
            total_c += pr.cn;
            contrib_count[static_cast<std::size_t>(pi)] = 0; // fill cursor
        }
        ps.contribs.resize(static_cast<std::size_t>(total_c));
        for (std::size_t i = 0; i < raw_contribs.size(); ++i) {
            const int pi = raw_prim[i];
            PrimRef& pr = ps.prims[static_cast<std::size_t>(pi)];
            const int slot =
                pr.cbeg + contrib_count[static_cast<std::size_t>(pi)]++;
            ps.contribs[static_cast<std::size_t>(slot)] = raw_contribs[i];
        }
    }
    const int nprim = static_cast<int>(ps.prims.size());
    // Per-prim max|coeff| (build screen) and support radius.
    std::vector<double> prad(static_cast<std::size_t>(nprim), 0.0);
    for (int pi = 0; pi < nprim; ++pi) {
        PrimRef& pr = ps.prims[static_cast<std::size_t>(pi)];
        double mc = 0.0;
        for (int k = 0; k < pr.cn; ++k)
            mc = std::max(
                mc,
                std::abs(
                    ps.contribs[static_cast<std::size_t>(pr.cbeg + k)].coeff));
        pr.maxc = mc;
        const int Lsum = pr.l[0] + pr.l[1] + pr.l[2];
        prad[static_cast<std::size_t>(pi)] =
            screen_orbitals ? internal::gaussian_tail_radius(mc, pr.alpha, Lsum,
                                                             orbital_eps)
                            : product_radius(mc, pr.alpha, Lsum, eps);
    }

    // ---- 1b. Group monoms that share collint geometry (α, center) -----------
    // Shell expansions (s/p/d/…) share (α, r) across cartesiens; collint batches
    // already group monoms with identical p/ra/rb/pc. Pairing at this coarser
    // grain computes K, pc, image bounds ONCE per geometry pair instead of once
    // per monom pair (~avg group size × fewer exp on the MG twin).
    struct GeomKey {
        double a, cx, cy, cz;
        bool operator==(const GeomKey& o) const {
            return a == o.a && cx == o.cx && cy == o.cy && cz == o.cz;
        }
    };
    struct GeomKeyHash {
        std::size_t operator()(const GeomKey& k) const {
            std::size_t h = std::hash<double>()(k.a);
            auto mix = [&h](std::size_t x) {
                h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            };
            mix(std::hash<double>()(k.cx));
            mix(std::hash<double>()(k.cy));
            mix(std::hash<double>()(k.cz));
            return h;
        }
    };
    std::unordered_map<GeomKey, int, GeomKeyHash> geom_of;
    std::vector<std::vector<int>> monoms; // prim indices per geometry, sorted
    monoms.reserve(static_cast<std::size_t>(nprim));
    for (int pi = 0; pi < nprim; ++pi) {
        const PrimRef& pr = ps.prims[static_cast<std::size_t>(pi)];
        GeomKey gk{pr.alpha, pr.center[0], pr.center[1], pr.center[2]};
        auto it = geom_of.find(gk);
        int gi;
        if (it == geom_of.end()) {
            gi = static_cast<int>(monoms.size());
            monoms.emplace_back();
            geom_of.emplace(gk, gi);
        } else {
            gi = it->second;
        }
        monoms[static_cast<std::size_t>(gi)].push_back(pi);
    }
    const int ngeom = static_cast<int>(monoms.size());
    for (auto& m : monoms)
        std::sort(m.begin(), m.end()); // deterministic monom order (prim index)
    std::vector<double> geom_max_prad(static_cast<std::size_t>(ngeom), 0.0);
    std::vector<double> geom_max_mc(static_cast<std::size_t>(ngeom), 0.0);
    for (int gi = 0; gi < ngeom; ++gi) {
        double rp = 0.0, mc = 0.0;
        for (int pi : monoms[static_cast<std::size_t>(gi)]) {
            rp = std::max(rp, prad[static_cast<std::size_t>(pi)]);
            mc = std::max(mc, ps.prims[static_cast<std::size_t>(pi)].maxc);
        }
        geom_max_prad[static_cast<std::size_t>(gi)] = rp;
        geom_max_mc[static_cast<std::size_t>(gi)] = mc;
    }

    // Compact monom-pair payload for a geometry batch (shared p/ra/rb/pc/k/t).
    // Sorting ~N/〈group〉 batch keys then expanding is far cheaper than sorting
    // every GridProduct (~140 B) through collint_geom_less.
    struct GeomBatch {
        double p = 0.0;
        double k = 0.0;
        double pc[3] = {0, 0, 0};
        double ra[3] = {0, 0, 0};
        double rb[3] = {0, 0, 0};
        int t[3] = {0, 0, 0};
        int level = 0;
        std::vector<std::pair<int, int>> monoms; // (ua, ub)
    };

    // ---- 2. Geometry-pair products (bra-geom buckets for OpenMP determinism) -
    // One bucket PER BRA GEOMETRY, not per thread: concatenating in ascending
    // `ga` gives one canonical list at any thread count (same contract as the
    // previous per-`ua` buckets).
    std::vector<std::vector<GeomBatch>> per_bra_geom(
        static_cast<std::size_t>(ngeom));

#pragma omp parallel for schedule(dynamic, 1)
    for (int ga = 0; ga < ngeom; ++ga) {
        auto& batches = per_bra_geom[static_cast<std::size_t>(ga)];
        const auto& mon_a = monoms[static_cast<std::size_t>(ga)];
        const PrimRef& A0 = ps.prims[static_cast<std::size_t>(mon_a.front())];
        const double pa = A0.alpha;
        const double ra0[3] = {A0.center[0], A0.center[1], A0.center[2]};
        const double prad_a = geom_max_prad[static_cast<std::size_t>(ga)];
        const double mc_a = geom_max_mc[static_cast<std::size_t>(ga)];

        for (int gb = 0; gb < ngeom; ++gb) {
            const auto& mon_b = monoms[static_cast<std::size_t>(gb)];
            const PrimRef& B0 =
                ps.prims[static_cast<std::size_t>(mon_b.front())];
            const double pb = B0.alpha;
            const double p = pa + pb;
            const double reach =
                prad_a + geom_max_prad[static_cast<std::size_t>(gb)];
            const double mc_pair =
                mc_a * geom_max_mc[static_cast<std::size_t>(gb)];
            // Image shifts of the KET geom (B); the bra A stays home (mirrors
            // the Γ-point cross-image product Σ_T φ_A φ_B(·−T)).
            int m[3] = {0, 0, 0};
            if (periodic)
                for (int d = 0; d < 3; ++d)
                    m[d] =
                        (L[d] > 0.0)
                            ? static_cast<int>(std::ceil(reach / L[d] - 1e-12))
                            : 0;
            const int lev = level_for_exponent(mg, rel_cutoff, p);
            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        const double tL[3] = {tx * L[0], ty * L[1], tz * L[2]};
                        const double sx = ra0[0] - B0.center[0] - tL[0];
                        const double sy = ra0[1] - B0.center[1] - tL[1];
                        const double sz = ra0[2] - B0.center[2] - tL[2];
                        if (sx * sx + sy * sy + sz * sz > reach * reach)
                            continue;
                        double rb[3], dpq2 = 0.0, P[3];
                        for (int d = 0; d < 3; ++d) {
                            rb[d] = B0.center[d] + tL[d];
                            const double diff = ra0[d] - rb[d];
                            dpq2 += diff * diff;
                            P[d] = (pa * ra0[d] + pb * rb[d]) / p;
                        }
                        const double K = std::exp(-pa * pb / p * dpq2);
                        // Whole-geometry screen: if the strongest monom pair
                        // dies, every monom of this (ga,gb,T) dies.
                        if (!screen_orbitals && mc_pair * K < eps)
                            continue;
                        GeomBatch batch;
                        batch.p = p;
                        batch.k = K;
                        batch.level = lev;
                        batch.t[0] = tx;
                        batch.t[1] = ty;
                        batch.t[2] = tz;
                        for (int d = 0; d < 3; ++d) {
                            batch.pc[d] = P[d];
                            batch.ra[d] = ra0[d];
                            batch.rb[d] = rb[d];
                        }
                        batch.monoms.reserve(mon_a.size() * mon_b.size());
                        for (int ua : mon_a) {
                            const double mca =
                                ps.prims[static_cast<std::size_t>(ua)].maxc;
                            for (int ub : mon_b) {
                                const double mcb =
                                    ps.prims[static_cast<std::size_t>(ub)].maxc;
                                if (!screen_orbitals && mca * mcb * K < eps)
                                    continue;
                                batch.monoms.emplace_back(ua, ub);
                            }
                        }
                        if (!batch.monoms.empty())
                            batches.push_back(std::move(batch));
                    }
        }
    }

    // ---- 3. Merge bra-geom batches → per-level batch lists, sort, expand ----
    std::vector<std::vector<GeomBatch>> batches_by_level(
        static_cast<std::size_t>(nlev));
    for (auto& bra : per_bra_geom)
        for (auto& b : bra)
            batches_by_level[static_cast<std::size_t>(b.level)].push_back(
                std::move(b));

    // Geometry order for collint linear-scan batching: sort batch keys only.
    auto batch_less = [](const GeomBatch& a, const GeomBatch& b) {
        if (a.p != b.p)
            return a.p < b.p;
        for (int d = 0; d < 3; ++d)
            if (a.pc[d] != b.pc[d])
                return a.pc[d] < b.pc[d];
        for (int d = 0; d < 3; ++d)
            if (a.ra[d] != b.ra[d])
                return a.ra[d] < b.ra[d];
        for (int d = 0; d < 3; ++d)
            if (a.rb[d] != b.rb[d])
                return a.rb[d] < b.rb[d];
        // Stable tie-break on image cell (matches previous t-then-monom order
        // only after monom expand; cells with equal geometry are rare).
        for (int d = 0; d < 3; ++d)
            if (a.t[d] != b.t[d])
                return a.t[d] < b.t[d];
        return false;
    };

    // Collect unique image cells from batch keys (≪ product count).
    std::map<std::array<int, 3>, int> cell_of;
    for (const auto& lev : batches_by_level)
        for (const auto& b : lev)
            cell_of.emplace(std::array<int, 3>{b.t[0], b.t[1], b.t[2]}, 0);
    ps.cells.reserve(cell_of.size());
    for (auto& [tvec, idx] : cell_of) {
        idx = static_cast<int>(ps.cells.size());
        ps.cells.push_back(tvec);
    }

    for (int l = 0; l < nlev; ++l) {
        auto& batches = batches_by_level[static_cast<std::size_t>(l)];
        std::sort(batches.begin(), batches.end(), batch_less);
        std::size_t nprod = 0;
        for (const auto& b : batches)
            nprod += b.monoms.size();
        auto& dst = ps.by_level[static_cast<std::size_t>(l)];
        auto& tasks = ps.tasks_by_level[static_cast<std::size_t>(l)];
        dst.resize(nprod);
        tasks.reserve(batches.size());
        std::size_t w = 0;
        for (const auto& b : batches) {
            const int tcell =
                cell_of.at(std::array<int, 3>{b.t[0], b.t[1], b.t[2]});
            // One CollintTask per geometry batch: contiguous monoms share
            // pol / monom table (CP2K shell-prim task grain).
            CollintTask task;
            int la = 0, lb = 0;
            task.beg = static_cast<int>(w);
            if (screen_orbitals && periodic) {
                // The reverse pair at -T is a translated copy. Fold both
                // weights into one traversal and scatter its transpose.
                // Keep both tasks for the distinct bra-center derivatives.
                const int reverse = cell_of.at({-b.t[0], -b.t[1], -b.t[2]});
                const auto [u, v] = b.monoms.front();
                if (tcell != reverse || u != v) {
                    task.transposed =
                        tcell != reverse ? tcell > reverse : u > v;
                    task.transpose_cell = reverse;
                }
            }
            // Monoms already sorted by (ua, ub) because mon_a/mon_b were sorted
            // and the nested loop is lexicographic — matches the old
            // (ua,ub,la,lb) tie-break (la/lb determined by ua/ub).
            for (const auto& [ua, ub] : b.monoms) {
                const PrimRef& A = ps.prims[static_cast<std::size_t>(ua)];
                const PrimRef& B = ps.prims[static_cast<std::size_t>(ub)];
                GridProduct& prod = dst[w++];
                prod.p = b.p;
                prod.k = b.k;
                prod.ua = ua;
                prod.ub = ub;
                prod.level = l;
                prod.tcell = tcell;
                for (int d = 0; d < 3; ++d) {
                    prod.pc[d] = b.pc[d];
                    prod.ra[d] = b.ra[d];
                    prod.rb[d] = b.rb[d];
                    prod.la[d] = A.l[d];
                    prod.lb[d] = B.l[d];
                    prod.t[d] = b.t[d];
                }
                la = std::max(la, A.l[0] + A.l[1] + A.l[2]);
                lb = std::max(lb, B.l[0] + B.l[1] + B.l[2]);
                task.lpx = std::max(task.lpx, A.l[0] + B.l[0]);
                task.lpy = std::max(task.lpy, A.l[1] + B.l[1]);
                task.lpz = std::max(task.lpz, A.l[2] + B.l[2]);
                const int Lsum =
                    A.l[0] + A.l[1] + A.l[2] + B.l[0] + B.l[1] + B.l[2];
                task.Ltot = std::max(task.Ltot, Lsum);
                task.geom_mag =
                    std::max(task.geom_mag, A.maxc * B.maxc * std::abs(b.k));
            }
            task.end = static_cast<int>(w);
            if (screen_orbitals)
                task.radius = internal::shell_product_radius(dst[task.beg], la,
                                                             lb, density_eps);
            if (task.end > task.beg)
                tasks.push_back(task);
        }
    }
    return ps;
}

namespace {
// Grow-only per-OpenMP-thread 1D-axis scratch for collocate_one. Product
// collocate/integrate call this once per product per SCF rebuild — millions of
// tiny heap allocs of fbuf/ebuf/wbuf. File-scope thread_local (not inside the
// template) shares one buffer set across all lambda instantiations; capacity
// only grows. Only the prefix [0,total) is written each call.
thread_local std::vector<double> g_colloc_fbuf;
thread_local std::vector<double> g_colloc_ebuf;
thread_local std::vector<long> g_colloc_wbuf;

inline void ensure_colloc_axis(int total) {
    const std::size_t n = static_cast<std::size_t>(total);
    if (g_colloc_fbuf.size() < n) {
        g_colloc_fbuf.resize(n);
        g_colloc_ebuf.resize(n);
        g_colloc_wbuf.resize(n);
    }
}

// xsimd kernels for the contiguous z-axis runs collocate_one emits (portable
// batch<double>, unaligned loads, scalar tail — same idiom as the ss|ss ket
// loop in scf/native_integrals.cpp). z is the stride-1 grid axis, so both the
// density scatter (axpy) and the KS gather (dot) run vector-wide along it.
// Vector accumulation reorders the FP sums vs. the scalar loop; results stay
// within the regression tolerances and remain run-to-run deterministic (the
// order is fixed by the batch width, not the schedule).
inline double axis_dot(const double* v, const double* f, long cnt) {
    using batch_t = xsimd::batch<double>;
    constexpr long W = static_cast<long>(batch_t::size);
    batch_t acc_v(0.0);
    long t = 0;
    for (; t + W <= cnt; t += W)
        acc_v +=
            batch_t::load_unaligned(v + t) * batch_t::load_unaligned(f + t);
    // Horizontal reduce (portable xsimd); scalar tail for remainder.
    double s = xsimd::reduce_add(acc_v);
    for (; t < cnt; ++t)
        s += v[t] * f[t];
    return s;
}

inline void axis_axpy(double a, const double* f, double* out, long cnt) {
    using batch_t = xsimd::batch<double>;
    constexpr long W = static_cast<long>(batch_t::size);
    const batch_t a_v(a);
    long t = 0;
    for (; t + W <= cnt; t += W) {
        batch_t r = batch_t::load_unaligned(out + t);
        r += a_v * batch_t::load_unaligned(f + t);
        r.store_unaligned(out + t);
    }
    for (; t < cnt; ++t)
        out[t] += a * f[t];
}

/// @brief Fill F[t] *= (r−ra)^la (r−rb)^lb, E2[t]=(r−Pc)², W[t]=wrap(lo+t)
///        over a 1D product window. Gaussian part of F is already written.
///        Portable xsimd on the poly/E2 path; wrap stays scalar (integer mod).
inline void fill_axis_poly_e2_w(double* F, double* E2, long* W, int len,
                                long lo, long n_d, double origin, double L_d,
                                double pc, double ra, double rb, int la,
                                int lb) {
    using batch_t = xsimd::batch<double>;
    constexpr int Wd = static_cast<int>(batch_t::size);
    const double scale = L_d / static_cast<double>(n_d);
    const batch_t v_origin(origin), v_scale(scale), v_pc(pc), v_ra(ra),
        v_rb(rb);
    // Sequential indices for the first lane; broadcast + offset per lane.
    alignas(64) double lane_off[16];
    for (int k = 0; k < Wd; ++k)
        lane_off[k] = static_cast<double>(k);
    const batch_t v_lane = batch_t::load_unaligned(lane_off);
    int t = 0;
    for (; t + Wd <= len; t += Wd) {
        const batch_t v_idx = batch_t(static_cast<double>(lo + t)) + v_lane;
        const batch_t r = v_origin + v_scale * v_idx;
        const batch_t e = r - v_pc;
        batch_t v = batch_t::load_unaligned(F + t);
        const batch_t a = r - v_ra;
        const batch_t b = r - v_rb;
        for (int q = 0; q < la; ++q)
            v *= a;
        for (int q = 0; q < lb; ++q)
            v *= b;
        v.store_unaligned(F + t);
        (e * e).store_unaligned(E2 + t);
    }
    for (; t < len; ++t) {
        const long idx = lo + t;
        const double r =
            origin + L_d * static_cast<double>(idx) / static_cast<double>(n_d);
        const double e = r - pc;
        double v = F[t];
        const double a = r - ra, b = r - rb;
        for (int q = 0; q < la; ++q)
            v *= a;
        for (int q = 0; q < lb; ++q)
            v *= b;
        F[t] = v;
        E2[t] = e * e;
    }
    // Wrapped storage index (positive mod). Scalar: cheap vs poly, and
    // integer batch mod is awkward without a native long batch path.
    for (int u = 0; u < len; ++u) {
        long idx = lo + u;
        W[u] = ((idx % n_d) + n_d) % n_d;
    }
}

// Accumulate one product over an unwrapped window into a per-point sink `sink`,
// matching build_compact_basis_grid: window [ic-ih, ic+ih] in grid cells around
// the product center, evaluate at the UNWRAPPED real position (image offset in r,
// no min-image), wrap the storage index, accumulate. `add(g0, fz, cnt, fxy)`
// receives one CONTIGUOUS stride-1 z-run: wrapped linear start index g0, the
// per-point z factors fz[0..cnt), and the column prefactor fxy — the point
// value at g0+t is fxy·fz[t]. Runs split only at the periodic z wrap, so the
// sink can process them vector-wide (xsimd axpy / dot along the fast axis).
// SEPARABLE collocation: the product Gaussian factorizes as
//   exp(-p|r-P|²)·(r-ra)^la·(r-rb)^lb = Fx(x)·Fy(y)·Fz(z),
// so the per-axis factor (Gaussian × 1D polynomial) is precomputed ONCE over the
// 1D window (exp evaluated O(window) times, not O(window³)) and the 3D window is
// filled by the outer product — no per-point exp, no gather, vectorizable inner.
// `mag` is the EFFECTIVE magnitude that sizes the window: the build coefficient
// gweight for the potential integral, but the per-iter weight |P_μν·gweight| for
// the density collocation — the latter is often ≪ gweight (small density-matrix
// element), so sizing by it shrinks the window to where the actual contribution
// exceeds eps (CP2K's density screening), instead of the build-time worst case.
template <typename Add>
inline void collocate_one(const UniformGrid& grid, const GridProduct& prod,
                          double mag, double eps, Add add) {
    const long n[3] = {grid.n[0], grid.n[1], grid.n[2]};
    const double dx[3] = {grid.L[0] / n[0], grid.L[1] / n[1], grid.L[2] / n[2]};
    const int Ltot = prod.la[0] + prod.la[1] + prod.la[2] + prod.lb[0]
                     + prod.lb[1] + prod.lb[2];
    const double rc = product_radius(mag, prod.p, Ltot, eps);
    long lo[3], hi[3];
    for (int d = 0; d < 3; ++d) {
        const long ih = static_cast<long>(std::ceil(rc / dx[d]));
        const long ic = static_cast<long>(std::floor(prod.pc[d] / dx[d]));
        lo[d] = ic - ih;
        hi[d] = ic + ih;
    }
    // Per-axis 1D factor F_d[t] (t = index − lo[d]) = exp(-p (r−Pc)²) (r−ra)^la (r−rb)^lb,
    // the squared distance E2_d[t] = (r−Pc)² (for the sphere cull), and the wrapped
    // storage index w_d[t]. Grow-only thread_local scratch (no per-call heap).
    const int la[3] = {prod.la[0], prod.la[1], prod.la[2]};
    const int lb[3] = {prod.lb[0], prod.lb[1], prod.lb[2]};
    double* F[3];
    double* E2[3];
    long* W[3];
    int len[3];
    int total = 0;
    for (int d = 0; d < 3; ++d) {
        len[d] = static_cast<int>(hi[d] - lo[d] + 1);
        total += len[d];
    }
    ensure_colloc_axis(total);
    int off = 0;
    for (int d = 0; d < 3; ++d) {
        F[d] = g_colloc_fbuf.data() + off;
        E2[d] = g_colloc_ebuf.data() + off;
        W[d] = g_colloc_wbuf.data() + off;
        off += len[d];
        // Gaussian via exp recurrence (CP2K), propagated OUTWARD from the centre so
        // it stays bounded (starting at an edge would overflow B=exp(-2p e dx) for
        // sharp functions): exp(-p(e±dx)²)=exp(-p e²)·B^{±}·A, A=exp(-p dx²),
        // B^{±}=exp(∓2p e dx), advanced by ·A². 3 exps/axis instead of len[d].
        const double dxd = grid.L[d] / n[d];
        const double A = std::exp(-prod.p * dxd * dxd);
        const double A2 = A * A;
        const int tc =
            (len[d] - 1) / 2; // centre offset (window is 2·ih+1, odd)
        const double rc_ =
            grid.origin[d] + grid.L[d] * static_cast<double>(lo[d] + tc) / n[d];
        const double ec = rc_ - prod.pc[d];
        F[d][tc] =
            std::exp(-prod.p * ec * ec); // centre Gaussian (ec sub-grid, small)
        {                                // outward to the right (e increasing)
            double g = F[d][tc], B = std::exp(-2.0 * prod.p * ec * dxd);
            for (int t = tc + 1; t < len[d]; ++t) {
                g *= B * A;
                F[d][t] = g;
                B *= A2;
            }
        }
        { // outward to the left (e decreasing)
            double g = F[d][tc], C = std::exp(2.0 * prod.p * ec * dxd);
            for (int t = tc - 1; t >= 0; --t) {
                g *= C * A;
                F[d][t] = g;
                C *= A2;
            }
        }
        // Poly · Gaussian, |r−Pc|², wrap — xsimd on the float path.
        fill_axis_poly_e2_w(F[d], E2[d], W[d], len[d], lo[d], n[d],
                            grid.origin[d], grid.L[d], prod.pc[d], prod.ra[d],
                            prod.rb[d], la[d], lb[d]);
    }
    // SPHERE-screened outer-product fill (CP2K-style): the product Gaussian is
    // negligible outside radius rc, so skip the cube corners — for each (i,j)
    // column only the z-range with (x−Px)²+(y−Py)²+(z−Pz)² ≤ rc² is collocated
    // (~2× fewer points than the cube). Dropped points have value < eps already.
    const double rc2 = rc * rc;
    const double invdz =
        static_cast<double>(n[2]) / grid.L[2]; // grid-index per Bohr, z
    // Precompute z-sphere half-width scale: klo/khi = round(pc_z ± sqrt(rc2−r2xy)).
    // Hoist origin/pc/lo constants out of the (i,j) hot nest.
    const double pc_z = prod.pc[2];
    const double origin_z = grid.origin[2];
    const long lo_z = lo[2];
    const long n_z = n[2];
    const int len_z = len[2];
    const double* Fz = F[2];
    const long* Wz = W[2];
    for (int ti = 0; ti < len[0]; ++ti) {
        const double fx = F[0][ti], ex2 = E2[0][ti];
        if (fx == 0.0 || ex2 > rc2)
            continue;
        const long ii = W[0][ti];
        const long base_i = ii * n[1];
        for (int tj = 0; tj < len[1]; ++tj) {
            const double r2xy = ex2 + E2[1][tj];
            if (r2xy > rc2)
                continue;
            const double fxy = fx * F[1][tj];
            if (fxy == 0.0)
                continue;
            const long base = (base_i + W[1][tj]) * n_z;
            // Sphere z-bounds; one sqrt per surviving (i,j) column.
            const double zr = std::sqrt(rc2 - r2xy);
            long klo =
                static_cast<long>(std::ceil((pc_z - zr - origin_z) * invdz))
                - lo_z;
            long khi =
                static_cast<long>(std::floor((pc_z + zr - origin_z) * invdz))
                - lo_z;
            if (klo < 0)
                klo = 0;
            if (khi > static_cast<long>(len_z) - 1)
                khi = len_z - 1;
            // Emit contiguous stride-1 runs (split only at periodic z wrap).
            long tk = klo;
            while (tk <= khi) {
                const long z0 = Wz[tk];
                const long run = std::min(khi - tk + 1, n_z - z0);
                add(base + z0, Fz + tk, run, fxy);
                tk += run;
            }
        }
    }
}

/// Floor on the chunk count of the grid-sized density scatter. Below this the
/// kernel loses its parallelism on large grids; at this value the accumulator
/// footprint matches what an 8-thread run already paid for per-thread buffers.
constexpr long kMinScatterChunks = 8;

/// @brief Chunk count for a product scatter whose accumulator is a block.
///
/// A function of the accumulator size **only** — the OpenMP thread count must
/// never enter it, or the grouping of summands at a grid point becomes a
/// property of the runtime and the reduction stops being reproducible. That is
/// exactly the defect these four scatters carried.
///
/// `block_reduce_chunks` caps the count from a 64 MiB accumulator budget, which
/// on a production grid (CUTOFF 400, ~144³ points ⇒ ~24 MB per accumulator)
/// yields 2 and would strangle parallel width; `kMinScatterChunks` restores the
/// footprint an 8-thread run already paid for as per-thread buffers — never
/// worse than the old code at 8 threads, and strictly better above it. The
/// stated cost: on a node wider than the chunk count, the scatter's effective
/// parallel width is capped there.
///
/// @param block_bytes Size of one accumulator block [bytes].
/// @return Chunk count (dimensionless), at least `kMinScatterChunks`.
inline long scatter_chunks(std::size_t block_bytes) {
    return std::max(kMinScatterChunks,
                    device::block_reduce_chunks(block_bytes));
}

// Grow-only flat fixed-chunk scatter pools (levels sequential). Layout
// chunk c starts at c*stride. Capacity grows across SCF iters; workers zero the
// active prefix. Avoids per-call allocate/free of nc full-grid / nb² buffers.
struct FlatChunkPool {
    std::vector<double> data;
    std::size_t stride = 0;
    void prepare(long nc, std::size_t n) {
        const std::size_t need = static_cast<std::size_t>(nc) * n;
        if (data.size() < need)
            data.resize(need);
        stride = n;
    }
    /// Grow to `nc` chunks of `n` and zero the active prefix in parallel, so
    /// each worker first-touches the chunk it will accumulate into.
    void prepare_zeroed(long nc, std::size_t n) {
        prepare(nc, n);
#pragma omp parallel for schedule(static)
        for (long c = 0; c < nc; ++c)
            std::fill_n(chunk(c), n, 0.0);
    }
    double* chunk(long c) {
        return data.data() + static_cast<std::size_t>(c) * stride;
    }
};

} // namespace

namespace {
/// Density weight w = K · Σ P[μ,ν] coeff_μ coeff_ν for one product shape.
inline double product_density_weight(const GridProduct& prod,
                                     const std::vector<PrimRef>& prims,
                                     const std::vector<PrimContrib>& contribs,
                                     int nb, const std::vector<double>& P) {
    const PrimRef& A = prims[static_cast<std::size_t>(prod.ua)];
    const PrimRef& B = prims[static_cast<std::size_t>(prod.ub)];
    double s = 0.0;
    for (int i = 0; i < A.cn; ++i) {
        const PrimContrib& ca = contribs[static_cast<std::size_t>(A.cbeg + i)];
        const std::size_t row = static_cast<std::size_t>(ca.mu) * nb;
        double rs = 0.0;
        for (int j = 0; j < B.cn; ++j) {
            const PrimContrib& cb =
                contribs[static_cast<std::size_t>(B.cbeg + j)];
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
inline void collocate_task_live(const UniformGrid& grid,
                                const std::vector<GridProduct>& prods,
                                const std::vector<double>& wts,
                                const CollintTask& task, double eps_drop,
                                double eps_win, std::vector<int>& keep_i,
                                std::vector<double>& keep_w, double* loc) {
    const int n = task.end - task.beg;
    if (n <= 0)
        return;
    if (task.radius >= 0) {
        internal::collint_collocate_group(
            grid, prods.data() + task.beg, wts.data() + task.beg, n,
            task.geom_mag, eps_win, loc, task.radius);
        return;
    }
    if (static_cast<int>(keep_i.size()) < n) {
        keep_i.resize(static_cast<std::size_t>(n));
        keep_w.resize(static_cast<std::size_t>(n));
    }
    int nk = 0;
    double mag = 0.0;
    for (int i = task.beg; i < task.end; ++i) {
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
    if (nk == n) {
        internal::collint_collocate_group(grid, prods.data() + task.beg,
                                          wts.data() + task.beg, n, mag,
                                          eps_win, loc);
        return;
    }
    internal::collint_collocate_group_idx(grid, prods.data(), keep_i.data(),
                                          keep_w.data(), nk, mag, eps_win, loc);
}
} // namespace

std::vector<double> collocate_products(const UniformGrid& grid,
                                       const std::vector<GridProduct>& prods,
                                       const std::vector<CollintTask>& tasks,
                                       const std::vector<PrimRef>& prims,
                                       const std::vector<PrimContrib>& contribs,
                                       int nb, const std::vector<double>& P,
                                       double eps) {
    // Drop monoms below eps*margin; size windows at eps*kProductWindowEps (CP2K
    // EPS_DEFAULT class). Applying the mass margin to the radius too inflated
    // spheres by ~√log(1/margin).
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    const std::size_t npts = static_cast<std::size_t>(grid.npts());
    std::vector<double> rho(npts, 0.0);
    const long np = static_cast<long>(prods.size());
    const long nt = static_cast<long>(tasks.size());
    if (std::getenv("ATV_GPW_PROF")) {
        static thread_local long printed = 0;
        if (printed < 20) {
            long maxg = 0, sumg = 0;
            for (const auto& t : tasks) {
                const long n = static_cast<long>(t.end - t.beg);
                maxg = std::max(maxg, n);
                sumg += n;
            }
            std::fprintf(stderr,
                         "[mg coll] npts=%ld products=%ld tasks=%ld "
                         "avg_g=%.1f max_g=%ld\n",
                         grid.npts(), np, nt,
                         nt > 0 ? static_cast<double>(sumg)
                                      / static_cast<double>(nt)
                                : 0.0,
                         maxg);
            ++printed;
        }
    }
    // Shell task list (built once in build_products): density weights →
    // task-parallel collocate on contiguous monom ranges (no geometry re-scan,
    // no index packing). Same private-grid reduction as before.
    std::vector<double> wts(static_cast<std::size_t>(np), 0.0);
#pragma omp parallel for schedule(dynamic, 64)
    for (long ip = 0; ip < np; ++ip) {
        const GridProduct& prod = prods[static_cast<std::size_t>(ip)];
        wts[static_cast<std::size_t>(ip)] =
            product_density_weight(prod, prims, contribs, nb, P);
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
    for (long c = 0; c < nc; ++c) {
        double* loc = g_rho_scatter.chunk(c);
        std::vector<int> keep_i;
        std::vector<double> keep_w;
        const long glo = range.begin(c), ghi = range.end(c);
        for (long g = glo; g < ghi; ++g)
            collocate_task_live(grid, prods, wts,
                                tasks[static_cast<std::size_t>(g)], eps_drop,
                                eps_win, keep_i, keep_w, loc);
    }
#pragma omp parallel for schedule(static)
    for (long g = 0; g < static_cast<long>(npts); ++g) {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_rho_scatter.chunk(c)[static_cast<std::size_t>(g)];
        rho[static_cast<std::size_t>(g)] = s;
    }
    return rho;
}

namespace {

/// @brief |V| at the product Gaussian centre (wrapped grid index).
///
/// Used to |V|-scale integrate windows: point value is shape·V, so a product
/// far from nuclei (small |V|) gets a smaller window than the density-
/// independent worst case max|coeff|·K (implicit |V|≡1). Floor avoids
/// over-shrinking in near-zero V pockets. O(1) per product.
inline double v_at_product_center(const UniformGrid& grid,
                                  const std::vector<double>& V_level,
                                  const GridProduct& prod) {
    const long n0 = grid.n[0], n1 = grid.n[1], n2 = grid.n[2];
    auto wrap = [](long i, long n) { return ((i % n) + n) % n; };
    long ix =
        wrap(static_cast<long>(std::floor(prod.pc[0] / (grid.L[0] / n0))), n0);
    long iy =
        wrap(static_cast<long>(std::floor(prod.pc[1] / (grid.L[1] / n1))), n1);
    long iz =
        wrap(static_cast<long>(std::floor(prod.pc[2] / (grid.L[2] / n2))), n2);
    const std::size_t g = static_cast<std::size_t>((ix * n1 + iy) * n2 + iz);
    return std::abs(V_level[g]);
}

/// @brief Window magnitude for integrate: geom · max(|V(pc)|, floor).
/// Floor 0.02 keeps a safety margin vs pure local |V| without reverting to
/// whole-cell sweeps when |V| is large only near nuclei (global max|V| would
/// inflate every product). Tightened from 0.05 after cxyz-radius refine landed
/// (still pin-safe on MG MAIN; do not drop to 0 without FD).
inline double integrate_window_mag(const UniformGrid& grid,
                                   const std::vector<double>& V_level,
                                   const GridProduct& prod, double geom) {
    constexpr double kVFloor = 0.02;
    return geom * std::max(v_at_product_center(grid, V_level, prod), kVFloor);
}

} // namespace

std::vector<double> integrate_products(
    const UniformGrid& grid, const std::vector<GridProduct>& prods,
    const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
    const std::vector<PrimContrib>& contribs, int nb,
    const std::vector<double>& V_level, double eps) {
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
    for (long c = 0; c < nc; ++c) {
        double* Vloc = g_ks_scatter.chunk(c);
        std::vector<double> gacc;
        gacc.reserve(64);
        const long glo = range.begin(c), ghi = range.end(c);
        for (long g = glo; g < ghi; ++g) {
            const CollintTask& task = tasks[static_cast<std::size_t>(g)];
            const int n = task.end - task.beg;
            if (n <= 0)
                continue;
            const double mag = integrate_window_mag(
                grid, V_level, prods[static_cast<std::size_t>(task.beg)],
                task.geom_mag);
            if (task.radius < 0 && mag < eps_drop)
                continue;
            gacc.resize(static_cast<std::size_t>(n));
            internal::collint_integrate_group(grid, prods.data() + task.beg, n,
                                              mag, eps_win, V_level.data(),
                                              gacc.data(), task.radius);
            for (int gi = 0; gi < n; ++gi) {
                const double ig = gacc[static_cast<std::size_t>(gi)];
                if (std::abs(ig) < eps_drop)
                    continue;
                const GridProduct& prod =
                    prods[static_cast<std::size_t>(task.beg + gi)];
                const PrimRef& A = prims[static_cast<std::size_t>(prod.ua)];
                const PrimRef& B = prims[static_cast<std::size_t>(prod.ub)];
                const double sw = prod.k * w * ig;
                for (int i = 0; i < A.cn; ++i) {
                    const PrimContrib& ca =
                        contribs[static_cast<std::size_t>(A.cbeg + i)];
                    const std::size_t row =
                        static_cast<std::size_t>(ca.mu) * nb;
                    const double cas = ca.coeff * sw;
                    for (int j = 0; j < B.cn; ++j) {
                        const PrimContrib& cb =
                            contribs[static_cast<std::size_t>(B.cbeg + j)];
                        Vloc[row + static_cast<std::size_t>(cb.mu)] +=
                            cas * cb.coeff;
                    }
                }
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (long kk = 0; kk < static_cast<long>(nn); ++kk) {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_ks_scatter.chunk(c)[static_cast<std::size_t>(kk)];
        V[static_cast<std::size_t>(kk)] = s;
    }
    return V;
}

std::vector<double> collocate_products_cells(
    const UniformGrid& grid, const std::vector<GridProduct>& prods,
    const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
    const std::vector<PrimContrib>& contribs, int nb,
    const std::vector<std::vector<double>>& D, double eps) {
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    // `collocate_products` with the density weight resolved per image cell:
    // w = K · Σ D[tcell][μ,ν]·coeff. Shell-task collint (shared pol).
    const std::size_t npts = static_cast<std::size_t>(grid.npts());
    std::vector<double> rho(npts, 0.0);
    const long np = static_cast<long>(prods.size());
    const long nt = static_cast<long>(tasks.size());
    if (std::getenv("ATV_GPW_PROF")) {
        // Always print large grids (MAIN class); cap small-grid spam.
        static thread_local long printed_c = 0;
        const bool big = grid.npts() >= 10000;
        if (big || printed_c < 8) {
            long maxg = 0, sumg = 0;
            for (const auto& t : tasks) {
                const long n = static_cast<long>(t.end - t.beg);
                maxg = std::max(maxg, n);
                sumg += n;
            }
            std::fprintf(stderr,
                         "[mg coll_cells] npts=%ld products=%ld tasks=%ld "
                         "avg_g=%.2f max_g=%ld\n",
                         grid.npts(), np, nt,
                         nt > 0 ? static_cast<double>(sumg)
                                      / static_cast<double>(nt)
                                : 0.0,
                         maxg);
            if (!big)
                ++printed_c;
        }
    }
    std::vector<double> wts(static_cast<std::size_t>(np), 0.0);
#pragma omp parallel for schedule(dynamic, 64)
    for (long g = 0; g < nt; ++g) {
        const auto& task = tasks[g];
        if (task.transposed)
            continue;
        for (int ip = task.beg; ip < task.end; ++ip) {
            const auto& prod = prods[ip];
            wts[ip] = product_density_weight(prod, prims, contribs, nb,
                                             D[prod.tcell]);
            if (task.transpose_cell >= 0) {
                auto swapped = prod;
                std::swap(swapped.ua, swapped.ub);
                wts[ip] += product_density_weight(swapped, prims, contribs, nb,
                                                  D[task.transpose_cell]);
            }
        }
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
    for (long c = 0; c < nc; ++c) {
        double* loc = g_rho_scatter.chunk(c);
        std::vector<int> keep_i;
        std::vector<double> keep_w;
        const long glo = range.begin(c), ghi = range.end(c);
        for (long g = glo; g < ghi; ++g)
            if (!tasks[g].transposed)
                collocate_task_live(grid, prods, wts,
                                    tasks[static_cast<std::size_t>(g)],
                                    eps_drop, eps_win, keep_i, keep_w, loc);
    }
#pragma omp parallel for schedule(static)
    for (long g = 0; g < static_cast<long>(npts); ++g) {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_rho_scatter.chunk(c)[static_cast<std::size_t>(g)];
        rho[static_cast<std::size_t>(g)] = s;
    }
    return rho;
}

std::vector<std::vector<double>> integrate_products_cells(
    const UniformGrid& grid, const std::vector<GridProduct>& prods,
    const std::vector<CollintTask>& tasks, const std::vector<PrimRef>& prims,
    const std::vector<PrimContrib>& contribs, int nb,
    const std::vector<double>& V_level, std::size_t ncells, double eps) {
    const double eps_drop = eps * kProductMassMargin;
    const double eps_win = eps * kProductWindowEps;
    // KS scatter per image cell; shell-task monom integrate.
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    const std::size_t nnall = nn * ncells;
    std::vector<std::vector<double>> V(ncells, std::vector<double>(nn, 0.0));
    const double w = grid.weight();
    const long nt = static_cast<long>(tasks.size());
    // One nb²·ncells accumulator per chunk of the task list, folded in
    // ascending chunk order — see collocate_products for the rationale.
    const device::ChunkedRange range(nt,
                                     scatter_chunks(nnall * sizeof(double)));
    const long nc = range.chunks();
    // Concurrent solvers own separate pools. Capture the calling thread's
    // pool by reference so the entire OpenMP team shares that allocation.
    static thread_local FlatChunkPool pool;
    auto& g_ks_cell_scatter = pool;
    g_ks_cell_scatter.prepare_zeroed(nc, nnall);
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c) {
        double* Vloc = g_ks_cell_scatter.chunk(c);
        std::vector<double> gacc;
        gacc.reserve(64);
        const long glo = range.begin(c), ghi = range.end(c);
        for (long g = glo; g < ghi; ++g) {
            const CollintTask& task = tasks[static_cast<std::size_t>(g)];
            const int n = task.end - task.beg;
            if (n <= 0 || task.transposed)
                continue;
            const double mag = integrate_window_mag(
                grid, V_level, prods[static_cast<std::size_t>(task.beg)],
                task.geom_mag);
            if (task.radius < 0 && mag < eps_drop)
                continue;
            gacc.resize(static_cast<std::size_t>(n));
            internal::collint_integrate_group(grid, prods.data() + task.beg, n,
                                              mag, eps_win, V_level.data(),
                                              gacc.data(), task.radius);
            for (int gi = 0; gi < n; ++gi) {
                const GridProduct& prod =
                    prods[static_cast<std::size_t>(task.beg + gi)];
                const PrimRef& A = prims[static_cast<std::size_t>(prod.ua)];
                const PrimRef& B = prims[static_cast<std::size_t>(prod.ub)];
                const double sw =
                    prod.k * w * gacc[static_cast<std::size_t>(gi)];
                double* Vcell =
                    Vloc + static_cast<std::size_t>(prod.tcell) * nn;
                for (int i = 0; i < A.cn; ++i) {
                    const PrimContrib& ca =
                        contribs[static_cast<std::size_t>(A.cbeg + i)];
                    const std::size_t row =
                        static_cast<std::size_t>(ca.mu) * nb;
                    const double cas = ca.coeff * sw;
                    for (int j = 0; j < B.cn; ++j) {
                        const PrimContrib& cb =
                            contribs[static_cast<std::size_t>(B.cbeg + j)];
                        const double value = cas * cb.coeff;
                        Vcell[row + static_cast<std::size_t>(cb.mu)] += value;
                        if (task.transpose_cell >= 0)
                            Vloc[task.transpose_cell * nn
                                 + static_cast<std::size_t>(cb.mu) * nb
                                 + ca.mu] += value;
                    }
                }
            }
        }
    }
#pragma omp parallel for schedule(static)
    for (long kk = 0; kk < static_cast<long>(nnall); ++kk) {
        double s = 0.0;
        for (long c = 0; c < nc; ++c)
            s += g_ks_cell_scatter.chunk(c)[static_cast<std::size_t>(kk)];
        V[static_cast<std::size_t>(kk) / nn]
         [static_cast<std::size_t>(kk) % nn] = s;
    }
    return V;
}

// ── Multi-level MAIN product path ─────────────────────────────────────────

std::vector<double> multigrid_collocate_rho(const MultiGrid& mg,
                                            const ProductSet& products, int nb,
                                            const std::vector<double>& P,
                                            double eps) {
    if (mg.levels.empty())
        return {};
    std::vector<double> rho(static_cast<std::size_t>(mg.levels[0].npts()), 0.0);
    for (std::size_t l = 0; l < mg.levels.size(); ++l) {
        std::vector<double> rho_l = collocate_products(
            mg.levels[l], products.by_level[l], products.tasks_by_level[l],
            products.prims, products.contribs, nb, P, eps);
        if (l == 0) {
            rho = std::move(rho_l);
        } else {
            const std::vector<double> up =
                prolong_fft(mg.levels[l], mg.levels[0], rho_l,
                            /*spectral*/ true);
            for (std::size_t g = 0; g < rho.size(); ++g)
                rho[g] += up[g];
        }
    }
    return rho;
}

std::vector<double>
multigrid_collocate_rho_cells(const MultiGrid& mg, const ProductSet& products,
                              int nb, const std::vector<std::vector<double>>& D,
                              double eps) {
    if (mg.levels.empty())
        return {};
    std::vector<double> rho(static_cast<std::size_t>(mg.levels[0].npts()), 0.0);
    for (std::size_t l = 0; l < mg.levels.size(); ++l) {
        std::vector<double> rho_l = collocate_products_cells(
            mg.levels[l], products.by_level[l], products.tasks_by_level[l],
            products.prims, products.contribs, nb, D, eps);
        if (l == 0) {
            rho = std::move(rho_l);
        } else {
            const std::vector<double> up =
                prolong_fft(mg.levels[l], mg.levels[0], rho_l,
                            /*spectral*/ true);
            for (std::size_t g = 0; g < rho.size(); ++g)
                rho[g] += up[g];
        }
    }
    return rho;
}

std::vector<double> multigrid_integrate_veff(const MultiGrid& mg,
                                             const ProductSet& products, int nb,
                                             const std::vector<double>& veff,
                                             double eps) {
    std::vector<double> V_ks(
        static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb), 0.0);
    if (mg.levels.empty())
        return V_ks;
    for (std::size_t l = 0; l < mg.levels.size(); ++l) {
        std::vector<double> V_l;
        if (l == 0) {
            V_l = veff;
        } else {
            // Exact adjoint of the spectral prolongation used for density.
            V_l = restrict_fft(mg.levels[0], mg.levels[l], veff,
                               /*spectral*/ true);
        }
        const std::vector<double> Vl_ks = integrate_products(
            mg.levels[l], products.by_level[l], products.tasks_by_level[l],
            products.prims, products.contribs, nb, V_l, eps);
        for (std::size_t kk = 0; kk < V_ks.size(); ++kk)
            V_ks[kk] += Vl_ks[kk];
    }
    return V_ks;
}

std::vector<std::vector<double>>
multigrid_integrate_veff_cells(const MultiGrid& mg, const ProductSet& products,
                               int nb, const std::vector<double>& veff,
                               double eps) {
    const std::size_t n_tcells = products.cells.size();
    if (mg.levels.size() == 1)
        return integrate_products_cells(
            mg.levels.front(), products.by_level.front(),
            products.tasks_by_level.front(), products.prims, products.contribs,
            nb, veff, n_tcells, eps);
    std::vector<std::vector<double>> Vt(
        n_tcells,
        std::vector<double>(
            static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb), 0.0));
    if (mg.levels.empty() || n_tcells == 0)
        return Vt;
    for (std::size_t l = 0; l < mg.levels.size(); ++l) {
        std::vector<double> V_l;
        if (l == 0) {
            V_l = veff;
        } else {
            V_l = restrict_fft(mg.levels[0], mg.levels[l], veff,
                               /*spectral*/ true);
        }
        const auto Vt_l = integrate_products_cells(
            mg.levels[l], products.by_level[l], products.tasks_by_level[l],
            products.prims, products.contribs, nb, V_l, n_tcells, eps);
        for (std::size_t c = 0; c < n_tcells; ++c)
            for (std::size_t e = 0; e < Vt[c].size(); ++e)
                Vt[c][e] += Vt_l[c][e];
    }
    return Vt;
}

namespace internal {
template <class DensityForProduct>
static std::vector<std::array<double, 3>> product_center_gradient(
    const MultiGrid& mg, const ProductSet& products, int nb,
    DensityForProduct density, const std::vector<double>& potential,
    const std::vector<int>& basis_atoms, int n_atoms, double eps) {
    if (nb < 1 || n_atoms < 1 || mg.levels.empty()
        || basis_atoms.size() != static_cast<std::size_t>(nb)
        || potential.size() != static_cast<std::size_t>(mg.levels[0].npts())
        || products.by_level.size() != mg.levels.size()
        || products.tasks_by_level.size() != mg.levels.size())
        throw std::invalid_argument(
            "Product center gradient: incompatible shapes");
    for (int atom : basis_atoms)
        if (atom < 0 || atom >= n_atoms)
            throw std::invalid_argument(
                "Product center gradient: invalid AO owner");
    std::vector<std::array<double, 3>> gradient(n_atoms, {0, 0, 0});
    for (std::size_t level = 0; level < mg.levels.size(); ++level) {
        const auto& grid = mg.levels[level];
        const auto& prods = products.by_level[level];
        const auto& tasks = products.tasks_by_level[level];
        const auto V = level == 0
                           ? potential
                           : restrict_fft(mg.levels[0], grid, potential, true);
        double vmax = 0;
        for (double value : V)
            vmax = std::max(vmax, std::abs(value));
        const device::ChunkedRange range(static_cast<long>(tasks.size()), 64);
        std::vector<std::vector<double>> partial(
            range.chunks(), std::vector<double>(3 * n_atoms, 0));
#pragma omp parallel for schedule(dynamic, 1)
        for (long chunk = 0; chunk < range.chunks(); ++chunk) {
            std::vector<GridProduct> derivatives;
            std::vector<double> integrals;
            auto& accum = partial[static_cast<std::size_t>(chunk)];
            for (long task_index = range.begin(chunk);
                 task_index < range.end(chunk); ++task_index) {
                const auto& task = tasks[static_cast<std::size_t>(task_index)];
                const int n = task.end - task.beg;
                derivatives.resize(6 * n);
                integrals.resize(6 * n);
                double magnitude = 0;
                for (int j = 0; j < n; ++j) {
                    const auto& prod = prods[task.beg + j];
                    const auto& bra = products.prims[prod.ua];
                    const double weight = std::abs(product_density_weight(
                        prod, products.prims, products.contribs, nb,
                        density(prod)));
                    magnitude =
                        std::max(magnitude,
                                 weight * vmax
                                     * std::max({1.0, 2 * bra.alpha,
                                                 double(prod.la[0] + prod.la[1]
                                                        + prod.la[2])}));
                }
                if (magnitude == 0)
                    continue;
                for (int axis = 0; axis < 3; ++axis)
                    for (int j = 0; j < n; ++j) {
                        auto& up = derivatives[(2 * axis) * n + j];
                        auto& down = derivatives[(2 * axis + 1) * n + j];
                        up = down = prods[task.beg + j];
                        ++up.la[axis];
                        if (down.la[axis] > 0)
                            --down.la[axis];
                    }
                // One shared polynomial table/grid traversal for all axes.
                collint_integrate_group(grid, derivatives.data(), 6 * n,
                                        magnitude, eps * kProductWindowEps,
                                        V.data(), integrals.data(),
                                        task.radius);
                for (int axis = 0; axis < 3; ++axis) {
                    for (int j = 0; j < n; ++j) {
                        const auto& prod = prods[task.beg + j];
                        const auto& bra = products.prims[prod.ua];
                        const auto& ket = products.prims[prod.ub];
                        const auto& P = density(prod);
                        const double integral =
                            grid.weight() * prod.k
                            * (2 * bra.alpha * integrals[(2 * axis) * n + j]
                               - prod.la[axis]
                                     * integrals[(2 * axis + 1) * n + j]);
                        for (int i = 0; i < bra.cn; ++i) {
                            const auto& ca = products.contribs[bra.cbeg + i];
                            double weight = 0;
                            for (int k = 0; k < ket.cn; ++k) {
                                const auto& cb =
                                    products.contribs[ket.cbeg + k];
                                weight += P[static_cast<std::size_t>(ca.mu) * nb
                                            + cb.mu]
                                          * cb.coeff;
                            }
                            // Ordered product pairs and D(-t) = D(t)^T
                            // make the ket-center contribution equal the bra term.
                            accum[3 * basis_atoms[ca.mu] + axis] +=
                                2 * ca.coeff * weight * integral;
                        }
                    }
                }
            }
        }
        for (const auto& chunk : partial)
            for (int atom = 0; atom < n_atoms; ++atom)
                for (int axis = 0; axis < 3; ++axis)
                    gradient[atom][axis] += chunk[3 * atom + axis];
    }
    return gradient;
}

std::vector<std::array<double, 3>> multigrid_density_center_gradient(
    const MultiGrid& mg, const ProductSet& products, int nb,
    const std::vector<double>& P, const std::vector<double>& potential,
    const std::vector<int>& basis_atoms, int n_atoms, double eps) {
    if (P.size() != static_cast<std::size_t>(nb) * nb)
        throw std::invalid_argument(
            "Product center gradient: incompatible density shape");
    return product_center_gradient(
        mg, products, nb, [&](const GridProduct&) -> const auto& { return P; },
        potential, basis_atoms, n_atoms, eps);
}

std::vector<std::array<double, 3>> multigrid_density_center_gradient_cells(
    const MultiGrid& mg, const ProductSet& products, int nb,
    const std::vector<std::vector<double>>& D,
    const std::vector<double>& potential, const std::vector<int>& basis_atoms,
    int n_atoms, double eps) {
    const auto nn = static_cast<std::size_t>(nb) * nb;
    if (D.size() != products.cells.size()
        || std::any_of(D.begin(), D.end(),
                       [nn](const auto& row) { return row.size() != nn; }))
        throw std::invalid_argument(
            "Product center gradient: incompatible Bloch density stack");
    return product_center_gradient(
        mg, products, nb,
        [&](const GridProduct& prod) -> const auto& { return D[prod.tcell]; },
        potential, basis_atoms, n_atoms, eps);
}
} // namespace internal

} // namespace gpw
} // namespace cpu
} // namespace ATV
