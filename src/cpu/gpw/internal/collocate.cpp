/// @file src/cpu/gpw/internal/collocate.cpp
/// @brief Implementation of uniform-grid Gaussian collocation / integration.

#include "atomiverse/cpu/gpw/internal/collocate.h"

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/linalg/internal/blas.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <xsimd/xsimd.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV {
namespace cpu {
namespace gpw {

void UniformGrid::point(long idx, double r[3]) const {
    // k fastest, then j, then i (row-major i,j,k).
    const long nk = n[2];
    const long nj = n[1];
    const long k = idx % nk;
    const long j = (idx / nk) % nj;
    const long i = idx / (nk * nj);
    r[0] = origin[0] + (L[0] * static_cast<double>(i)) / n[0];
    r[1] = origin[1] + (L[1] * static_cast<double>(j)) / n[1];
    r[2] = origin[2] + (L[2] * static_cast<double>(k)) / n[2];
}

namespace {
// Default FFTSG lengths from CP2K c92cc08, src/pw/fft/fftsg_lib.F.
// Copyright 2000-2026 CP2K developers group. SPDX-License-Identifier: GPL-2.0-or-later
constexpr std::array fft_lengths = {
    2,   4,   6,   8,   9,   12,  15,  16,  18,  20,   24,  25,  27,  30,
    32,  36,  40,  45,  48,  54,  60,  64,  72,  75,   80,  81,  90,  96,
    100, 108, 120, 125, 128, 135, 144, 150, 160, 162,  180, 192, 200, 216,
    225, 240, 243, 256, 270, 288, 300, 320, 324, 360,  375, 384, 400, 405,
    432, 450, 480, 486, 500, 512, 540, 576, 600, 625,  640, 648, 675, 720,
    729, 750, 768, 800, 810, 864, 900, 960, 972, 1000, 1024};

int fft_grid_length(double length, double cutoff_ry, int levels) {
    if (!(std::isfinite(length) && length > 0))
        throw std::invalid_argument(
            "GPW grid needs a finite positive cell length");
    const double minimum =
        2 * std::floor(std::sqrt(cutoff_ry * (length * length)) / (2 * M_PI))
        + 1;
    for (auto it =
             std::lower_bound(fft_lengths.begin(), fft_lengths.end(), minimum);
         it != fft_lengths.end(); ++it) {
        int n = *it, level = 1;
        while (level < levels && n % 2 == 0
               && std::binary_search(fft_lengths.begin(), fft_lengths.end(),
                                     n / 2)) {
            n /= 2;
            ++level;
        }
        if (level == levels)
            return *it;
    }
    throw std::invalid_argument("GPW grid exceeds the CP2K FFTSG lengths");
}
} // namespace

UniformGrid make_uniform_grid(const double cell_abc[3], double cutoff_ry,
                              int commensurate_levels) {
    if (!(std::isfinite(cutoff_ry) && cutoff_ry > 0))
        throw std::invalid_argument(
            "GPW grid cutoff must be finite and positive");
    if (commensurate_levels < 1)
        throw std::invalid_argument("GPW grid needs at least one level");
    UniformGrid grid;
    for (int d = 0; d < 3; ++d) {
        grid.n[d] =
            fft_grid_length(cell_abc[d], cutoff_ry, commensurate_levels);
        grid.L[d] = cell_abc[d];
    }
    return grid;
}

namespace {

/// @brief Evaluate one primitive Gaussian at a grid point.
///
/// For a periodic cell the displacement r - center is taken as the
/// **minimum image** per axis (disp -= L * round(disp/L)), so a Gaussian
/// centered outside [0,L) (an unwrapped slab atom) contributes its density
/// to the grid through its nearest periodic image — matching CP2K's periodic
/// collocation. Atom positions are left untouched (wrapping them would overlap
/// the oxide bilayer). For an orthorhombic cell per-axis min-image is exact when
/// the Gaussian extent < L/2. Non-periodic (Martyna-Tuckerman / isolated) keeps
/// the raw displacement.
inline double eval_primitive(const GridPrimitive& p, const double r[3],
                             const double L[3], bool periodic) {
    double dx = r[0] - p.center[0];
    double dy = r[1] - p.center[1];
    double dz = r[2] - p.center[2];
    if (periodic) {
        dx -= L[0] * std::nearbyint(dx / L[0]);
        dy -= L[1] * std::nearbyint(dy / L[1]);
        dz -= L[2] * std::nearbyint(dz / L[2]);
    }
    const double r2 = dx * dx + dy * dy + dz * dz;
    double v = p.coeff * std::exp(-p.alpha * r2);
    for (int i = 0; i < p.l[0]; ++i)
        v *= dx;
    for (int i = 0; i < p.l[1]; ++i)
        v *= dy;
    for (int i = 0; i < p.l[2]; ++i)
        v *= dz;
    return v;
}

inline double eval_basis_function(const GridBasisFunction& bf,
                                  const double r[3], const double L[3],
                                  bool periodic) {
    double v = 0.0;
    for (const auto& p : bf)
        v += eval_primitive(p, r, L, periodic);
    return v;
}

} // namespace

// Radius beyond which a contracted Gaussian basis function is below `eps`.
// Per primitive solve |coeff| r^l exp(-alpha r^2) = eps; the r^l growth is folded
// in via one fixed-point correction on the pure-Gaussian root, then a generous
// margin so no real contribution is dropped (correctness over tightness).
double basis_function_radius(const GridBasisFunction& bf, double eps) {
    double rc = 0.0;
    const double leps = std::log(eps);
    for (const auto& p : bf) {
        if (p.coeff == 0.0 || p.alpha <= 0.0)
            continue;
        const int l = p.l[0] + p.l[1] + p.l[2];
        const double lc = std::log(std::abs(p.coeff));
        double r2 =
            std::max(0.0, (lc - leps) / p.alpha); // pure-Gaussian root^2
        // One correction for the r^l factor: ln|c| + l ln r - alpha r^2 = ln eps.
        for (int it = 0; it < 3; ++it) {
            const double r = std::sqrt(std::max(r2, 1e-12));
            r2 = std::max(0.0, (lc + l * std::log(r) - leps) / p.alpha);
        }
        rc = std::max(rc, std::sqrt(r2));
    }
    return rc;
}

CompactBasisGrid
build_compact_basis_grid(const UniformGrid& grid,
                         const std::vector<GridBasisFunction>& basis,
                         bool periodic, double eps) {
    const int nb = static_cast<int>(basis.size());
    const long n0 = grid.n[0], n1 = grid.n[1], n2 = grid.n[2];
    const double dx0 = grid.L[0] / n0, dx1 = grid.L[1] / n1,
                 dx2 = grid.L[2] / n2;

    // The bucket index identifies the basis function. Scatter buckets in
    // ascending order so images of the same function remain adjacent.
    struct Sample {
        long g;
        double v;
    };
    std::vector<std::vector<Sample>> per_u(static_cast<std::size_t>(nb));

#pragma omp parallel for schedule(dynamic, 8)
    for (int u = 0; u < nb; ++u) {
        auto& out = per_u[static_cast<std::size_t>(u)];
        const double rc = basis_function_radius(basis[u], eps);
        const double c[3] = {basis[u][0].center[0], basis[u][0].center[1],
                             basis[u][0].center[2]};
        // Γ-point periodic image sum χ_u(r) = Σ_T φ_u(r − T): enumerate the
        // UNWRAPPED window [ic−ih, ic+ih] of grid cells within rc of the
        // center, evaluate each at its true (unwrapped) coordinate — so the
        // image offset is carried by the raw displacement — then wrap the
        // storage index into [0,n). When the window is wider than the box
        // (2·rc ≥ L, e.g. a thin cell) multiple unwrapped cells map to the
        // same grid point; the duplicate samples are coalesced below to
        // give the multi-image χ_u.
        const long n[3] = {n0, n1, n2};
        const double dx[3] = {dx0, dx1, dx2};
        long lo[3], hi[3];
        for (int d = 0; d < 3; ++d) {
            const long ih = static_cast<long>(std::ceil(rc / dx[d]));
            const long ic = static_cast<long>(std::floor(c[d] / dx[d]));
            lo[d] = ic - ih;
            hi[d] = ic + ih;
            if (!periodic) { // isolated: clamp to the box, no wrap
                lo[d] = std::max(0L, lo[d]);
                hi[d] = std::min(n[d] - 1, hi[d]);
            }
        }
        if (hi[0] < lo[0] || hi[1] < lo[1] || hi[2] < lo[2])
            continue;
        // Cartesian Gaussians separate on the orthorhombic grid. Tabulate
        // each primitive on unwrapped axes, then contract contiguous z rows
        // before screening so cancelling primitives share one cutoff.
        const auto np = basis[u].size();
        std::vector<double> axis[3];
        for (int d = 0; d < 3; ++d) {
            const long length = hi[d] - lo[d] + 1;
            axis[d].resize(length * np);
            for (std::size_t q = 0; q < np; ++q) {
                const auto& p = basis[u][q];
                for (long t = 0; t < length; ++t) {
                    const double x =
                        grid.origin[d]
                        + grid.L[d] * static_cast<double>(lo[d] + t) / n[d]
                        - p.center[d];
                    double value = std::exp(-p.alpha * x * x);
                    for (int l = 0; l < p.l[d]; ++l)
                        value *= x;
                    axis[d][q * length + t] = value;
                }
            }
        }
        const long nz = hi[2] - lo[2] + 1;
        std::vector<double> row(nz);
        for (long i = lo[0]; i <= hi[0]; ++i) {
            const long ii = ((i % n0) + n0) % n0;
            for (long j = lo[1]; j <= hi[1]; ++j) {
                const long jj = ((j % n1) + n1) % n1;
                const long base = (ii * n1 + jj) * n2;
                std::fill(row.begin(), row.end(), 0.0);
                for (std::size_t q = 0; q < np; ++q) {
                    const double xy =
                        basis[u][q].coeff
                        * axis[0][q * (hi[0] - lo[0] + 1) + (i - lo[0])]
                        * axis[1][q * (hi[1] - lo[1] + 1) + (j - lo[1])];
                    for (long k = 0; k < nz; ++k)
                        row[k] += xy * axis[2][q * nz + k];
                }
                for (long k = lo[2]; k <= hi[2]; ++k) {
                    const long kk = ((k % n2) + n2) % n2;
                    const long g = base + kk;
                    const double val = row[k - lo[2]];
                    if (std::fabs(val) > eps)
                        out.push_back({g, val});
                }
            }
        }
    }

    // Count directly from contiguous groups of basis buckets. Bound the
    // extra cursor storage by both the grid scratch budget and the number
    // of entries, so sparse grids need only one full row of counts.
    const long ng = grid.npts();
    std::size_t total = 0;
    for (const auto& bucket : per_u)
        total += bucket.size();
    long groups = device::block_reduce_chunks(ng * sizeof(std::size_t));
#ifdef _OPENMP
    groups = std::min<long>(groups, omp_get_max_threads());
#else
    groups = 1;
#endif
    if (ng > 0)
        groups = std::min<long>(groups, 1 + total / ng);
    const device::ChunkedRange ranges(nb, groups);
    std::vector<std::vector<std::size_t>> cursor(ranges.chunks());
#pragma omp parallel for
    for (long c = 0; c < ranges.chunks(); ++c) {
        auto& counts = cursor[c];
        counts.resize(ng);
        for (long u = ranges.begin(c); u < ranges.end(c); ++u)
            for (const auto& entry : per_u[u])
                ++counts[entry.g];
    }

    CompactBasisGrid cbg;
    cbg.npts = ng;
    cbg.weight = grid.weight();
    cbg.off.push_back(0);
    std::size_t run = 0;
    for (long g = 0; g < ng; ++g) {
        // Prefix the group counts in place. Each group now owns a disjoint
        // span of this point's row, in ascending basis order.
        for (auto& counts : cursor) {
            const auto count = counts[g];
            counts[g] = run;
            run += count;
        }
        if (run != cbg.off.back()) {
            cbg.gidx.push_back(g);
            cbg.off.push_back(run);
        }
    }
    cbg.fu.resize(total);
    cbg.fv.resize(total);
#pragma omp parallel for
    for (long c = 0; c < ranges.chunks(); ++c) {
        auto& next = cursor[c];
        for (long u = ranges.begin(c); u < ranges.end(c); ++u) {
            for (const auto& entry : per_u[u]) {
                const auto pos = next[entry.g]++;
                cbg.fu[pos] = static_cast<int>(u);
                cbg.fv[pos] = entry.v;
            }
        }
    }
    // Coalesce duplicate (g, u) entries. A window wider than the box maps
    // several unwrapped cells of the same function onto one grid point, and
    // the stable counting sort leaves those images adjacent, so summing runs
    // of equal `u` stores the Γ Bloch sum χ_u(r_g) = Σ_T φ_u(r_g − T) as ONE
    // entry. The per-image layout silently broke the KS-integrate triangle:
    // the cross-image product φ_u^{T1}·φ_u^{T2} belongs to the DIAGONAL
    // element (u,u), which the upper-triangle + symmetrize pass counts once
    // instead of twice — the Γ H_KS was not the exact ∂E/∂P of the collocated
    // energy, so the Γ SCF fixed point drifted off the k={Γ} path's.
    {
        std::vector<std::size_t> noff;
        noff.reserve(cbg.off.size());
        noff.push_back(0);
        std::size_t w = 0;
        for (std::size_t a = 0; a + 1 < cbg.off.size(); ++a) {
            const std::size_t s = cbg.off[a], e = cbg.off[a + 1];
            const std::size_t pstart = w;
            for (std::size_t i = s; i < e; ++i) {
                if (w > pstart && cbg.fu[w - 1] == cbg.fu[i]) {
                    cbg.fv[w - 1] += cbg.fv[i];
                } else {
                    cbg.fu[w] = cbg.fu[i];
                    cbg.fv[w] = cbg.fv[i];
                    ++w;
                }
            }
            noff.push_back(w);
        }
        cbg.fu.resize(w);
        cbg.fv.resize(w);
        cbg.off = std::move(noff);
    }
    return cbg;
}

namespace {
// Grow-only flat chunk pool for integrate_potential (CSR + dense-phi paths).
// Levels / SCF iters reuse capacity; only the active nc·nn prefix is zeroed.
// Entry points are not nested concurrent (one integrate at a time per process).
struct IntegratePartPool {
    std::vector<double> data;
    double* ensure(long nc, std::size_t nn) {
        const std::size_t need = static_cast<std::size_t>(nc) * nn;
        if (data.size() < need)
            data.resize(need);
        std::fill(data.begin(),
                  data.begin() + static_cast<std::ptrdiff_t>(need), 0.0);
        return data.data();
    }
};
IntegratePartPool g_cbg_integrate_part;
IntegratePartPool g_cbg_integrate_part_b; // dual-spin β accumulators
IntegratePartPool g_dense_integrate_part;

// Symmetrize a packed nb×nb upper-triangle matrix (incl. diagonal) into a full
// symmetric matrix in place. Used after triangle-only integrate accumulate.
inline void symmetrize_packed(double* V, int nbasis) {
    for (int u = 0; u < nbasis; ++u) {
        double* row_u = &V[static_cast<std::size_t>(u) * nbasis];
        for (int v = u + 1; v < nbasis; ++v)
            V[static_cast<std::size_t>(v) * nbasis + u] = row_u[v];
    }
}

// Pack neighbouring points as columns of a local basis matrix X. Only
// functions present in the tile enter the contraction. Keep the CSR walk
// when padding would more than double the number of basis pairs.
struct BasisTile {
    static constexpr int width = 64;
    std::vector<int> index, active;
    std::vector<double> x, y, matrix;

    explicit BasisTile(int nb) : index(nb, -1) {}

    bool pack(const CompactBasisGrid& grid, long first, int count) {
        for (int u : active)
            index[u] = -1;
        active.clear();
        std::size_t pairs = 0;
        for (long a = first; a < first + count; ++a) {
            const auto k = grid.off[a + 1] - grid.off[a];
            pairs += k * k;
            for (auto i = grid.off[a]; i < grid.off[a + 1]; ++i) {
                const int u = grid.fu[i];
                if (index[u] < 0) {
                    index[u] = static_cast<int>(active.size());
                    active.push_back(u);
                }
            }
        }
        const auto n = active.size();
        if (!n || n * n * count > 2 * pairs)
            return false;
        x.assign(n * count, 0.0);
        y.resize(n * count);
        matrix.resize(n * n);
        for (int g = 0; g < count; ++g)
            for (auto i = grid.off[first + g]; i < grid.off[first + g + 1]; ++i)
                x[g * n + index[grid.fu[i]]] = grid.fv[i];
        return true;
    }
};

// Triangle accumulate into upper of nb×nb over one contiguous χ run:
// V += vw · φφᵀ. Callers pass the CSR span directly (`cbg.fu.data() + s`).
inline void accumulate_outer_upper_packed(double* Vloc, int nbasis,
                                          const int* fu, const double* fv,
                                          std::size_t k, double vw) {
    for (std::size_t ia = 0; ia < k; ++ia) {
        const int u = fu[ia];
        const double pi = fv[ia];
        double* Vu = &Vloc[static_cast<std::size_t>(u) * nbasis];
        Vu[u] += vw * pi * pi;
        const double pwa = pi * vw;
        for (std::size_t ib = ia + 1; ib < k; ++ib)
            Vu[fu[ib]] += pwa * fv[ib];
    }
}

// Dual-spin triangle: share χ loads; one φφᵀ product scaled by both vwa/vwb.
// Packed (fu,fv) spans stream better than CSR-indirect inner loads.
inline void accumulate_outer_upper_dual_packed(double* Va, double* Vb,
                                               int nbasis, const int* fu,
                                               const double* fv, std::size_t k,
                                               double vwa, double vwb) {
    for (std::size_t ia = 0; ia < k; ++ia) {
        const int u = fu[ia];
        const double pi = fv[ia];
        double* Vau = &Va[static_cast<std::size_t>(u) * nbasis];
        double* Vbu = &Vb[static_cast<std::size_t>(u) * nbasis];
        const double tii = pi * pi;
        Vau[u] += vwa * tii;
        Vbu[u] += vwb * tii;
        const double pwa = pi * vwa;
        const double pwb = pi * vwb;
        for (std::size_t ib = ia + 1; ib < k; ++ib) {
            const int v = fu[ib];
            const double fvb = fv[ib];
            Vau[v] += pwa * fvb;
            Vbu[v] += pwb * fvb;
        }
    }
}
} // namespace

std::vector<double> collocate_density(const CompactBasisGrid& cbg, int nbasis,
                                      const std::vector<double>& P) {
    std::vector<double> rho(static_cast<std::size_t>(cbg.npts), 0.0);
    const long na = static_cast<long>(cbg.gidx.size());
#pragma omp parallel
    {
        BasisTile tile(nbasis);
#pragma omp for schedule(dynamic, 1)
        for (long first = 0; first < na; first += BasisTile::width) {
            const int count =
                static_cast<int>(std::min<long>(BasisTile::width, na - first));
            if (tile.pack(cbg, first, count)) {
                // rho = diag(X^T P X). Use the same symmetric upper triangle as CSR.
                const int n = static_cast<int>(tile.active.size());
                for (int j = 0; j < n; ++j) {
                    const int v = tile.active[j];
                    for (int i = 0; i < n; ++i) {
                        const int u = tile.active[i];
                        tile.matrix[static_cast<std::size_t>(j) * n + i] =
                            P[static_cast<std::size_t>(std::min(u, v)) * nbasis
                              + std::max(u, v)];
                    }
                }
                linalg::internal::gemm('N', 'N', n, count, n, 1.0,
                                       tile.matrix.data(), n, tile.x.data(), n,
                                       0.0, tile.y.data(), n);
                for (int g = 0; g < count; ++g) {
                    double value = 0;
                    for (int i = 0; i < n; ++i) {
                        const auto k = static_cast<std::size_t>(g) * n + i;
                        value += tile.x[k] * tile.y[k];
                    }
                    rho[cbg.gidx[first + g]] = value;
                }
                continue;
            }
            for (long a = first; a < first + count; ++a) {
                const std::size_t s = cbg.off[static_cast<std::size_t>(a)];
                const std::size_t k =
                    cbg.off[static_cast<std::size_t>(a) + 1] - s;
                const int* fu = cbg.fu.data() + s;
                const double* fv = cbg.fv.data() + s;
                // ρ(g) = Σ_uv P_uv χ_u χ_v with P symmetric → diagonal + 2×upper.
                double acc = 0.0;
                for (std::size_t ia = 0; ia < k; ++ia) {
                    const int u = fu[ia];
                    const double va = fv[ia];
                    const double* Pu = &P[static_cast<std::size_t>(u) * nbasis];
                    acc += va * va * Pu[u];
                    double s2 = 0.0;
                    for (std::size_t ib = ia + 1; ib < k; ++ib)
                        s2 += Pu[fu[ib]] * fv[ib];
                    acc += 2.0 * va * s2;
                }
                rho[cbg.gidx[static_cast<std::size_t>(a)]] = acc;
            }
        }
    }
    return rho;
}

void collocate_density_spin(const CompactBasisGrid& cbg, int nbasis,
                            const std::vector<double>& P_a,
                            const std::vector<double>& P_b,
                            std::vector<double>& rho_a,
                            std::vector<double>& rho_b) {
    // One CSR walk for both spins. Per-spin FP order matches two separate
    // collocate_density calls (α then β at each point, same ia/ib order).
    // Pack χ into contiguous TLS so the inner ib contract streams; P rows stay
    // indirect (fu-ordered). Bit-identical order of summands preserved.
    const std::size_t ng = static_cast<std::size_t>(cbg.npts);
    rho_a.assign(ng, 0.0);
    rho_b.assign(ng, 0.0);
    const long na = static_cast<long>(cbg.gidx.size());
#pragma omp parallel
    {
        // Grow-only per-thread pack buffers (k ≤ nbasis at each point).
        thread_local std::vector<int> t_fu;
        thread_local std::vector<double> t_fv;
#pragma omp for schedule(dynamic, 64)
        for (long a = 0; a < na; ++a) {
            const std::size_t s = cbg.off[static_cast<std::size_t>(a)];
            const std::size_t e = cbg.off[static_cast<std::size_t>(a) + 1];
            const std::size_t k = e - s;
            if (t_fu.size() < k) {
                t_fu.resize(k);
                t_fv.resize(k);
            }
            for (std::size_t i = 0; i < k; ++i) {
                t_fu[i] = cbg.fu[s + i];
                t_fv[i] = cbg.fv[s + i];
            }
            double acc_a = 0.0;
            double acc_b = 0.0;
            for (std::size_t ia = 0; ia < k; ++ia) {
                const int u = t_fu[ia];
                const double va = t_fv[ia];
                const double* Pua = &P_a[static_cast<std::size_t>(u) * nbasis];
                const double* Pub = &P_b[static_cast<std::size_t>(u) * nbasis];
                acc_a += va * va * Pua[u];
                acc_b += va * va * Pub[u];
                double s2a = 0.0;
                double s2b = 0.0;
                for (std::size_t ib = ia + 1; ib < k; ++ib) {
                    const double vb = t_fv[ib];
                    const int v = t_fu[ib];
                    s2a += Pua[v] * vb;
                    s2b += Pub[v] * vb;
                }
                acc_a += 2.0 * va * s2a;
                acc_b += 2.0 * va * s2b;
            }
            const std::size_t g =
                static_cast<std::size_t>(cbg.gidx[static_cast<std::size_t>(a)]);
            rho_a[g] = acc_a;
            rho_b[g] = acc_b;
        }
    }
}

std::vector<double> integrate_potential(const CompactBasisGrid& cbg, int nbasis,
                                        const std::vector<double>& V_r) {
    const std::size_t nn = static_cast<std::size_t>(nbasis) * nbasis;
    std::vector<double> V(nn, 0.0);
    const long na = static_cast<long>(cbg.gidx.size());
    const double w = cbg.weight;
    // Reproducible reduction: fixed partition of active points into chunks,
    // one nb² accumulator each, folded in ascending chunk order.
    // Triangle accumulate (upper + diagonal) then symmetrize: halves the
    // φφᵀ work vs the full double loop. Deterministic at any thread count;
    // not bit-identical to the pre-triangle full-loop form.
    const device::ChunkedRange range(
        na, device::block_reduce_chunks(nn * sizeof(double)));
    const long nc = range.chunks();
    double* part = g_cbg_integrate_part.ensure(nc, nn);
#pragma omp parallel
    {
        BasisTile tile(nbasis);
#pragma omp for schedule(dynamic, 1)
        for (long c = 0; c < nc; ++c) {
            double* Vloc = &part[static_cast<std::size_t>(c) * nn];
            const long alo = range.begin(c), ahi = range.end(c);
            for (long first = alo; first < ahi; first += BasisTile::width) {
                const int count = static_cast<int>(
                    std::min<long>(BasisTile::width, ahi - first));
                if (tile.pack(cbg, first, count)) {
                    // Add the upper triangle of X diag(w V) X^T.
                    const int n = static_cast<int>(tile.active.size());
                    for (int g = 0; g < count; ++g) {
                        const double vw = V_r[cbg.gidx[first + g]] * w;
                        for (int i = 0; i < n; ++i) {
                            const auto k = static_cast<std::size_t>(g) * n + i;
                            tile.y[k] = tile.x[k] * vw;
                        }
                    }
                    linalg::internal::gemm('N', 'T', n, n, count, 1.0,
                                           tile.y.data(), n, tile.x.data(), n,
                                           0.0, tile.matrix.data(), n);
                    for (int j = 0; j < n; ++j) {
                        const int u = tile.active[j];
                        for (int i = 0; i < n; ++i) {
                            const int v = tile.active[i];
                            if (u <= v)
                                Vloc[static_cast<std::size_t>(u) * nbasis
                                     + v] +=
                                    tile.matrix[static_cast<std::size_t>(j) * n
                                                + i];
                        }
                    }
                    continue;
                }
                for (long a = first; a < first + count; ++a) {
                    const std::size_t s = cbg.off[static_cast<std::size_t>(a)];
                    const std::size_t k =
                        cbg.off[static_cast<std::size_t>(a) + 1] - s;
                    const double vw =
                        V_r[cbg.gidx[static_cast<std::size_t>(a)]] * w;
                    accumulate_outer_upper_packed(Vloc, nbasis,
                                                  cbg.fu.data() + s,
                                                  cbg.fv.data() + s, k, vw);
                }
            }
        }
    }
    for (long c = 0; c < nc; ++c) {
        const double* Vloc = &part[static_cast<std::size_t>(c) * nn];
        for (std::size_t kk = 0; kk < nn; ++kk)
            V[kk] += Vloc[kk];
    }
    symmetrize_packed(V.data(), nbasis);
    return V;
}

void integrate_potential_spin(const CompactBasisGrid& cbg, int nbasis,
                              const std::vector<double>& V_a,
                              const std::vector<double>& V_b,
                              std::vector<double>& out_a,
                              std::vector<double>& out_b) {
    const std::size_t nn = static_cast<std::size_t>(nbasis) * nbasis;
    out_a.assign(nn, 0.0);
    out_b.assign(nn, 0.0);
    const long na = static_cast<long>(cbg.gidx.size());
    const double w = cbg.weight;
    // Dual: one CSR walk, shared φφᵀ, scaled by V_eff^α/β. Pack χ per point
    // into TLS; fold chunk partials with portable xsimd (deterministic order).
    const device::ChunkedRange range(
        na, device::block_reduce_chunks(nn * sizeof(double)));
    const long nc = range.chunks();
    double* part_a = g_cbg_integrate_part.ensure(nc, nn);
    double* part_b = g_cbg_integrate_part_b.ensure(nc, nn);
#pragma omp parallel
    {
        thread_local std::vector<int> t_fu;
        thread_local std::vector<double> t_fv;
#pragma omp for schedule(dynamic, 1)
        for (long c = 0; c < nc; ++c) {
            double* Va = &part_a[static_cast<std::size_t>(c) * nn];
            double* Vb = &part_b[static_cast<std::size_t>(c) * nn];
            const long alo = range.begin(c), ahi = range.end(c);
            for (long a = alo; a < ahi; ++a) {
                const std::size_t s = cbg.off[static_cast<std::size_t>(a)];
                const std::size_t e = cbg.off[static_cast<std::size_t>(a) + 1];
                const std::size_t k = e - s;
                if (t_fu.size() < k) {
                    t_fu.resize(k);
                    t_fv.resize(k);
                }
                for (std::size_t i = 0; i < k; ++i) {
                    t_fu[i] = cbg.fu[s + i];
                    t_fv[i] = cbg.fv[s + i];
                }
                const long g = cbg.gidx[static_cast<std::size_t>(a)];
                const double vwa = V_a[static_cast<std::size_t>(g)] * w;
                const double vwb = V_b[static_cast<std::size_t>(g)] * w;
                accumulate_outer_upper_dual_packed(Va, Vb, nbasis, t_fu.data(),
                                                   t_fv.data(), k, vwa, vwb);
            }
        }
    }
    using batch_t = xsimd::batch<double>;
    constexpr std::size_t B = batch_t::size;
    for (long c = 0; c < nc; ++c) {
        const double* Va = &part_a[static_cast<std::size_t>(c) * nn];
        const double* Vb = &part_b[static_cast<std::size_t>(c) * nn];
        std::size_t kk = 0;
        for (; kk + B <= nn; kk += B) {
            const batch_t sa = batch_t::load_unaligned(out_a.data() + kk)
                               + batch_t::load_unaligned(Va + kk);
            const batch_t sb = batch_t::load_unaligned(out_b.data() + kk)
                               + batch_t::load_unaligned(Vb + kk);
            sa.store_unaligned(out_a.data() + kk);
            sb.store_unaligned(out_b.data() + kk);
        }
        for (; kk < nn; ++kk) {
            out_a[kk] += Va[kk];
            out_b[kk] += Vb[kk];
        }
    }
    symmetrize_packed(out_a.data(), nbasis);
    symmetrize_packed(out_b.data(), nbasis);
}

std::vector<double>
eval_basis_on_grid(const UniformGrid& grid,
                   const std::vector<GridBasisFunction>& basis, bool periodic) {
    const long ng = grid.npts();
    const int nb = static_cast<int>(basis.size());
    std::vector<double> phi(static_cast<std::size_t>(ng) * nb);
#pragma omp parallel for schedule(static)
    for (long g = 0; g < ng; ++g) {
        double r[3];
        grid.point(g, r);
        double* row = &phi[static_cast<std::size_t>(g) * nb];
        for (int u = 0; u < nb; ++u)
            row[u] = eval_basis_function(basis[u], r, grid.L, periodic);
    }
    return phi;
}

std::vector<long> active_grid_points(const std::vector<double>& phi, long ng,
                                     int nb, double eps) {
    std::vector<long> active;
    for (long g = 0; g < ng; ++g) {
        const double* row = &phi[static_cast<std::size_t>(g) * nb];
        for (int u = 0; u < nb; ++u) {
            if (std::fabs(row[u]) > eps) {
                active.push_back(g);
                break;
            }
        }
    }
    return active;
}

std::vector<double> collocate_density(const UniformGrid& grid,
                                      const std::vector<double>& phi, int nb,
                                      const std::vector<double>& P,
                                      const std::vector<long>& active) {
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), 0.0);
    const long na = static_cast<long>(active.size());
#pragma omp parallel for schedule(static)
    for (long i = 0; i < na; ++i) {
        const long g = active[static_cast<std::size_t>(i)];
        const double* row = &phi[static_cast<std::size_t>(g) * nb];
        double acc = 0.0;
        for (int u = 0; u < nb; ++u) {
            double s = 0.0;
            const double* Pu = &P[static_cast<std::size_t>(u) * nb];
            for (int v = 0; v < nb; ++v)
                s += Pu[v] * row[v];
            acc += row[u] * s;
        }
        rho[g] = acc;
    }
    return rho;
}

std::vector<double> collocate_density(const UniformGrid& grid,
                                      const std::vector<double>& phi, int nb,
                                      const std::vector<double>& P) {
    return collocate_density(grid, phi, nb, P,
                             active_grid_points(phi, grid.npts(), nb));
}

std::vector<double>
collocate_density(const UniformGrid& grid,
                  const std::vector<GridBasisFunction>& basis,
                  const std::vector<double>& P) {
    return collocate_density(grid, eval_basis_on_grid(grid, basis),
                             static_cast<int>(basis.size()), P);
}

std::vector<double> integrate_potential(const UniformGrid& grid,
                                        const std::vector<double>& phi, int nb,
                                        const std::vector<double>& V_r,
                                        const std::vector<long>& active) {
    const double w = grid.weight();
    const long na = static_cast<long>(active.size());
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    std::vector<double> V(nn, 0.0);
    // Fixed-partition partial KS blocks, folded in ascending chunk order — the
    // reproducible form of the shared reduction (see cpu/device/chunked_range.h).
    // Grow-only pool: kill per-call nc·nb² heap across SCF iterations.
    const device::ChunkedRange range(
        na, device::block_reduce_chunks(nn * sizeof(double)));
    const long nc = range.chunks();
    double* part = g_dense_integrate_part.ensure(nc, nn);
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c) {
        double* Vloc = &part[static_cast<std::size_t>(c) * nn];
        const long ilo = range.begin(c), ihi = range.end(c);
        for (long i = ilo; i < ihi; ++i) {
            const long g = active[static_cast<std::size_t>(i)];
            const double* row = &phi[static_cast<std::size_t>(g) * nb];
            const double vw = V_r[g] * w;
            for (int u = 0; u < nb; ++u) {
                const double fu = row[u] * vw;
                double* Vu = &Vloc[static_cast<std::size_t>(u) * nb];
                for (int v = 0; v < nb; ++v)
                    Vu[v] += fu * row[v];
            }
        }
    }
    for (long c = 0; c < nc; ++c) {
        const double* Vloc = &part[static_cast<std::size_t>(c) * nn];
        for (std::size_t k = 0; k < nn; ++k)
            V[k] += Vloc[k];
    }
    return V;
}

std::vector<double> integrate_potential(const UniformGrid& grid,
                                        const std::vector<double>& phi, int nb,
                                        const std::vector<double>& V_r) {
    return integrate_potential(grid, phi, nb, V_r,
                               active_grid_points(phi, grid.npts(), nb));
}

std::vector<double>
integrate_potential(const UniformGrid& grid,
                    const std::vector<GridBasisFunction>& basis,
                    const std::vector<double>& V_r) {
    return integrate_potential(grid, eval_basis_on_grid(grid, basis),
                               static_cast<int>(basis.size()), V_r);
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
