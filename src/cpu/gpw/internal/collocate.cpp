/// @file src/cpu/gpw/internal/collocate.cpp
/// @brief Implementation of uniform-grid Gaussian collocation / integration.

#include "atomiverse/cpu/gpw/internal/collocate.h"

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/linalg/internal/blas.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <xsimd/xsimd.hpp>

#include <omp.h>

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

namespace {
// Both pointwise and tiled storage use exactly the same unwrapped window,
// primitive factors and per-image cutoff.
struct GaussianWindow {
    long lo[3], width[3];
    std::array<std::vector<double>, 3> axis;
    GaussianWindow(const UniformGrid& grid, const GridBasisFunction& bf,
                   bool periodic, double eps) {
        const double rc = basis_function_radius(bf, eps);
        const double c[3] = {bf[0].center[0], bf[0].center[1], bf[0].center[2]};
        const auto& n = grid.n;

        long hi[3];
        for (int d = 0; d < 3; ++d) {
            const double dx = grid.L[d] / n[d];
            const long ih = static_cast<long>(std::ceil(rc / dx));
            const long ic = static_cast<long>(std::floor(c[d] / dx));
            lo[d] = ic - ih;
            hi[d] = ic + ih;
            if (!periodic) { // isolated: clamp to the box, no wrap
                lo[d] = std::max(0L, lo[d]);
                hi[d] = std::min(n[d] - 1L, hi[d]);
            }
            width[d] = hi[d] - lo[d] + 1;
        }
        const auto [nx, ny, nz] = width;
        if (nx <= 0 || ny <= 0 || nz <= 0)
            return;

        // Like multigrid's collocate_one, factor each Cartesian Gaussian
        // into three unwrapped axis tables. Contract primitives in order
        // along a contiguous z row before applying the per-image cutoff.

        for (int d = 0; d < 3; ++d) {
            axis[d].reserve(bf.size() * width[d]);
            for (const auto& p : bf) {
                for (long t = lo[d]; t <= hi[d]; ++t) {
                    const double x = grid.origin[d]
                                     + grid.L[d] * static_cast<double>(t) / n[d]
                                     - p.center[d];
                    double v = std::exp(-p.alpha * x * x);
                    for (int l = 0; l < p.l[d]; ++l)
                        v *= x;
                    axis[d].push_back(v);
                }
            }
        }
    }
};
} // namespace

CompactBasisGrid
build_compact_basis_grid(const UniformGrid& grid,
                         const std::vector<GridBasisFunction>& basis,
                         bool periodic, double eps) {
    const int nb = static_cast<int>(basis.size());
    const long n0 = grid.n[0], n1 = grid.n[1], n2 = grid.n[2];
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
        const auto& bf = basis[u];
        const GaussianWindow window(grid, bf, periodic, eps);
        const auto& [lo, width, axis] = window;
        const auto [nx, ny, nz] = width;
        if (nx <= 0 || ny <= 0 || nz <= 0)
            continue;
        std::vector<double> row(nz);
        for (long i = 0; i < nx; ++i) {
            const long ii = ((lo[0] + i) % n0 + n0) % n0;
            for (long j = 0; j < ny; ++j) {
                const long jj = ((lo[1] + j) % n1 + n1) % n1;
                const long base = (ii * n1 + jj) * n2;
                std::fill(row.begin(), row.end(), 0.0);
                for (std::size_t p = 0; p < bf.size(); ++p) {
                    const double xy =
                        bf[p].coeff * axis[0][p * nx + i] * axis[1][p * ny + j];
                    const double* z = axis[2].data() + p * nz;
                    for (long k = 0; k < nz; ++k)
                        row[k] += xy * z[k];
                }
                long kk = (lo[2] % n2 + n2) % n2;
                for (double val : row) {
                    if (std::fabs(val) > eps)
                        out.push_back({base + kk, val});
                    if (++kk == n2)
                        kk = 0;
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
// Each caller owns its pool. OpenMP workers share the returned pointer
// and accumulate into disjoint chunks for that call.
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
thread_local IntegratePartPool g_cbg_integrate_part;
thread_local IntegratePartPool
    g_cbg_integrate_part_b; // dual-spin β accumulators
thread_local IntegratePartPool g_dense_integrate_part;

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
struct SparseBasisTile {
    static constexpr int width = 64;
    std::vector<int> index, active;
    std::vector<double> x, y, matrix;

    explicit SparseBasisTile(int nb) : index(nb, -1) {}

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

using internal::BasisTile;

// Keep the point dimension contiguous for BLAS. Edge tiles are unpadded.
constexpr int extent[3] = {4, 4, 8};
template <class Basis>
struct PanelTasks {
    struct Segment {
        int tile, start, length;
        long offset;
    };
    struct Image {
        int u;
        std::array<Segment, 3> spans;
    };
    const UniformGrid& grid;
    Basis basis;
    double eps;
    std::vector<GaussianWindow> windows;
    std::vector<std::vector<Image>> jobs;
    int counts[3];

    PanelTasks(const UniformGrid& g, int nb, Basis get, double threshold)
        : grid(g), basis(get), eps(threshold) {
        for (int d = 0; d < 3; ++d)
            counts[d] = (grid.n[d] - 1) / extent[d] + 1;
        jobs.resize(static_cast<std::size_t>(counts[0]) * counts[1]
                    * counts[2]);
        windows.reserve(nb);
        for (int u = 0; u < nb; ++u) {
            const auto& win = windows.emplace_back(grid, basis(u), true, eps);
            std::array<std::vector<Segment>, 3> segments;
            for (int d = 0; d < 3; ++d) {
                const long n = grid.n[d];
                for (long i = 0; i < win.width[d];) {
                    const int g = ((win.lo[d] + i) % n + n) % n;
                    const int start = g % extent[d];
                    const int length = std::min(
                        {win.width[d] - i, n - g, long(extent[d] - start)});
                    segments[d].push_back({g / extent[d], start, length, i});
                    i += length;
                }
            }
            for (auto x : segments[0])
                for (auto y : segments[1])
                    for (auto z : segments[2])
                        jobs[(static_cast<long>(x.tile) * counts[1] + y.tile)
                                 * counts[2]
                             + z.tile]
                            .push_back({u, {x, y, z}});
        }
    }

    // Derivatives share the original tile's point indices.
    void evaluate(long t, BasisTile& panel, bool store_points) const {
        const int first[3] = {int(t / counts[2] / counts[1]) * extent[0],
                              int(t / counts[2] % counts[1]) * extent[1],
                              int(t % counts[2]) * extent[2]};
        int size[3];
        for (int d = 0; d < 3; ++d)
            size[d] = std::min(extent[d], grid.n[d] - first[d]);
        const int m = size[0] * size[1] * size[2];
        if (store_points) {
            panel.points.resize(m);
            auto point = panel.points.begin();
            for (int i = 0; i < size[0]; ++i)
                for (int j = 0; j < size[1]; ++j) {
                    const long base =
                        ((long(first[0]) + i) * grid.n[1] + first[1] + j)
                            * grid.n[2]
                        + first[2];
                    std::iota(point, point + size[2], base);
                    point += size[2];
                }
        }
        panel.functions.clear();
        panel.values.clear();
        const auto& images = jobs[t];
        // Images are grouped by AO. Only keep columns surviving screening.
        for (std::size_t a = 0; a < images.size();) {
            const int u = images[a].u;
            const auto& bf = basis(u);
            const auto& [lo, width, axis] = windows[u];
            double column[extent[0] * extent[1] * extent[2]]{};
            bool active = false;
            do {
                const auto& [x, y, z] = images[a++].spans;
                for (int i = 0; i < x.length; ++i)
                    for (int j = 0; j < y.length; ++j) {
                        double row[extent[2]]{};
                        for (std::size_t p = 0; p < bf.size(); ++p) {
                            const double xy =
                                bf[p].coeff
                                * axis[0][p * width[0] + x.offset + i]
                                * axis[1][p * width[1] + y.offset + j];
                            const double* zz =
                                axis[2].data() + p * width[2] + z.offset;
                            for (int k = 0; k < z.length; ++k)
                                row[k] += xy * zz[k];
                        }
                        double* dst =
                            column
                            + ((x.start + i) * size[1] + y.start + j) * size[2]
                            + z.start;
                        for (int k = 0; k < z.length; ++k)
                            if (std::abs(row[k]) > eps) {
                                dst[k] += row[k];
                                active = true;
                            }
                    }
            } while (a < images.size() && images[a].u == u);
            if (active) {
                panel.functions.push_back(u);
                panel.values.insert(panel.values.end(), column, column + m);
            }
        }
    }
};

// Project onto any requested AO rows, including derivatives whose support
// extends beyond that of the corresponding undifferentiated function.
struct PanelProjection {
    std::vector<double> local, projected;
    void apply(const BasisTile& tile, const std::vector<int>& rows, int nb,
               const std::vector<double>& density) {
        const int m = tile.points.size(), k = tile.functions.size(),
                  n = rows.size();
        local.resize(static_cast<std::size_t>(k) * n);
        projected.resize(m * n);
        for (int j = 0; j < n; ++j) {
            const double* row =
                density.data() + static_cast<std::size_t>(rows[j]) * nb;
            for (int i = 0; i < k; ++i)
                local[static_cast<std::size_t>(j) * k + i] =
                    row[tile.functions[i]];
        }
        linalg::internal::gemm('N', 'N', m, n, k, 1., tile.values.data(), m,
                               local.data(), k, 0., projected.data(), m);
    }
};
} // namespace

CompactBasisGrid
internal::periodic_basis_panels(const UniformGrid& grid,
                                const std::vector<GridBasisFunction>& basis,
                                double eps) {
    auto get = [&](int u) -> const auto& { return basis[u]; };
    const PanelTasks tasks(grid, basis.size(), get, eps);
    CompactBasisGrid result;
    result.npts = grid.npts();
    result.weight = grid.weight();
    result.tiles.resize(tasks.jobs.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long t = 0; t < static_cast<long>(result.tiles.size()); ++t)
        tasks.evaluate(t, result.tiles[t], true);
    return result;
}

std::vector<std::array<double, 3>> internal::panel_forces(
    const UniformGrid& grid, const CompactBasisGrid& cbg,
    const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
    const std::vector<double>& density, const std::vector<double>& potential,
    double eps) {
    const int nb = derivatives.size();
    std::vector<std::array<double, 3>> result(nb);
    const device::ChunkedRange range(
        cbg.tiles.size(), device::block_reduce_chunks(nb * sizeof(double)));
    for (int d = 0; d < 3; ++d) {
        auto get = [&](int u) -> const auto& { return derivatives[u][d]; };
        const PanelTasks tasks(grid, nb, get, eps);
        std::vector<double> partial(range.chunks() * nb);
#pragma omp parallel for schedule(dynamic, 1)
        for (long c = 0; c < range.chunks(); ++c) {
            PanelProjection work;
            BasisTile grad;
            for (long t = range.begin(c); t < range.end(c); ++t) {
                const auto& tile = cbg.tiles[t];
                if (tile.functions.empty())
                    continue;
                tasks.evaluate(t, grad, false);
                if (grad.functions.empty())
                    continue;
                work.apply(tile, grad.functions, nb, density);
                const auto m = tile.points.size();
                for (std::size_t j = 0; j < grad.functions.size(); ++j) {
                    double sum = 0;
                    for (std::size_t i = 0; i < m; ++i)
                        sum += grad.values[j * m + i]
                               * potential[tile.points[i]]
                               * work.projected[j * m + i];
                    partial[c * nb + grad.functions[j]] -= 2 * cbg.weight * sum;
                }
            }
        }
        for (long c = 0; c < range.chunks(); ++c)
            for (int u = 0; u < nb; ++u)
                result[u][d] += partial[c * nb + u];
    }
    return result;
}

std::vector<double> collocate_density(const CompactBasisGrid& cbg, int nbasis,
                                      const std::vector<double>& P) {
    std::vector<double> rho(static_cast<std::size_t>(cbg.npts), 0.0);
    if (!cbg.tiles.empty()) {
#pragma omp parallel
        {
            PanelProjection work;
#pragma omp for schedule(dynamic, 8)
            for (long t = 0; t < static_cast<long>(cbg.tiles.size()); ++t) {
                const auto& tile = cbg.tiles[t];
                if (tile.functions.empty())
                    continue;
                // In diag(X P X^T), each off-diagonal block and its
                // transpose multiply the same pair of basis values. Fold
                // their coefficients together and keep diagonal blocks dense.
                const int m = tile.points.size(), n = tile.functions.size();
                double acc[extent[0] * extent[1] * extent[2]]{};
                constexpr int block = 48;
                for (int first = 0; first < n; first += block) {
                    const int cols = std::min(block, n - first);
                    const int rows = n - first;
                    const double* values = tile.values.data() + first * m;
                    work.local.resize(static_cast<std::size_t>(cols) * rows);
                    work.projected.resize(m * cols);
                    for (int j = 0; j < cols; ++j) {
                        const std::size_t u = tile.functions[first + j];
                        auto* column = work.local.data() + j * rows;
                        for (int i = 0; i < rows; ++i)
                            column[i] =
                                P[u * nbasis + tile.functions[first + i]];
                        for (int i = cols; i < rows; ++i) {
                            const std::size_t v = tile.functions[first + i];
                            column[i] += P[v * nbasis + u];
                        }
                    }
                    linalg::internal::gemm('N', 'N', m, cols, rows, 1., values,
                                           m, work.local.data(), rows, 0.,
                                           work.projected.data(), m);
                    for (int j = 0; j < cols; ++j)
                        for (int i = 0; i < m; ++i)
                            acc[i] +=
                                values[j * m + i] * work.projected[j * m + i];
                }
                for (int i = 0; i < m; ++i)
                    rho[tile.points[i]] = acc[i];
            }
        }
        return rho;
    }
    const long na = static_cast<long>(cbg.gidx.size());
#pragma omp parallel
    {
        SparseBasisTile tile(nbasis);
#pragma omp for schedule(dynamic, 1)
        for (long first = 0; first < na; first += SparseBasisTile::width) {
            const int count = static_cast<int>(
                std::min<long>(SparseBasisTile::width, na - first));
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
    const long na = static_cast<long>(cbg.tiles.empty() ? cbg.gidx.size()
                                                        : cbg.tiles.size());
    const double w = cbg.weight;
    // Reproducible reduction: fixed partition of active points into chunks,
    // one nb² accumulator each, folded in ascending chunk order.
    // Triangle accumulate (upper + diagonal) then symmetrize: halves the
    // φφᵀ work vs the full double loop. Deterministic at any thread count;
    // not bit-identical to the pre-triangle full-loop form.
    const long capacity = device::block_reduce_chunks(nn * sizeof(double));
    const device::ChunkedRange range(na, capacity);
    // Large matrices exhaust the partial-sum budget with few grid chunks.
    // Give workers disjoint upper-triangle rows within each chunk. Sorted
    // panel indices allow skipping unowned columns before the GEMM.
    constexpr int block = 48;
    const device::ChunkedRange bands(
        std::max(1, nbasis),
        cbg.tiles.empty()
            ? 1
            : std::min<long>((nbasis + block - 1) / block,
                             device::block_reduce_chunks(sizeof(double))
                                 / capacity));
    const long parts = std::max(1L, bands.chunks());
    const long nc = range.chunks();
    double* part = g_cbg_integrate_part.ensure(nc, nn);
#pragma omp parallel
    {
        SparseBasisTile tile(nbasis);
#pragma omp for schedule(dynamic, 1)
        for (long job = 0; job < nc * parts; ++job) {
            const long c = job / parts;
            double* Vloc = &part[static_cast<std::size_t>(c) * nn];
            const long alo = range.begin(c), ahi = range.end(c);
            if (!cbg.tiles.empty()) {
                const long band = job % parts;
                const long lo = bands.begin(band), hi = bands.end(band);
                std::vector<double> weighted, local;
                for (long t = alo; t < ahi; ++t) {
                    const auto& tile = cbg.tiles[t];
                    const int m = tile.points.size(), n = tile.functions.size();
                    const auto& ids = tile.functions;
                    const auto begin =
                        std::lower_bound(ids.begin(), ids.end(), lo);
                    const auto end = std::lower_bound(begin, ids.end(), hi);
                    if (begin == end)
                        continue;
                    double v[extent[0] * extent[1] * extent[2]];
                    for (int i = 0; i < m; ++i)
                        v[i] = w * V_r[tile.points[i]];
                    // Each GEMM covers a dense diagonal block and the rows below
                    // it. Weight just this strip of columns (the potential is signed).
                    const int limit = end - ids.begin();
                    weighted.resize(m * std::min(block, n));
                    local.resize(static_cast<std::size_t>(n)
                                 * std::min(block, n));
                    for (int first = begin - ids.begin(); first < limit;
                         first += block) {
                        const int cols = std::min(block, limit - first);
                        const int rows = n - first;
                        const double* values = tile.values.data() + first * m;
                        for (int j = 0; j < cols; ++j)
                            for (int i = 0; i < m; ++i)
                                weighted[j * m + i] = v[i] * values[j * m + i];
                        linalg::internal::gemm('T', 'N', rows, cols, m, 1.,
                                               values, m, weighted.data(), m,
                                               0., local.data(), rows);
                        for (int j = 0; j < cols; ++j) {
                            const int u = tile.functions[first + j];
                            double* row =
                                Vloc + static_cast<std::size_t>(u) * nbasis;
                            for (int i = j; i < rows; ++i)
                                row[tile.functions[first + i]] +=
                                    local[static_cast<std::size_t>(j) * rows
                                          + i];
                        }
                    }
                }
                continue;
            }
            for (long first = alo; first < ahi;
                 first += SparseBasisTile::width) {
                const int count = static_cast<int>(
                    std::min<long>(SparseBasisTile::width, ahi - first));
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
