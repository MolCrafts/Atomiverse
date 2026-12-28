/// @file cpu/gpw/internal/hirshfeld_volumes.cpp
/// @brief Hirshfeld volume ratios from a GPW density grid (see header).

#include "atomiverse/cpu/gpw/internal/hirshfeld_volumes.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cpu {
namespace gpw {

namespace {
int wrap(int i, int n) { return (i % n + n) % n; }
} // namespace

std::vector<double>
hirshfeld_volume_ratios(const UniformGrid& grid, const std::vector<double>& rho,
                        const std::vector<int>& Z,
                        const std::vector<std::array<double, 3>>& pos_bohr,
                        bool periodic) {
    const bool prof = std::getenv("ATV_GPW_PROF") != nullptr;
    const auto start = std::chrono::steady_clock::now();
    const std::size_t n = Z.size();
    if (pos_bohr.size() != n)
        throw std::runtime_error("GPW Hirshfeld: Z and pos size mismatch");
    if (static_cast<long>(rho.size()) != grid.npts())
        throw std::runtime_error("GPW Hirshfeld: rho size does not match grid");
    if (n == 0)
        return {};

    for (std::size_t i = 0; i < n; ++i) {
        if (!hirshfeld_supports_element(Z[i]))
            throw std::runtime_error(
                "GPW Hirshfeld: element Z=" + std::to_string(Z[i])
                + " is not in the free-atom table (no fallback)");
    }

    std::vector<double> v_free(n);
    for (std::size_t i = 0; i < n; ++i)
        v_free[i] = hirshfeld_v_free(Z[i]);

    // Free atom a reaches the grid points within this radius: its density
    // falls below exp(-36) = 2e-16 of the value at the nucleus.
    constexpr double kReach = 36.0;
    struct Reach {
        double radius;
        int lo[3], hi[3];
    };
    const double h[3] = {grid.L[0] / grid.n[0], grid.L[1] / grid.n[1],
                         grid.L[2] / grid.n[2]};
    std::vector<Reach> reach(n);
    for (std::size_t a = 0; a < n; ++a) {
        reach[a].radius = kReach / hirshfeld_alpha(Z[a]);
        for (int k = 0; k < 3; ++k) {
            const double x = (pos_bohr[a][k] - grid.origin[k]) / h[k];
            const double range = reach[a].radius / h[k];
            int lo = static_cast<int>(std::ceil(x - range));
            int hi = static_cast<int>(std::floor(x + range));
            // In a periodic cell the sphere may pass a grid point once for
            // every image of the atom.
            if (!periodic) {
                lo = std::max(lo, 0);
                hi = std::min(hi, grid.n[k] - 1);
            }
            reach[a].lo[k] = lo;
            reach[a].hi[k] = hi;
        }
    }

    // One plane of the grid per task: the promolecule density of the plane
    // first, then the moment of every atom in it.
    const int planes = grid.n[0], ny = grid.n[1], nz = grid.n[2];
    std::vector<double> moment(static_cast<std::size_t>(planes) * n, 0.0);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<double> sum(static_cast<std::size_t>(ny) * nz);
        auto visit = [&](int plane, std::size_t a, auto point) {
            const Reach& box = reach[a];
            const double cut = box.radius * box.radius;
            const int first = box.lo[0] + wrap(plane - box.lo[0], planes);
            for (int ix = first; ix <= box.hi[0]; ix += planes) {
                const double dx = grid.origin[0] + ix * h[0] - pos_bohr[a][0];
                for (int iy = box.lo[1]; iy <= box.hi[1]; ++iy) {
                    const double dy =
                        grid.origin[1] + iy * h[1] - pos_bohr[a][1];
                    const double dxy = dx * dx + dy * dy;
                    if (dxy > cut)
                        continue;
                    const std::size_t row =
                        static_cast<std::size_t>(wrap(iy, ny)) * nz;
                    for (int iz = box.lo[2]; iz <= box.hi[2]; ++iz) {
                        const double dz =
                            grid.origin[2] + iz * h[2] - pos_bohr[a][2];
                        const double r2 = dxy + dz * dz;
                        if (r2 <= cut)
                            point(row + wrap(iz, nz), std::sqrt(r2));
                    }
                }
            }
        };
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int plane = 0; plane < planes; ++plane) {
            const double* density =
                rho.data() + static_cast<std::size_t>(plane) * ny * nz;
            std::fill(sum.begin(), sum.end(), 0.0);
            for (std::size_t a = 0; a < n; ++a)
                visit(plane, a, [&](std::size_t g, double r) {
                    sum[g] += hirshfeld_rho_free(Z[a], r);
                });
            for (std::size_t a = 0; a < n; ++a) {
                double total = 0.0;
                visit(plane, a, [&](std::size_t g, double r) {
                    if (density[g] > 0.0)
                        total += hirshfeld_rho_free(Z[a], r) / sum[g]
                                 * density[g] * r * r * r;
                });
                moment[static_cast<std::size_t>(plane) * n + a] = total;
            }
        }
    }
    std::vector<double> V_eff(n, 0.0);
    for (int plane = 0; plane < planes; ++plane)
        for (std::size_t a = 0; a < n; ++a)
            V_eff[a] +=
                grid.weight() * moment[static_cast<std::size_t>(plane) * n + a];

    std::vector<double> ratios(n);
    for (std::size_t a = 0; a < n; ++a) {
        if (!(v_free[a] > 0.0))
            throw std::runtime_error("GPW Hirshfeld: V_free must be positive");
        const double v = V_eff[a] / v_free[a];
        if (!(v > 0.0) || !std::isfinite(v))
            throw std::runtime_error("GPW Hirshfeld: non-positive or "
                                     "non-finite volume ratio for atom "
                                     + std::to_string(a));
        ratios[a] = v;
    }
    if (prof)
        std::fprintf(stderr,
                     "[gpw hirshfeld] atoms=%zu ngrid=%ld partition=%.0f ms\n",
                     n, grid.npts(),
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count());
    return ratios;
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
