#include "atomiverse/cpu/potentials/bond_table.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/internal/clamped_spline.h"
#include "internal/resolve_bonds.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ATV::cpu
{
BondTable::BondTable(const std::vector<std::vector<double>>& radii, const std::vector<std::vector<double>>& energies,
                     const std::vector<std::vector<double>>& forces, int points,
                     const std::vector<std::optional<std::array<double, 2>>>& fp, const std::string& interpolation)
    : spline_(interpolation == "spline")
{
    if (!spline_ && interpolation != "linear")
        throw std::invalid_argument("BondTable interpolation must be linear or spline");
    if (points < 3 || radii.empty() || energies.size() != radii.size() || forces.size() != radii.size() ||
        (!fp.empty() && fp.size() != radii.size()))
    {
        throw std::invalid_argument("BondTable: supply matching tables per "
                                    "type and at least three lookup points");
    }
    for (std::size_t t = 0; t < radii.size(); ++t)
    {
        const auto& x = radii[t];
        const auto& e = energies[t];
        const auto& f = forces[t];
        const auto n = x.size();
        if (n < 2 || e.size() != n || f.size() != n)
            throw std::invalid_argument("BondTable: supply at least two matching samples");
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(x[i]) || x[i] < 0 || (i && x[i] <= x[i - 1]) || !std::isfinite(e[i]) ||
                !std::isfinite(f[i]))
            {
                throw std::invalid_argument("BondTable: use finite samples and strictly increasing "
                                            "nonnegative radii");
            }
        }
        double step = (x.back() - x.front()) / (points - 1);
        if (!(step > 0) || !std::isfinite(1 / step) || x.front() + step == x.front())
            throw std::invalid_argument("BondTable: invalid grid spacing");
        const auto ends = fp.empty() ? std::nullopt : fp[t];
        const auto slopes =
            ends ? *ends : std::array{(f[1] - f[0]) / (x[1] - x[0]), (f.back() - f[n - 2]) / (x.back() - x[n - 2])};
        if (!std::isfinite(slopes[0]) || !std::isfinite(slopes[1]))
            throw std::invalid_argument("BondTable: use finite endpoint derivatives");
        const auto checked_curvature = [](const auto& knots, const auto& values, double left, double right) {
            auto d = internal::curvature(knots, values, left, right);
            if (!std::ranges::all_of(d, [](double value) { return std::isfinite(value); }))
                throw std::invalid_argument("BondTable: nonfinite spline curvature");
            return d;
        };
        auto de = checked_curvature(x, e, -f.front(), -f.back());
        auto df = checked_curvature(x, f, slopes[0], slopes[1]);
        Grid grid{x.front(), step, 1 / step, std::max(0., x.front() - step), x.back() + step, {}, {}};
        std::vector<double> knots(points);
        std::vector<double> energy(points);
        std::vector<double> force(points);
        std::size_t i = 0;
        for (int k = 0; k < points; ++k)
        {
            knots[k] = k == points - 1 ? x.back() : grid.lo + k * step;
            if (k && !(knots[k] > knots[k - 1]))
                throw std::invalid_argument("BondTable: lookup radii must increase");
            const auto sample = internal::sample_spline(x, e, f, de, df, knots[k], i);
            if (!std::isfinite(sample.first) || !std::isfinite(sample.second))
                throw std::invalid_argument("BondTable: resampling overflow");
            energy[k] = sample.first;
            force[k] = sample.second;
        }
        if (spline_)
        {
            de = checked_curvature(knots, energy, -force.front(), -force.back());
            df = checked_curvature(knots, force, slopes[0], slopes[1]);
            grid.cubic.reserve(points - 1);
            for (int k = 0; k < points - 1; ++k)
            {
                // Expand the second-derivative formula in b = (r - r_k)/step.
                // One cache line holds both cubics for a constant-time lookup.
                const auto coefficients = [&](const auto& y, const auto& d) {
                    const double l = d[k] * step * step / 6;
                    const double r = d[k + 1] * step * step / 6;
                    std::array c{y[k], y[k + 1] - y[k] - 2 * l - r, 3 * l, r - l};
                    if (!std::ranges::all_of(c, [](double v) { return std::isfinite(v); }))
                        throw std::invalid_argument("BondTable: nonfinite spline coefficients");
                    return c;
                };
                grid.cubic.push_back({coefficients(energy, de), coefficients(force, df)});
            }
        }
        else
        {
            grid.linear.reserve(points);
            for (int k = 0; k < points; ++k)
            {
                const auto line = [k, points](const auto& y) {
                    const double delta =
                        k < points - 1 ? y[k + 1] - y[k] : 2 * (y[k] - y[k - 1]) - (y[k - 1] - y[k - 2]);
                    if (!std::isfinite(delta))
                        throw std::invalid_argument("BondTable: resampling overflow");
                    return std::array{y[k], delta};
                };
                grid.linear.push_back({line(energy), line(force)});
            }
        }
        grids_.push_back(std::move(grid));
    }
}
void BondTable::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the bonds
void BondTable::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const bool rebuild = cache_.stale(ctx);
    const auto issue =
        rebuild ? internal::resolve_bonds(ctx, cache_, grids_.size(), "supply a table for every zero-based bond type")
                : std::string_view{};
    cache_.require_complete(ctx, "BondTable", issue);
    if (rebuild)
        cache_.mark_built(ctx);
    const int n_tuples = static_cast<int>(cache_.flat.size() / 3);
    std::atomic<bool> invalid{false};
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    md::ForcePass forces(ctx);
    const bool do_virial = ctx.stress_requested;

    // Every nonzero lattice translation spans at least one face height.
    // Stay below half the shortest height to leave room for roundoff.
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});

    const auto traverse = [&]<std::size_t N>(std::vector<Interval<N>> Grid::* column) {
        forces.for_each_chunk(
            n_tuples, cache_.rows, md::ForcePass::kMinTermsPerThread,
            [&](int begin, int end) {
                // Owners are ordered by row. Partners can be anywhere, including
                // across a chunk boundary or in the ghost shell.
                if (begin == end || !ctx.forces_requested)
                    return std::pair{0, 0};
                int lo = tup[3 * std::ptrdiff_t{begin}];
                int hi = tup[3 * (std::ptrdiff_t{end} - 1)];
                for (std::ptrdiff_t t = begin; t < end; ++t)
                {
                    lo = std::min(lo, tup[3 * t + 1]);
                    hi = std::max(hi, tup[3 * t + 1]);
                }
                return std::pair{lo, hi + 1};
            },
            [&](int c, int t_begin, int t_end, md::ForceRows tf) {
                double energy_total = 0;
                md::Voigt6 vir_local;

                // Hot loop over pre-resolved tuples (Newton-bond-ON: each bond is
                // owned by its first endpoint, stored once). Partner `j` may be
                // an owner or a ghost; ghost force halves ship home via CommBrick.
                for (std::ptrdiff_t t = t_begin; t < t_end; ++t)
                {
                    const int i = tup[3 * t + 0];
                    const int j = tup[3 * t + 1];
                    const int type = tup[3 * t + 2];

                    double dx = x_ptr[i] - x_ptr[j];
                    double dy = y_ptr[i] - y_ptr[j];
                    double dz = z_ptr[i] - z_ptr[j];
                    double rsq = dx * dx + dy * dy + dz * dz;
                    if (rsq >= interior * interior && std::isfinite(rsq))
                    {
                        f.box.min_image(dx, dy, dz);
                        rsq = dx * dx + dy * dy + dz * dz;
                    }

                    const auto& grid = grids_[type];
                    const double r = std::sqrt(rsq);
                    // Reciprocal rounding can move either open endpoint into a cell.
                    if (!(r > grid.lower_limit && r < grid.upper_limit))
                    {
                        invalid.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    // A distance just inside a limit can round to an exterior index.
                    const double u = (r - grid.lo) * grid.inverse;
                    const auto& entries = grid.*column;
                    const int k = static_cast<int>(std::clamp(u, 0., static_cast<double>(entries.size() - 1)));
                    // Continue the last real cubic above the final knot (b > 1).
                    const double b = (r - (grid.lo + k * grid.step)) * grid.inverse;
                    const auto value = [b](const std::array<double, N>& a) {
                        if constexpr (N == 4)
                            return ((a[3] * b + a[2]) * b + a[1]) * b + a[0];
                        return a[0] + b * a[1];
                    };
                    const auto& p = entries[k];
                    energy_total += value(p.energy);
                    if (!ctx.forces_requested && !do_virial)
                        continue;
                    const double fpair = value(p.force) / r;
                    const double fx_val = fpair * dx;
                    const double fy_val = fpair * dy;
                    const double fz_val = fpair * dz;

                    if (ctx.forces_requested)
                    {
                        tf.fx[i] += fx_val;
                        tf.fx[j] -= fx_val;
                        tf.fy[i] += fy_val;
                        tf.fy[j] -= fy_val;
                        tf.fz[i] += fz_val;
                        tf.fz[j] -= fz_val;
                    }

                    if (do_virial)
                        vir_local.add_pair(dx, dy, dz, fx_val, fy_val, fz_val);
                }
                forces.store(c, energy_total, vir_local);
            });
    };
    if (spline_)
        traverse(&Grid::cubic);
    else
        traverse(&Grid::linear);
    int bad = static_cast<int>(invalid.load(std::memory_order_relaxed));
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
        throw std::runtime_error("BondTable: use positive distances within the lookup range");
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyBond) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}
void BondTable::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
