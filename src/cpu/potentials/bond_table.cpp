// Linear lookup convention from LAMMPS stable_22Jul2025 MOLECULE/bond_table.cpp.
#include "atomiverse/cpu/potentials/bond_table.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu {
namespace {
// Clamped cubic spline. Eliminate the lower diagonal, then solve for
// second derivatives from right to left.
std::vector<double> curvature(const std::vector<double>& x,
                              const std::vector<double>& y, double left,
                              double right) {
    const auto n = x.size();
    std::vector<double> upper(n), rhs(n);
    auto slope = [&](size_t i) {
        return (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    };
    upper[0] = 0.5;
    rhs[0] = 3 * (slope(0) - left) / (x[1] - x[0]);
    for (size_t i = 1; i + 1 < n; ++i) {
        double a = x[i] - x[i - 1], b = x[i + 1] - x[i];
        double diag = 2 * (a + b) - a * upper[i - 1];
        upper[i] = b / diag;
        rhs[i] = (6 * (slope(i) - slope(i - 1)) - a * rhs[i - 1]) / diag;
    }
    rhs.back() =
        (6 * (right - slope(n - 2)) / (x.back() - x[n - 2]) - rhs[n - 2])
        / (2 - upper[n - 2]);
    for (size_t i = n - 1; i > 0; --i)
        rhs[i - 1] -= upper[i - 1] * rhs[i];
    return rhs;
}
} // namespace
BondTable::BondTable(
    const std::vector<std::vector<double>>& radii,
    const std::vector<std::vector<double>>& energies,
    const std::vector<std::vector<double>>& forces, int points,
    const std::vector<std::optional<std::array<double, 2>>>& fp) {
    if (points < 3 || radii.empty() || energies.size() != radii.size()
        || forces.size() != radii.size()
        || (!fp.empty() && fp.size() != radii.size()))
        throw std::invalid_argument("BondTable: supply matching tables per "
                                    "type and at least three lookup points");
    for (size_t t = 0; t < radii.size(); ++t) {
        const auto &x = radii[t], &e = energies[t], &f = forces[t];
        const auto n = x.size();
        if (n < 2 || e.size() != n || f.size() != n)
            throw std::invalid_argument(
                "BondTable: supply at least two matching samples");
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(x[i]) || x[i] < 0 || (i && x[i] <= x[i - 1])
                || !std::isfinite(e[i]) || !std::isfinite(f[i]))
                throw std::invalid_argument(
                    "BondTable: use finite samples and strictly increasing "
                    "nonnegative radii");
        double step = (x.back() - x.front()) / (points - 1);
        if (!(step > 0) || !std::isfinite(1 / step)
            || x.front() + step == x.front())
            throw std::invalid_argument("BondTable: invalid grid spacing");
        const auto slopes =
            !fp.empty() && fp[t]
                ? *fp[t]
                : std::array{(f[1] - f[0]) / (x[1] - x[0]),
                             (f.back() - f[n - 2]) / (x.back() - x[n - 2])};
        if (!std::isfinite(slopes[0]) || !std::isfinite(slopes[1]))
            throw std::invalid_argument(
                "BondTable: use finite endpoint derivatives");
        auto de = curvature(x, e, -f.front(), -f.back()),
             df = curvature(x, f, slopes[0], slopes[1]);
        Grid grid{x.front(), step, 1 / step, {}};
        auto& v = grid.entries;
        v.resize(points);
        size_t i = 0;
        for (int k = 0; k < points; ++k) {
            double r = grid.lo + k * step;
            while (i + 2 < n && x[i + 1] < r)
                ++i;
            double h = x[i + 1] - x[i], a = (x[i + 1] - r) / h,
                   b = (r - x[i]) / h;
            auto sample = [&](const auto& y, const auto& d) {
                return a * y[i] + b * y[i + 1]
                       + ((a * a * a - a) * d[i] + (b * b * b - b) * d[i + 1])
                             * h * h / 6;
            };
            v[k] = {sample(e, de), sample(f, df), 0, 0};
            if (k) {
                v[k - 1].de = v[k].energy - v[k - 1].energy;
                v[k - 1].df = v[k].force - v[k - 1].force;
            }
        }
        v.back().de = 2 * v[points - 2].de - v[points - 3].de;
        v.back().df = 2 * v[points - 2].df - v[points - 3].df;
        for (auto p : v)
            if (!std::isfinite(p.de) || !std::isfinite(p.df))
                throw std::invalid_argument("BondTable: resampling overflow");
        grids_.push_back(std::move(grid));
    }
}
void BondTable::build(const BuildContext& ctx) {
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity()
                        * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void BondTable::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto num_bond = f.span(kAtom_num_bond);
    const auto bond_atom = f.span(kAtom_bond_atom);
    const auto bond_type = f.span(kAtom_bond_type);

    // Single source of truth for owned/ghost counts + bounded tag→local
    // resolution. `n_local` = owners to iterate; `n_force` = owners + ghosts,
    // the extent the chunk force buffers and the reduction touch (NOT
    // `Frame::n_total()`, which is the global atom count in multi-rank).
    // `resolve()` returns -1 for any tag that is absent or maps outside
    // `[0, n_force)`; incomplete topology fails collectively before evaluation.
    const md::ResolveView rv(ctx);
    const int nlocal = rv.n_local();

    // Tuple cache: tag→local hash resolution happens only when row
    // indices may have moved (migration / halo full rebuild), not every
    // step. Layout: {i, j, type} per bond.
    int invalid_type = 0;
    const bool rebuild = cache_.stale(ctx);
    if (rebuild) {
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        // For a complete local index, try the row implied by consecutive
        // tags. Verify each hit against the live column so permutations and
        // gaps still resolve correctly. Ghosts always use the runtime map.
        const auto tags = f.span(kAtom_tag);
        const bool local =
            !multi_rank_dd(ctx.runtime) && nlocal == rv.n_force()
            && f.meta.get(kTagIndex).size() == static_cast<std::size_t>(nlocal);
        const std::uint64_t extent = local ? nlocal : 0;
        const std::uint64_t first = nlocal ? tags[0] : 0;
        for (int i = 0; i < nlocal; ++i) {
            const int nb = num_bond[i];
            for (int m = 0; m < nb; ++m) {
                const int type = bond_type(i, m);
                if (type < 0
                    || static_cast<std::size_t>(type) >= grids_.size()) {
                    invalid_type = 1;
                    continue;
                }
                const TagInt partner = bond_atom(i, m);
                const std::uint64_t row =
                    static_cast<std::uint64_t>(partner) - first;
                const int j = row < extent && tags[row] == partner
                                  ? static_cast<int>(row)
                                  : rv.resolve(partner);
                if (j < 0) {
                    ++cache_.dropped_at_build;
                    continue;
                }
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(type);
            }
        }
    }
#ifdef ATV_HAS_MPI
    // A peer may be rebuilding even when our own cache is current.
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &invalid_type, 1, MPI_INT, MPI_MAX,
                      ctx.runtime.md.dd->cart_comm);
#endif
    if (invalid_type) {
        cache_.clear();
        throw std::invalid_argument(
            "BondTable: supply a table for every raw bond type "
            "(0 <= type < tables.size())");
    }
    cache_.require_complete(ctx, "BondTable");
    if (rebuild) {
        cache_.mark_built(ctx);
    }
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 3;
    std::atomic<bool> invalid{false};
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    // Open this launch's chunks of the Runtime's accumulators once, before
    // the parallel region (see md::ForcePass).
    md::ForcePass forces(ctx);
    const bool do_virial = ctx.stress_requested; // LAMMPS vflag

    // Every nonzero lattice translation spans at least one face height.
    // Stay below half the shortest height to leave room for roundoff.
    const double interior =
        0.49
        * std::min(
            {f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});

    // Stiff bonds contribute significantly to the stress tensor. Each chunk
    // keeps its own energy and virial and stores them once; ForcePass sums
    // the chunks in order (deterministic for a given thread count).
    forces.for_each_chunk(
        n_tuples, rv.n_force(), md::ForcePass::kMinTermsPerThread,
        [&](int begin, int end) {
            // Owners are ordered by row. Partners can be anywhere, including
            // across a chunk boundary or in the ghost shell.
            if (begin == end || !ctx.forces_requested)
                return std::pair{0, 0};
            int lo = tup[3 * begin], hi = tup[3 * (end - 1)];
            for (int t = begin; t < end; ++t) {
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
            for (int t = t_begin; t < t_end; ++t) {
                const int i = tup[3 * t + 0];
                const int j = tup[3 * t + 1];
                const int type = tup[3 * t + 2];

                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                double rsq = dx * dx + dy * dy + dz * dz;
                if (!(rsq < interior * interior)) {
                    f.box.min_image(dx, dy, dz);
                    rsq = dx * dx + dy * dy + dz * dz;
                }

                const auto& grid = grids_[type];
                double r = std::sqrt(rsq);
                double u = (r - grid.lo) * grid.inverse;
                // Truncation toward zero admits one open interval below lo.
                if (!(r > 0 && u > -1 && u < grid.entries.size())) {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                int k = static_cast<int>(u);
                double fraction =
                    (r - (grid.lo + k * grid.step)) * grid.inverse;
                const auto& p = grid.entries[k];
                energy_total += p.energy + fraction * p.de;
                double fpair = (p.force + fraction * p.df) / r;
                const double fx_val = fpair * dx;
                const double fy_val = fpair * dy;
                const double fz_val = fpair * dz;

                if (ctx.forces_requested) {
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
    int bad = invalid.load(std::memory_order_relaxed);
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX,
                      ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
        throw std::runtime_error(
            "BondTable: use positive distances within the lookup range");
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyBond) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}
void BondTable::destroy(const DestroyContext&) { cache_.clear(); }
} // namespace ATV::cpu
