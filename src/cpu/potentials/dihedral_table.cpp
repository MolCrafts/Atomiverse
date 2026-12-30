// Periodic table of a tabulated dihedral: cubic spline of the input rows, then
// linear lookup on a uniform grid.
#include "atomiverse/cpu/potentials/dihedral_table.h"
#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/dihedral_table_cut.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace ATV::cpu
{
namespace
{
constexpr double turn = 2 * std::numbers::pi;

// Eliminate the first n-1 unknowns, retaining the last column as a
// border. The periodic spline matrix is symmetric positive definite.
std::vector<double> curvatures(const std::vector<double>& h, const std::vector<double>& y)
{
    const auto n = y.size();
    const auto last = n - 1;
    std::vector<double> d(n);
    std::vector<double> rhs(n);
    std::vector<double> border(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto p = (i + n - 1) % n;
        d[i] = 2 * (h[p] + h[i]);
        rhs[i] = 6 * ((y[(i + 1) % n] - y[i]) / h[i] - (y[i] - y[p]) / h[p]);
    }
    border[0] = h[last];
    border[last - 1] += h[last - 1];
    for (std::size_t i = 0; i < last; ++i)
    {
        const double b = border[i] / d[i];
        d[last] -= b * border[i];
        rhs[last] -= b * rhs[i];
        if (i + 1 < last)
        {
            const double a = h[i] / d[i];
            d[i + 1] -= a * h[i];
            rhs[i + 1] -= a * rhs[i];
            border[i + 1] -= a * border[i];
        }
    }
    rhs[last] /= d[last];
    for (auto i = last; i-- > 0;)
    {
        rhs[i] -= border[i] * rhs[last];
        if (i + 1 < last)
            rhs[i] -= h[i] * rhs[i + 1];
        rhs[i] /= d[i];
    }
    return rhs;
}

void check_samples(const std::vector<double>& x, const std::vector<double>& e, const std::vector<double>& f)
{
    const auto n = x.size();
    if (n < 2 || n != e.size() || (!f.empty() && n != f.size()))
    {
        throw std::invalid_argument("DihedralTable: supply at least two matching samples per type "
                                    "or an empty torque row");
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(x[i]) || !std::isfinite(e[i]) || (!f.empty() && !std::isfinite(f[i])) ||
            (i && x[i] <= x[i - 1]) || x[i] - x.front() >= turn)
        {
            throw std::invalid_argument("DihedralTable: supply finite samples at increasing angles "
                                        "spanning less than one turn");
        }
    }
}

/// Distance from every knot to the next one around the circle.
/// @param x Knots in (-pi, pi]; `first` is the smallest.
/// @throws std::invalid_argument when the torques contradict the energies.
std::vector<double> knot_widths(const std::vector<double>& x, const std::vector<double>& e,
                                const std::vector<double>& f, std::size_t first)
{
    const auto n = x.size();
    std::vector<double> widths(n);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto prev = (i + n - 1) % n;
        const auto next = (i + 1) % n;
        const double left = x[i] - (x[prev] - (i == first ? turn : 0));
        const double right = (x[next] + (next == first ? turn : 0)) - x[i];
        if (left <= 0 || right <= 0)
            throw std::invalid_argument("DihedralTable: indistinguishable periodic knots");
        widths[i] = right;
        if (f.empty() || f[i] == 0)
            continue;
        // Each adjacent slope is weighted by its own interval.
        const double estimate = (e[prev] - e[next]) / (left + right);
        const double ratio = estimate / f[i];
        if (estimate != 0 && (ratio < 0.5 || ratio > 2))
            ++bad;
    }
    if (bad > 2 && bad > n / 2)
        throw std::invalid_argument("DihedralTable: inconsistent torques and energies");
    return widths;
}

// For two consecutive directed bonds u,v the bend cosine is -u·v/(|u||v|).
// Differentiate acos once, reusing the plane normal for |u||v|sin(theta).
struct Bend
{
    double weight = 1;
    double slope = 0;
    double dot = 0;
    double outer_sq = 0;

    void project(double scale, double middle_sq, double ux, double uy, double uz, double vx, double vy, double vz,
                 double& ax, double& ay, double& az, double& bx, double& by, double& bz, double& cx, double& cy,
                 double& cz) const
    {
        if (slope == 0)
            return;
        const double factor = scale * slope;
        const double p = dot / outer_sq;
        const double q = dot / middle_sq;
        auto apply = [&](double u, double v, double& a, double& b, double& c) {
            const double left = factor * (v - p * u);
            const double right = factor * (q * v - u);
            a += left;
            b -= left + right;
            c += right;
        };
        apply(ux, vx, ax, bx, cx);
        apply(uy, vy, ay, by, cy);
        apply(uz, vz, az, bz, cz);
    }
};
} // namespace

DihedralTable::DihedralTable(Samples angles, const Samples& energies, const Samples& torques, int points, bool spline)
    : points_(points), inv_step_(points / turn)
{
    if (points < 3 || angles.empty() || angles.size() != energies.size() || angles.size() != torques.size() ||
        angles.size() > (spline ? cubic_.max_size() : grid_.max_size()) / points_)
    {
        throw std::invalid_argument("DihedralTable: supply matching type rows "
                                    "and at least three grid points");
    }
    if (spline)
    {
        cubic_.reserve(angles.size() * points_);
    }
    else
    {
        grid_.reserve(angles.size() * points_);
    }
    std::vector<Entry> row(points_);
    for (std::size_t t = 0; t < angles.size(); ++t)
    {
        auto& x = angles[t];
        const auto& e = energies[t];
        const auto& f = torques[t];
        check_samples(x, e, f);
        // Center knots and grid on zero. Shifting a tiny negative knot
        // by a full turn can round it to the same value as zero.
        for (auto& a : x)
            a = std::remainder(a, turn);
        sample_grid_(x, e, f, spline, row);
        if (spline)
        {
            append_cubic_(row, !f.empty());
        }
        else
        {
            append_linear_(row, !f.empty());
        }
    }
}

void DihedralTable::sample_grid_(const std::vector<double>& x, const std::vector<double>& e,
                                 const std::vector<double>& f, bool spline, std::vector<Entry>& row) const
{
    const auto n = x.size();
    const std::size_t first = std::ranges::min_element(x) - x.begin();
    const auto widths = knot_widths(x, e, f, first);
    const bool torques = !f.empty();
    const auto ec = spline ? curvatures(widths, e) : std::vector<double>{};
    const auto tc = spline && torques ? curvatures(widths, f) : std::vector<double>{};
    const int points = static_cast<int>(points_);
    // Walk the sorted knots once, retaining the original column indices.
    std::size_t cursor = first;
    for (int j = -points / 2; j < points - points / 2; ++j)
    {
        const double phi = j / inv_step_;
        while (cursor < first + n && x[cursor % n] <= phi)
            ++cursor;
        const auto hi = cursor % n;
        const auto lo = (hi + n - 1) % n;
        const double a = x[lo] - (cursor == first ? turn : 0);
        const double b = x[hi] + (cursor == first + n ? turn : 0);
        const double fraction = (phi - a) / (b - a);
        auto& entry = row[j < 0 ? j + points : j];
        entry.energy = std::lerp(e[lo], e[hi], fraction);
        if (torques)
            entry.torque = std::lerp(f[lo], f[hi], fraction);
        if (spline)
        {
            const double r = fraction;
            const double l = 1 - r;
            const double scale = (b - a) * (b - a) / 6;
            const double left = (l * l * l - l) * scale;
            const double right = (r * r * r - r) * scale;
            entry.energy += left * ec[lo] + right * ec[hi];
            if (torques)
                entry.torque += left * tc[lo] + right * tc[hi];
        }
    }
}

void DihedralTable::append_linear_(std::vector<Entry>& row, bool torques)
{
    for (std::size_t j = 0; !torques && j < points_; ++j)
    {
        row[j].torque = (row[(j + points_ - 1) % points_].energy - row[(j + 1) % points_].energy) * (0.5 * inv_step_);
    }
    for (std::size_t j = 0; j < points_; ++j)
    {
        const auto& next = row[(j + 1) % points_];
        row[j].de = next.energy - row[j].energy;
        row[j].dt = next.torque - row[j].torque;
        if (!std::isfinite(row[j].de) || !std::isfinite(row[j].dt))
            throw std::invalid_argument("DihedralTable: grid difference overflow");
        grid_.push_back(row[j]);
    }
}

void DihedralTable::append_cubic_(std::vector<Entry>& row, bool torques)
{
    // Unit grid spacing makes curvatures derivatives in bin coordinates.
    const std::vector<double> widths(points_, 1);
    std::vector<double> values(points_);
    std::ranges::transform(row, values.begin(), &Entry::energy);
    const auto ec = curvatures(widths, values);
    std::vector<double> tc;
    if (torques)
    {
        std::ranges::transform(row, values.begin(), &Entry::torque);
        tc = curvatures(widths, values);
    }
    for (std::size_t j = 0; j < points_; ++j)
    {
        const auto k = (j + 1) % points_;
        auto& c = cubic_.emplace_back();
        c.e2 = ec[j] / 2;
        c.e3 = (ec[k] - ec[j]) / 6;
        row[j].de = row[k].energy - row[j].energy;
        row[j].de -= c.e2 + c.e3;
        if (torques)
        {
            c.t2 = tc[j] / 2;
            c.t3 = (tc[k] - tc[j]) / 6;
            row[j].dt = row[k].torque - row[j].torque;
            row[j].dt -= c.t2 + c.t3;
        }
        else
        {
            row[j].torque = -inv_step_ * row[j].de;
            row[j].dt = -2 * inv_step_ * c.e2;
            c.t2 = -3 * inv_step_ * c.e3;
            c.t3 = 0;
        }
        for (double v : {c.e2, c.e3, c.t2, c.t3, row[j].torque, row[j].de, row[j].dt})
        {
            if (!std::isfinite(v))
                throw std::invalid_argument("DihedralTable: cubic coefficient overflow");
        }
        c.entry = row[j];
    }
}

void DihedralTable::build(const BuildContext& ctx)
{
    const std::size_t width = ctx.frame.meta.get(kDihedralPerAtom);
    const std::size_t capacity = ctx.frame.capacity();
    if (capacity && width > std::numeric_limits<int>::max() / 5 / capacity)
        throw std::length_error("DihedralTable: too many tuples");
    cache_.flat.reserve(5 * capacity * width);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void DihedralTable::launch(const LaunchContext& ctx)
{
    if (uses_spline())
    {
        accumulate<true>(ctx);
    }
    else
    {
        accumulate<false>(ctx);
    }
}

void DihedralTableCut::launch(const LaunchContext& ctx)
{
    const std::span<const Taper> tapers{taper_};
    if (uses_spline())
    {
        accumulate<true>(ctx, tapers);
    }
    else
    {
        accumulate<false>(ctx, tapers);
    }
}

template <bool Spline, typename Tapers>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the dihedrals
void DihedralTable::accumulate(const LaunchContext& ctx, Tapers tapers)
{
    constexpr bool cut = !std::is_same_v<Tapers, std::nullptr_t>;
    auto& f = ctx.frame;
    const bool rebuild = cache_.stale(ctx);
    const auto table_count = (Spline ? cubic_.size() : grid_.size()) / points_;
    std::string_view issue;
    if constexpr (cut)
    {
        if (tapers.size() != table_count)
            issue = "supply one bend taper per dihedral table";
    }
    if (rebuild && issue.empty())
    {
        const auto count = f.span(kAtom_num_dihedral);
        const auto atom = f.span(kAtom_dihedral_atom);
        const auto type = f.span(kAtom_dihedral_type);
        const md::ResolveView rv(ctx);
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        cache_.rows = 0;
        for (int j = 0; j < rv.n_local(); ++j)
        {
            if (count[j] < 0 || count[j] > f.meta.get(kDihedralPerAtom) ||
                static_cast<std::size_t>(count[j]) > (cache_.flat.capacity() - cache_.flat.size()) / 5)
            {
                issue = "invalid tuple count or topology exceeds setup capacity";
                continue;
            }
            for (int m = 0; m < count[j]; ++m)
            {
                const int t = type(j, m);
                if (t < 0 || static_cast<std::size_t>(t) >= table_count)
                {
                    issue = "supply a table for every zero-based dihedral type";
                    continue;
                }
                const int i = rv.resolve(atom(j, 3 * m));
                const int k = rv.resolve(atom(j, 3 * m + 1));
                const int l = rv.resolve(atom(j, 3 * m + 2));
                if (i < 0 || k < 0 || l < 0)
                {
                    ++cache_.dropped_at_build;
                    continue;
                }
                cache_.flat.insert(cache_.flat.end(), {i, j, k, l, t});
                cache_.rows = std::max({cache_.rows, i + 1, j + 1, k + 1, l + 1});
            }
        }
    }
    cache_.require_complete(ctx, "DihedralTable", issue);
    if (rebuild)
        cache_.mark_built(ctx);
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 5;
    std::atomic<bool> invalid{false};
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    md::ForcePass forces(ctx);

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    forces.for_each_chunk(
        n_tuples, cache_.rows, md::ForcePass::kMinTermsPerThread, [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            // Hot loop over pre-resolved tuples: atom `i2` (2nd of the
            // i-j-k-l quadruple) owns the dihedral; partners may be ghosts.
            for (int t = t_begin; t < t_end; ++t)
            {
                const int i1 = tup[5 * t + 0];
                const int i2 = tup[5 * t + 1];
                const int i3 = tup[5 * t + 2];
                const int i4 = tup[5 * t + 3];
                const int type = tup[5 * t + 4];
                dihedral_geom::Geometry g;
                const bool ok = dihedral_geom::fill(
                    x_ptr[i1], y_ptr[i1], z_ptr[i1], x_ptr[i2], y_ptr[i2], z_ptr[i2], x_ptr[i3], y_ptr[i3], z_ptr[i3],
                    x_ptr[i4], y_ptr[i4], z_ptr[i4],
                    [&](double& ax, double& ay, double& az) { f.box.min_image(ax, ay, az); }, g);
                if (!ok)
                    continue;

                double u = std::atan2(g.sin_phi, g.cos_phi) * inv_step_;
                if (!std::isfinite(u))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                if (u < 0)
                    u += points_;
                if (u >= points_)
                    u = 0;
                const auto index = static_cast<std::size_t>(u);
                const double fraction = u - index;
                const auto bin = type * points_ + index;
                const auto& entry = Spline ? cubic_[bin].entry : grid_[bin];
                double de = entry.de;
                double dt = entry.dt;
                if constexpr (Spline)
                {
                    const auto& coeff = cubic_[bin];
                    de += fraction * (coeff.e2 + fraction * coeff.e3);
                    dt += fraction * (coeff.t2 + fraction * coeff.t3);
                }
                const double energy = entry.energy + fraction * de;
                Bend alpha;
                Bend beta;
                if constexpr (cut)
                {
                    const auto& taper = tapers[type];
                    auto bend = [&](double x, double y, double z) {
                        const double dot = x * g.b2x + y * g.b2y + z * g.b2z;
                        const double sq = x * x + y * y + z * z;
                        const double cosine = -dot / (std::sqrt(sq) * g.b2_len);
                        if (cosine >= taper.cosine)
                            return Bend{taper.amplitude};
                        const double r = (std::acos(std::clamp(cosine, -1., 1.)) - taper.onset) * taper.inverse_width;
                        return Bend{taper.amplitude * (1 - r * r), -2 * taper.amplitude * r * taper.inverse_width, dot,
                                    sq};
                    };
                    alpha = bend(g.b1x, g.b1y, g.b1z);
                    beta = bend(g.b3x, g.b3y, g.b3z);
                }
                const double weight = alpha.weight * beta.weight;
                energy_total += energy * weight;
                if (!ctx.forces_requested && !ctx.stress_requested)
                    continue;
                double torque = (entry.torque + fraction * dt) * weight;
                if constexpr (cut)
                {
                    // A signed sine floor in dE/dcos(phi) is equivalent to
                    // damping only the torsion projection near planar tuples.
                    torque *= std::min(1.0, std::abs(g.sin_phi) * 1e7);
                }
                double f1x = 0;
                double f1y = 0;
                double f1z = 0;
                double f2x = 0;
                double f2y = 0;
                double f2z = 0;
                double f3x = 0;
                double f3y = 0;
                double f3z = 0;
                double f4x = 0;
                double f4y = 0;
                double f4z = 0;
                dihedral_geom::forces_from_dE_dphi(g, -torque, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y,
                                                   f4z);

                if constexpr (cut)
                {
                    // Product rule without division: one slope survives at a single zero.
                    const double middle_sq = g.b2_len * g.b2_len;
                    alpha.project(energy * beta.weight * g.n1_inv, middle_sq, g.b1x, g.b1y, g.b1z, g.b2x, g.b2y, g.b2z,
                                  f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z);
                    // Reverse both legs for beta so its outer atom is first.
                    beta.project(energy * alpha.weight * g.n2_inv, middle_sq, -g.b3x, -g.b3y, -g.b3z, -g.b2x, -g.b2y,
                                 -g.b2z, f4x, f4y, f4z, f3x, f3y, f3z, f2x, f2y, f2z);
                }
                if (ctx.forces_requested)
                {
                    tf.fx[i1] += f1x;
                    tf.fy[i1] += f1y;
                    tf.fz[i1] += f1z;
                    tf.fx[i2] += f2x;
                    tf.fy[i2] += f2y;
                    tf.fz[i2] += f2z;
                    tf.fx[i3] += f3x;
                    tf.fy[i3] += f3y;
                    tf.fz[i3] += f3z;
                    tf.fx[i4] += f4x;
                    tf.fy[i4] += f4y;
                    tf.fz[i4] += f4z;
                }

                if (ctx.stress_requested)
                {
                    // Virial: (-b1)⊗F1 + b2⊗(F3+F4) + b3⊗F4.
                    vir_local.add_pair(-g.b1x, -g.b1y, -g.b1z, f1x, f1y, f1z);
                    vir_local.add_pair(g.b2x, g.b2y, g.b2z, f3x + f4x, f3y + f4y, f3z + f4z);
                    vir_local.add_pair(g.b3x, g.b3y, g.b3z, f4x, f4y, f4z);
                }
            }
            forces.store(c, energy_total, vir_local);
        });
    // Empty ranks also participate in the geometry verdict.
    int bad = invalid.load(std::memory_order_relaxed);
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
        throw std::runtime_error("DihedralTable: nonfinite torsion angle");
    const double energy_total = forces.energy();
    const md::Voigt6 vir = forces.virial();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyDihedral) += energy_total;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}

void DihedralTable::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
