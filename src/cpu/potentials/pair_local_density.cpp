#include "atomiverse/cpu/potentials/pair_local_density.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/potentials/internal/clamped_spline.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu
{
// Sanyal and Shell, doi:10.1063/1.4958629 and doi:10.1021/acs.jpcb.7b12446.
PairLocalDensity::PairLocalDensity(std::vector<Window> windows)
    : PairPotential(0), windows_(std::move(windows)), energies_(windows_.size())
{
    if (windows_.empty())
        throw std::invalid_argument("LocalDensity needs at least one window");
    for (const auto& [inner, outer, centers, donors, lo, hi, y] : windows_)
    {
        const double width = outer * outer - inner * inner;
        if (!(inner >= 0 && outer > inner && width > 0 && std::isfinite(width) && std::isfinite(12 / width)))
        {
            throw std::invalid_argument(
                "LocalDensity needs finite 0 <= inner < outer with representable squared width");
        }
        set_pair_cutoff_(std::max(pair_cutoff(), outer));
        if (centers.empty() || donors.empty())
            throw std::invalid_argument("LocalDensity needs nonempty center and neighbor type sets");
        if (y.size() < 2 || !(hi > lo && std::isfinite(hi - lo)))
            throw std::invalid_argument("LocalDensity needs increasing density bounds and at least two samples");
        const double inverse = static_cast<double>(y.size() - 1) / (hi - lo);
        if (!std::isfinite(inverse))
            throw std::invalid_argument("LocalDensity density spacing is too small");
        // Fit on sample indices. The physical derivative below restores the grid scale.
        std::vector<double> knots(y.size());
        std::iota(knots.begin(), knots.end(), 0.);
        const auto q = internal::curvature(knots, y, 0, 0);
        auto& table = tables_.emplace_back(Table{inverse, {}});
        table.intervals.reserve(y.size() - 1);
        for (std::size_t i = 0; i + 1 < y.size(); ++i)
        {
            const double b = y[i + 1] - y[i] - (2 * q[i] + q[i + 1]) / 6;
            const double c = q[i] / 2;
            const double d = (q[i + 1] - q[i]) / 6;
            if (!std::isfinite((std::abs(b) + 2 * std::abs(c) + 3 * std::abs(d)) * inverse))
                throw std::invalid_argument("LocalDensity needs finite samples and representable spline derivatives");
            table.intervals.push_back({y[i], b, c, d});
        }
    }
    index_types();
}

// Group IDs with identical membership so sparse IDs and broad type sets
// do not expand the ordered-pair table. Group zero includes all spectators.
void PairLocalDensity::index_types()
{
    using Membership = std::vector<unsigned char>;
    std::map<int, Membership> masks;
    for (std::size_t k = 0; k < windows_.size(); ++k)
    {
        auto mark = [&](const std::vector<int>& ids, unsigned char bit) {
            for (int id : ids)
            {
                auto& mask = masks.try_emplace(id, windows_.size()).first->second;
                if (id < 0 || (mask[k] & bit))
                    throw std::invalid_argument("LocalDensity needs unique nonnegative IDs within each type set");
                mask[k] |= bit;
            }
        };
        mark(std::get<2>(windows_[k]), 1);
        mark(std::get<3>(windows_[k]), 2);
    }
    if (windows_.size() != masks.size() * masks.size())
        ATV_WARN("LocalDensity has {} windows for {} participating types", windows_.size(), masks.size());

    std::vector<Membership> groups(1, Membership(windows_.size()));
    for (const auto& [id, mask] : masks)
    {
        const auto it = std::ranges::find(groups, mask);
        types_[id] = it - groups.begin();
        if (it == groups.end())
            groups.push_back(mask);
    }
    if (groups.size() > contacts_.max_size() / groups.size())
        throw std::length_error("LocalDensity type table too large");
    for (const auto& a : groups)
    {
        auto& active = centers_.emplace_back();
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            if ((a[k] & 1) != 0)
                active.push_back(k);
        }
        for (const auto& b : groups)
        {
            auto& pair = contacts_.emplace_back();
            for (std::size_t k = 0; k < a.size(); ++k)
            {
                const bool to_i = (a[k] & 1) != 0 && (b[k] & 2) != 0;
                const bool to_j = (b[k] & 1) != 0 && (a[k] & 2) != 0;
                if (!to_i && !to_j)
                    continue;
                const auto& w = windows_[k];
                const double low = std::get<0>(w) * std::get<0>(w);
                const double high = std::get<1>(w) * std::get<1>(w);
                pair.push_back({low, high, 1 / (high - low), k, to_i, to_j});
            }
        }
    }
}

void PairLocalDensity::build(const BuildContext& ctx)
{
    const auto n = static_cast<std::size_t>(ctx.frame.capacity());
    if (n > sites_.max_size() / windows_.size())
        throw std::length_error("LocalDensity site table too large");
    group_.resize(n);
    sites_.resize(n * windows_.size());
    counts_.resize(n);
    partners_.reserve(n * md::kPairChunk);
    loop_.build(ctx);
}

md::PairRows PairLocalDensity::accumulate(const Frame& frame, const PairList& list, const int* owner)
{
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto stride = windows_.size();
    auto rows = md::PairRows::of(list);
    // A type change can alter the filtered rows even without a list rebuild.
    // Walk the original list directly if it exceeds the reserved scratch.
    const bool filter = list.neighbors.size() <= partners_.capacity();
    if (filter)
    {
        partners_.resize(list.neighbors.size());
        rows.numneigh = counts_.data();
        rows.neighbors = partners_.data();
        loop_.reset();
    }
    for (int row = 0; row < list.inum; ++row)
    {
        const int i = list.ilist[row];
        const auto* pairs = contacts_.data() + group_[i] * centers_.size();
        double* left = sites_.data() + i * stride;
        const int first = list.firstneigh[i];
        if (filter)
        {
            // Compact in list order for both passes. Keep the image for geometry
            // and select by owner membership in either direction.
            int count = 0;
            for (int p = 0; p < list.numneigh[i]; ++p)
            {
                const int image = list.neighbors[first + p];
                const int j = owner ? owner[image] : image;
                partners_[first + count] = image;
                count += static_cast<int>(!pairs[group_[j]].empty());
            }
            counts_[i] = count;
        }
        for (int p = 0; p < rows.numneigh[i]; ++p)
        {
            const int image = rows.neighbors[first + p];
            const int j = owner ? owner[image] : image;
            const double dx = static_cast<double>(x[i]) - x[image];
            const double dy = static_cast<double>(y[i]) - y[image];
            const double dz = static_cast<double>(z[i]) - z[image];
            const double s = dx * dx + dy * dy + dz * dz;
            for (const auto& c : pairs[group_[j]])
            {
                if (s >= c.high)
                    continue;
                const double t = std::max(0., (s - c.low) * c.inverse_width);
                const double w = (1 - t) * (1 - t) * (1 + 2 * t);
                if (c.to_i)
                    left[c.channel] += w;
                if (c.to_j)
                    sites_[j * stride + c.channel] += w;
            }
        }
    }
    return rows;
}

// Replace densities in place with dE/d(rho). Every selected center contributes
// once, including isolated sites. Both endpoint tangents are horizontal.
void PairLocalDensity::embed(int count)
{
    std::ranges::fill(energies_, 0.);
    for (int i = 0; i < count; ++i)
    {
        for (auto k : centers_[group_[i]])
        {
            double& rho = sites_[i * windows_.size() + k];
            const auto& [inner, outer, centers, donors, lo, hi, y] = windows_[k];
            if (rho <= lo || rho >= hi)
            {
                energies_[k] += rho <= lo ? y.front() : y.back();
                rho = 0;
                continue;
            }
            const auto& table = tables_[k];
            const double x = (rho - lo) * table.inverse_step;
            const auto index = std::min(static_cast<std::size_t>(x), table.intervals.size() - 1);
            const double u = x - static_cast<double>(index);
            const auto& [a, b, c, d] = table.intervals[index];
            energies_[k] += a + u * (b + u * (c + u * d));
            rho = (b + u * (2 * c + 3 * u * d)) * table.inverse_step;
        }
    }
}

struct PairLocalDensity::Gradient
{
    const PairLocalDensity& pair;
    const int* owner;
    [[nodiscard]] double cutoff_sq() const { return pair.pair_cutoff() * pair.pair_cutoff(); }
    [[nodiscard]] int row(int i) const { return i; }
    [[nodiscard]] md::PairTerm operator()(int i, const md::PairSite& site, const md::PairChunk& /*unused*/) const
    {
        const int j = owner ? owner[site.j] : site.j;
        const auto stride = pair.windows_.size();
        const auto& contacts = pair.contacts_[pair.group_[i] * pair.centers_.size() + pair.group_[j]];
        double factor = 0;
        for (const auto& c : contacts)
        {
            if (site.r2 <= c.low || site.r2 >= c.high)
                continue;
            const double t = (site.r2 - c.low) * c.inverse_width;
            const double g =
                (c.to_i ? pair.sites_[i * stride + c.channel] : 0) + (c.to_j ? pair.sites_[j * stride + c.channel] : 0);
            // -2 dw/ds for s = |r_i-r_j|². The pair carries no extra energy.
            factor += 12 * t * (1 - t) * c.inverse_width * g;
        }
        return {factor, 0};
    }
};

void PairLocalDensity::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const auto& runtime = ctx.runtime.md;
    const auto& list = md::PairLoop::covering_list(ctx, pair_cutoff() * pair_cutoff(), "LocalDensity");
    const int* owner = runtime.image_owner_rows == f.n_total() ? runtime.image_owner : nullptr;
    if (f.nghost() && !owner)
        throw std::runtime_error("LocalDensity needs local owners for periodic images");
    for (int image = f.nlocal(); image < f.n_total(); ++image)
    {
        if (owner[image] < 0 || owner[image] >= f.nlocal())
            throw std::runtime_error("LocalDensity cannot resolve periodic image owner");
    }
    if (!f.has("atoms", kAtom_type.key))
        throw std::invalid_argument("LocalDensity requires atoms.type_id");
    if (static_cast<std::size_t>(f.nlocal()) > group_.size())
        throw std::runtime_error("Rebuild LocalDensity after increasing the atom capacity");
    const auto type = f.span(kAtom_type);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (type[i] < 0)
            throw std::invalid_argument("LocalDensity needs nonnegative atoms.type_id");
        const auto it = types_.find(type[i]);
        group_[i] = it == types_.end() ? 0 : it->second;
    }
    std::fill_n(sites_.begin(), f.nlocal() * windows_.size(), 0.);
    const auto rows = accumulate(f, list, owner);
    embed(f.nlocal());
    md::PairTotals totals;
    if (ctx.forces_requested || ctx.stress_requested)
        totals = loop_.run(ctx, rows, Gradient{*this, owner});
    totals.energy = std::accumulate(energies_.begin(), energies_.end(), 0.);
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
