/// @file cpu/potentials/three_body_table.cpp
/// @brief Full neighbour rows with independent force and energy tables.
#include "atomiverse/cpu/potentials/three_body_table.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu
{
namespace
{
constexpr double angle_bias = 1e-8;
constexpr double degrees = 180 / std::numbers::pi;
} // namespace

ThreeBodyTable::ThreeBodyTable(const std::map<int, std::string>& mapping, Tables tables)
{
    std::map<std::string, std::size_t> labels;
    for (const auto& [type, label] : mapping)
    {
        if (type < 0 || label.empty())
            throw std::invalid_argument("ThreeBodyTable: map nonnegative type_id values to nonempty labels");
        index_[type] = labels.emplace(label, labels.size()).first->second;
    }
    width_ = labels.size();
    if (!width_ || tables.size() / width_ / width_ != width_ || tables.size() != width_ * width_ * width_)
        throw std::invalid_argument("ThreeBodyTable: supply every ordered triple exactly once");

    sections_.resize(tables.size());
    for (auto& [key, grid] : tables)
    {
        const auto& [i, j, k] = key;
        if (!labels.contains(i) || !labels.contains(j) || !labels.contains(k))
            throw std::invalid_argument("ThreeBodyTable: unknown triple label");
        auto& [cut, count, first, last, rows] = grid;
        if (count < 2 || !(first > 0 && first < last && std::isfinite(last)) || !(cut >= 0 && std::isfinite(cut * cut)))
            throw std::invalid_argument("ThreeBodyTable: need N >= 2, 0 < rmin < rmax and a nonnegative cutoff");
        const auto n = static_cast<std::size_t>(count);
        // Check by division before multiplying. All subsequent offsets fit in rows.
        const auto columns = j == k ? n + 1 : 2 * n;
        if (rows.size() / n / n != columns || rows.size() != n * n * columns)
            throw std::invalid_argument("ThreeBodyTable: wrong number of rows for the radial triangle or square");
        for (const auto& row : rows)
        {
            if (!std::ranges::all_of(row, [](double v) { return std::isfinite(v); }))
                throw std::invalid_argument("ThreeBodyTable: supply finite force coefficients and energy");
        }
        const double step = (last - first) / (count - 1);
        if (!(step > 0 && std::isfinite(last + step / 2)))
            throw std::invalid_argument("ThreeBodyTable: radial spacing or endpoint out of range");
        auto& section = sections_[(labels.at(i) * width_ + labels.at(j)) * width_ + labels.at(k)];
        section = {cut * cut, first - step / 2, last + step / 2, step, n, std::move(rows), {}};

        // Index by cosine in cells of width 1/N². Consecutive interior edges
        // are farther apart even at the poles (cos(d) - cos(2d), d = pi/2N).
        // Thus only the edge nearest the cell midpoint can cross that cell.
        // Store it once per cell, plus the closed endpoint at cosine -1.
        section.edges.reserve(2 * n * n + 1);
        double edge = std::cos((90.0 / n + angle_bias) / degrees);
        for (std::size_t h = 2; h < 2 * n; ++h)
        {
            const double next = std::cos((h * (90.0 / n) + angle_bias) / degrees);
            const auto end = static_cast<std::size_t>(std::llround((1 - (edge + next) / 2) * (n * n)));
            section.edges.resize(end, {edge, h - 1});
            edge = next;
        }
        section.edges.resize(2 * n * n + 1, {edge, 2 * n - 1});
        cutoff_ = std::max(cutoff_, cut);
    }
    if (cutoff_ == 0)
        throw std::invalid_argument("ThreeBodyTable: at least one cutoff must be positive");
    const auto& ref = sections_.front();
    for (const auto& s : sections_)
        common_grid_ &= s.n == ref.n && s.lower == ref.lower && s.upper == ref.upper && s.step == ref.step;
}

std::size_t ThreeBodyTable::Section::bin(double radius) const
{
    if (radius < lower || radius > upper)
        return n;
    // Bias ties towards the lower sample, including the closed upper edge.
    return std::min(n - 1, static_cast<std::size_t>(std::max(0.0, radius - lower - 1e-8) / step));
}

std::size_t ThreeBodyTable::Section::angle_bin(double cosine) const
{
    cosine = std::clamp(cosine, -1.0, 1.0);
    const auto& edge = edges[static_cast<std::size_t>((1 - cosine) * (n * n))];
    // At a biased boundary, preserve the rounding of the angle in degrees.
    if (std::abs(cosine - edge.cosine) <= 16 * std::numeric_limits<double>::epsilon())
        return static_cast<std::size_t>(std::max(0.0, std::acos(cosine) * degrees - angle_bias) / (90.0 / n));
    return edge.upper_bin - static_cast<std::size_t>(cosine > edge.cosine);
}

std::span<const GhostField> ThreeBodyTable::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_tag, "ThreeBodyTable"),
                                          GhostField::read_stable(kAtom_type, "ThreeBodyTable")};
    return fields;
}

void ThreeBodyTable::build(const BuildContext& ctx)
{
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// Immutable column views for one launch. Store only the two current tiles
// per chunk, even for a centre with arbitrarily many periodic images.
class ThreeBodyTable::Walk
{
    struct Leg
    {
        Vec3 d, force;
        double radius{};
        std::size_t label{}, bin{};
        int atom{};
    };
    using Tile = std::array<Leg, 64>;

    const ThreeBodyTable& term_;
    const PairList& list_;
    const int* type_;
    const TagInt* tag_;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
    bool forces_, stress_;
    std::atomic<bool> overlap_{false};

    std::span<Leg> gather(int& cursor, int stop, Tile& tile, const Section* center, const Vec3& origin)
    {
        const auto& grid = term_.sections_.front();
        std::size_t size = 0;
        while (cursor < stop && size < tile.size())
        {
            const int j = list_.neighbors[cursor++];
            const auto label = term_.index_.at(type_[j]);
            const Vec3 d = Vec3{x_[j], y_[j], z_[j]} - origin;
            const double r2 = d.norm_squared();
            if (r2 >= center[label * (term_.width_ + 1)].cut_sq)
                continue;
            if (!(r2 > 0))
            {
                overlap_ = true;
                continue;
            }
            const double radius = std::sqrt(r2);
            const auto bin = term_.common_grid_ ? grid.bin(radius) : 0;
            if (bin != grid.n)
                tile[size++] = {d, Vec3::zeros(), radius, label, bin, j};
        }
        return std::span{tile}.first(size);
    }

    void scatter(std::span<const Leg> tile, md::ForceRows forces, md::Voigt6& virial) const
    {
        for (const auto& leg : tile)
        {
            const auto& d = leg.d;
            const auto& force = leg.force;
            if (forces_)
            {
                forces.fx[leg.atom] += force.x();
                forces.fy[leg.atom] += force.y();
                forces.fz[leg.atom] += force.z();
            }
            if (stress_)
                virial.add_pair(d.x(), d.y(), d.z(), force.x(), force.y(), force.z());
        }
    }

    void interact(const Section* center, std::span<Leg> left, std::span<Leg> right, Vec3& fi, double& energy) const
    {
        const bool diagonal = left.data() == right.data();
        for (std::size_t j = 0; j < left.size(); ++j)
        {
            auto& a = left[j];
            for (auto& b : right.subspan(diagonal ? j + 1 : 0))
            {
                // Tag order survives list rebuilds. Images of the same tag
                // are ordered lexicographically by displacement.
                const bool flip = std::tie(tag_[a.atom], a.d.x(), a.d.y(), a.d.z()) >
                                  std::tie(tag_[b.atom], b.d.x(), b.d.y(), b.d.z());
                const auto& table = center[flip ? b.label * term_.width_ + a.label : a.label * term_.width_ + b.label];
                // Work in radial order directly. Swapping the two legs
                // reverses (b-a) and swaps their force destinations.
                const bool swap = a.radius > b.radius || (a.radius == b.radius && flip);
                auto& u = swap ? b : a;
                auto& v = swap ? a : b;
                const auto p = term_.common_grid_ ? u.bin : table.bin(u.radius);
                const auto q = term_.common_grid_ ? v.bin : table.bin(v.radius);
                const auto n = table.n;
                if (p == n || q == n)
                    continue;
                const auto offset = p * n + q - (a.label == b.label ? p * (p + 1) / 2 : 0);
                const double cosine = u.d.dot(v.d) / (u.radius * v.radius);
                const auto h = table.angle_bin(cosine);
                const auto& row = table.rows[offset * (2 * n) + h];
                energy += row[6];
                if (forces_ || stress_)
                {
                    const Vec3 edge = v.d - u.d;
                    fi = fi + u.d * row[0] + v.d * row[1];
                    u.force = u.force + u.d * row[2] + edge * row[3];
                    v.force = v.force + v.d * row[4] + edge * row[5];
                }
            }
        }
    }

  public:
    Walk(const ThreeBodyTable& term, const LaunchContext& ctx)
        : term_(term), list_(*ctx.runtime.md.full_pair_list), type_(std::as_const(ctx.frame).span(kAtom_type).data()),
          tag_(std::as_const(ctx.frame).span(kAtom_tag).data()), x_(ctx.frame.span(kAtom_x).data()),
          y_(ctx.frame.span(kAtom_y).data()), z_(ctx.frame.span(kAtom_z).data()), forces_(ctx.forces_requested),
          stress_(ctx.stress_requested)
    {
        for (int i = 0; i < ctx.frame.n_total(); ++i)
        {
            if (!term_.index_.contains(type_[i]))
                throw std::invalid_argument("ThreeBodyTable: map every atoms.type_id to a label");
        }
    }

    void accumulate(md::ForcePass& pass)
    {
        pass.for_each_chunk(list_.inum, [&](int chunk, int begin, int end, md::ForceRows forces) {
            double energy = 0;
            md::Voigt6 virial;
            Tile first;
            Tile rest;
            for (int ii = begin; ii < end; ++ii)
            {
                const int i = list_.ilist[ii];
                const auto* center = term_.sections_.data() + term_.index_.at(type_[i]) * term_.width_ * term_.width_;
                const int stop = list_.firstneigh[i] + list_.numneigh[i];
                const Vec3 origin{x_[i], y_[i], z_[i]};
                Vec3 fi = Vec3::zeros();
                for (int next = list_.firstneigh[i]; next < stop;)
                {
                    auto left = gather(next, stop, first, center, origin);
                    interact(center, left, left, fi, energy);
                    for (int cursor = next; cursor < stop;)
                    {
                        auto right = gather(cursor, stop, rest, center, origin);
                        interact(center, left, right, fi, energy);
                        scatter(right, forces, virial);
                    }
                    scatter(left, forces, virial);
                }
                if (forces_)
                {
                    forces.fx[i] += fi.x();
                    forces.fy[i] += fi.y();
                    forces.fz[i] += fi.z();
                }
            }
            pass.store(chunk, energy, virial);
        });
        if (overlap_)
            throw std::invalid_argument("ThreeBodyTable: active legs must have positive length");
    }
};

void ThreeBodyTable::launch(const LaunchContext& ctx)
{
    if (!ctx.runtime.md.full_pair_list)
        throw std::runtime_error("ThreeBodyTable: install a full neighbor list");
    Walk walk(*this, ctx);
    md::ForcePass pass(ctx);
    walk.accumulate(pass);
    auto& f = ctx.frame;
    f.meta.get(kEnergy) += pass.energy();
    f.meta.get(kEnergyPair) += pass.energy();
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu
