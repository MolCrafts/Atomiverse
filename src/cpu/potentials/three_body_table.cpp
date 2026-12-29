/// @file cpu/potentials/three_body_table.cpp
/// @brief Full neighbour rows with independent force and energy tables.
#include "atomiverse/cpu/potentials/three_body_table.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu
{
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
        section = {cut * cut, first - step / 2, last + step / 2, step, n, std::move(rows)};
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

void ThreeBodyTable::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (!ctx.runtime.md.full_pair_list)
        throw std::runtime_error("ThreeBodyTable: install a full neighbor list");
    const auto& list = *ctx.runtime.md.full_pair_list;
    const auto* type = std::as_const(f).span(kAtom_type).data();
    for (int i = 0; i < f.n_total(); ++i)
    {
        if (!index_.contains(type[i]))
            throw std::invalid_argument("ThreeBodyTable: map every atoms.type_id to a label");
    }
    const auto* tag = std::as_const(f).span(kAtom_tag).data();
    const auto* x = f.span(kAtom_x).data();
    const auto* y = f.span(kAtom_y).data();
    const auto* z = f.span(kAtom_z).data();
    const auto& grid = sections_.front();
    struct Leg
    {
        Vec3 d, force;
        double radius;
        std::size_t label, bin;
        int atom;
    };
    md::ForcePass pass(ctx);
    std::atomic<bool> overlap{false};
    // Bound scratch independently of coordination. The diagonal of each tile
    // uses its upper triangle, later tiles contribute their full rectangle.
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): keep the two-tile walk and its local accumulators together
    pass.for_each_chunk(list.inum, [&](int chunk, int begin, int end, md::ForceRows forces) {
        double energy = 0;
        md::Voigt6 virial;
        constexpr int batch = 64;
        Leg first[batch], rest[batch];
        for (int ii = begin; ii < end; ++ii)
        {
            const int i = list.ilist[ii];
            const auto* center = sections_.data() + index_.at(type[i]) * width_ * width_;
            const int stop = list.firstneigh[i] + list.numneigh[i];
            const Vec3 origin{x[i], y[i], z[i]};
            Vec3 fi = Vec3::zeros();
            auto gather = [&](int& cursor, Leg* tile) {
                int size = 0;
                while (cursor < stop && size < batch)
                {
                    const int j = list.neighbors[cursor++];
                    const auto label = index_.at(type[j]);
                    const Vec3 d = Vec3{x[j], y[j], z[j]} - origin;
                    const double r2 = d.norm_squared();
                    if (r2 >= center[label * (width_ + 1)].cut_sq)
                        continue;
                    if (!(r2 > 0))
                    {
                        overlap = true;
                        continue;
                    }
                    const double radius = std::sqrt(r2);
                    const auto bin = common_grid_ ? grid.bin(radius) : 0;
                    if (bin != grid.n)
                        tile[size++] = {d, Vec3::zeros(), radius, label, bin, j};
                }
                return size;
            };
            auto scatter = [&](Leg* tile, int size) {
                for (int l = 0; l < size; ++l)
                {
                    const auto& [d, force, radius, label, bin, atom] = tile[l];
                    if (ctx.forces_requested)
                    {
                        forces.fx[atom] += force.x();
                        forces.fy[atom] += force.y();
                        forces.fz[atom] += force.z();
                    }
                    if (ctx.stress_requested)
                        virial.add_pair(d.x(), d.y(), d.z(), force.x(), force.y(), force.z());
                }
            };
            for (int next = list.firstneigh[i]; next < stop;)
            {
                const int size = gather(next, first);
                int cursor = next;
                Leg* second = first;
                int count = size;
                for (;;)
                {
                    for (int j = 0; j < size; ++j)
                    {
                        auto& a = first[j];
                        for (int k = second == first ? j + 1 : 0; k < count; ++k)
                        {
                            auto& b = second[k];
                            // Tag order survives list rebuilds. Images of the same tag
                            // are ordered lexicographically by displacement.
                            const bool flip = std::tie(tag[a.atom], a.d.x(), a.d.y(), a.d.z()) >
                                              std::tie(tag[b.atom], b.d.x(), b.d.y(), b.d.z());
                            const auto& table = center[flip ? b.label * width_ + a.label : a.label * width_ + b.label];
                            // Work in radial order directly. Swapping the two legs
                            // reverses (b-a) and swaps their force destinations.
                            const bool swap = a.radius > b.radius || (a.radius == b.radius && flip);
                            auto& u = swap ? b : a;
                            auto& v = swap ? a : b;
                            const auto p = common_grid_ ? u.bin : table.bin(u.radius);
                            const auto q = common_grid_ ? v.bin : table.bin(v.radius);
                            const auto n = table.n;
                            if (p == n || q == n)
                                continue;
                            const auto offset = p * n + q - (a.label == b.label ? p * (p + 1) / 2 : 0);
                            const double cosine = u.d.dot(v.d) / (u.radius * v.radius);
                            const double angle = std::acos(std::clamp(cosine, -1.0, 1.0)) * (180 / std::numbers::pi);
                            const auto h = static_cast<std::size_t>(std::max(0.0, angle - 1e-8) / (90.0 / n));
                            const auto& row = table.rows[offset * (2 * n) + h];
                            energy += row[6];
                            if (ctx.forces_requested || ctx.stress_requested)
                            {
                                const Vec3 edge = v.d - u.d;
                                fi = fi + u.d * row[0] + v.d * row[1];
                                u.force = u.force + u.d * row[2] + edge * row[3];
                                v.force = v.force + v.d * row[4] + edge * row[5];
                            }
                        }
                    }
                    if (second != first)
                        scatter(second, count);
                    if (cursor == stop)
                        break;
                    second = rest;
                    count = gather(cursor, rest);
                }
                scatter(first, size);
            }
            if (ctx.forces_requested)
            {
                forces.fx[i] += fi.x();
                forces.fy[i] += fi.y();
                forces.fz[i] += fi.z();
            }
        }
        pass.store(chunk, energy, virial);
    });
    if (overlap)
        throw std::invalid_argument("ThreeBodyTable: active legs must have positive length");
    f.meta.get(kEnergy) += pass.energy();
    f.meta.get(kEnergyPair) += pass.energy();
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu
