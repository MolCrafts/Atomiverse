#include "atomiverse/cpu/montecarlo/polymer_moves.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/interchain_bridge_move.h"
#include "atomiverse/cpu/montecarlo/internal/closure_roots.h"
#include "atomiverse/cpu/montecarlo/internal/move_geometry.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu::mc
{
namespace internal
{
Vec3 mic(const Box& box, Vec3 delta)
{
    box.min_image(delta.x(), delta.y(), delta.z());
    return delta;
}

Vec3 rotate(const Vec3& v, const Vec3& axis, double cos_angle, double sin_angle)
{
    return v * cos_angle + axis.cross(v) * sin_angle + axis * (axis.dot(v) * (1 - cos_angle));
}

Vec3 gaussian_vector(std::mt19937_64& rng, double sigma)
{
    std::normal_distribution<double> normal(0.0, sigma);
    return {normal(rng), normal(rng), normal(rng)};
}

void write_displacement(Frame& frame, std::span<const int> rows, std::span<const Vec3> displacements,
                        std::span<const Vec3> original, std::span<const std::array<ImageInt, 3>> original_images)
{
    const auto xs = frame.span(kAtom_x);
    const auto ys = frame.span(kAtom_y);
    const auto zs = frame.span(kAtom_z);
    auto* images = frame.span(kAtom_image).data();
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        const int row = rows[i];
        const Vec3& delta = displacements[i];
        double x = original[i].x() + delta.x();
        double y = original[i].y() + delta.y();
        double z = original[i].z() + delta.z();
        auto* image = images + 3 * static_cast<std::size_t>(row);
        std::copy(original_images[i].begin(), original_images[i].end(), image);
        frame.box.wrap_into(x, y, z, image);
        xs[row] = static_cast<StorageReal>(x);
        ys[row] = static_cast<StorageReal>(y);
        zs[row] = static_cast<StorageReal>(z);
    }
}

void record_displacement(Frame& frame, Transaction& txn, std::span<const int> rows, std::span<const Vec3> original,
                         std::vector<Vec3>& points, std::vector<std::array<ImageInt, 3>>& images)
{
    txn.begin(Transaction::Verb::Displace, frame, static_cast<int>(rows.size()));
    const auto image = std::as_const(frame).span(kAtom_image);
    points.resize(rows.size());
    images.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        const int row = rows[i];
        txn.record_touch(frame, row);
        points[i] = original[row];
        images[i] = {image(row, 0), image(row, 1), image(row, 2)};
    }
}
} // namespace internal

namespace
{
using internal::gaussian_vector;
using internal::mic;
using internal::record_displacement;
using internal::rotate;
using internal::write_displacement;

using Path = std::vector<TagInt>;
using Random = std::mt19937_64;

template <std::size_t N>
std::vector<Path> to_paths(const std::vector<std::array<TagInt, N>>& paths)
{
    std::vector<Path> result;
    result.reserve(paths.size());
    for (const auto& path : paths)
        result.emplace_back(path.begin(), path.end());
    return result;
}

void validate_paths(const std::vector<Path>& paths, std::size_t length, bool exact = false)
{
    if (paths.empty())
        throw std::invalid_argument("Polymer move requires at least one tag path");
    for (const auto& path : paths)
    {
        if (exact ? path.size() != length : path.size() < length)
        {
            throw std::invalid_argument(
                std::string(exact ? "Polymer closure requires exactly " : "Polymer move requires at least ") +
                std::to_string(length) + " tags per path");
        }
        const std::unordered_set<TagInt> unique(path.begin(), path.end());
        if (unique.size() != path.size())
            throw std::invalid_argument("Polymer move requires distinct tags within each path");
    }
}

std::size_t pick(Random& rng, std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(rng); }

bool same_image(const Box& box, const Vec3& delta)
{
    const double tolerance = 64 * std::numeric_limits<double>::epsilon();
    return (mic(box, delta) - delta).norm() <= tolerance * (1 + delta.norm());
}

struct Topology
{
    explicit Topology(Frame& frame) : neighbors(frame.nlocal()), points(frame.nlocal())
    {
        const auto tag = std::as_const(frame).span(kAtom_tag);
        const auto xs = frame.span(kAtom_x);
        const auto ys = frame.span(kAtom_y);
        const auto zs = frame.span(kAtom_z);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (!rows.emplace(tag[i], i).second)
                throw std::runtime_error("Polymer moves require unique owned atom tags");
            points[i] = {xs[i], ys[i], zs[i]};
        }
        if (!frame.has_bonded())
            return;
        const auto count = frame.span(kAtom_num_bond);
        const auto partners = frame.span(kAtom_bond_atom);
        const auto types = frame.span(kAtom_bond_type);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (count[i] < 0 || count[i] > partners.cols() || count[i] > types.cols())
                throw std::invalid_argument("Supply valid per-atom bond counts for polymer moves");
            for (int j = 0; j < count[i]; ++j)
            {
                const auto partner = rows.find(partners(i, j));
                if (partner == rows.end())
                    throw std::runtime_error("Polymer moves require all bonded atoms on one rank");
                neighbors[i].emplace_back(partner->second, types(i, j));
                neighbors[partner->second].emplace_back(i, types(i, j));
            }
        }
    }

    // Given a linear component, walk from an endpoint and orient by tag.
    void trace_chain(int start, std::vector<bool>& seen, std::vector<int>& chain, const TagInt* tags) const
    {
        chain.clear();
        for (int row = start; row >= 0;)
        {
            seen[row] = true;
            chain.push_back(row);
            int next = -1;
            for (const auto& edge : neighbors[row])
            {
                if (!seen[edge.first])
                    next = edge.first;
            }
            row = next;
        }
        if (tags[chain.front()] > tags[chain.back()])
            std::ranges::reverse(chain);
    }

    int row_for(TagInt tag) const
    {
        const auto row = rows.find(tag);
        if (row == rows.end())
            throw std::invalid_argument("Polymer move references an unknown atom tag");
        return row->second;
    }

    std::vector<int> bonded_path(const Path& path) const
    {
        std::vector<int> result;
        for (const auto tag : path)
        {
            const int row = row_for(tag);
            if (!result.empty() && bond(result.back(), row) == nullptr)
                throw std::invalid_argument("Polymer move path must follow existing bonds");
            result.push_back(row);
        }
        return result;
    }

    const std::pair<int, int>* bond(int a, int b) const
    {
        const auto& edges = neighbors[a];
        const auto it = std::ranges::find_if(edges, [b](const auto& edge) { return edge.first == b; });
        return it == edges.end() ? nullptr : &*it;
    }

    std::vector<std::vector<std::pair<int, int>>> neighbors;
    std::vector<Vec3> points;
    std::unordered_map<TagInt, int> rows;
};

struct ParticleIdentity
{
    explicit ParticleIdentity(Frame& frame)
        : types(frame.has("atoms", kAtom_type.key) ? frame.span(kAtom_type).data() : nullptr),
          elements(frame.has("atoms", kAtom_atomic_number.key) ? frame.span(kAtom_atomic_number).data() : nullptr),
          charges(std::as_const(frame).span(kAtom_charge).data()), masses(frame.span(kAtom_mass).data())
    {
    }

    [[nodiscard]] bool same(int a, int b) const
    {
        return ((types == nullptr) || types[a] == types[b]) && ((elements == nullptr) || elements[a] == elements[b]) &&
               charges[a] == charges[b] && masses[a] == masses[b];
    }

    const int* types;
    const int* elements;
    const StorageReal* charges;
    const StorageReal* masses;
};

using Cut = std::pair<int, int>;

/// Unwrap one connected component with the named cut bonds removed.
/// Refuse cycles with nonzero periodic winding and cuts with alternate paths.
bool unwrap_fragment(const Topology& topology, const Box& box, int first, const Vec3& first_position,
                     const std::vector<Cut>& cuts, std::vector<int>& selected, std::vector<Vec3>& positions)
{
    std::vector<bool> visited(positions.size());
    selected.push_back(first);
    visited[first] = true;
    positions[first] = first_position;
    for (std::size_t cursor = 0; cursor < selected.size(); ++cursor)
    {
        const int a = selected[cursor];
        for (const auto& [b, type] : topology.neighbors[a])
        {
            if (std::ranges::find(cuts, Cut{a, b}) != cuts.end() || std::ranges::find(cuts, Cut{b, a}) != cuts.end())
                continue;
            const Vec3 delta = mic(box, topology.points[b] - topology.points[a]);
            if (visited[b])
            {
                if ((positions[b] - positions[a] - delta).norm() >
                    1e-9 * (1 + positions[b].norm() + positions[a].norm()))
                    return false;
                continue;
            }
            visited[b] = true;
            positions[b] = positions[a] + delta;
            selected.push_back(b);
        }
    }
    return std::ranges::none_of(cuts, [&](const Cut& cut) { return visited[cut.first] == visited[cut.second]; });
}

void displace(Frame& frame, Transaction& txn, std::span<const int> rows, std::span<const Vec3> original,
              std::span<const Vec3> deltas)
{
    std::vector<Vec3> points;
    std::vector<std::array<ImageInt, 3>> images;
    record_displacement(frame, txn, rows, original, points, images);
    write_displacement(frame, rows, deltas, points, images);
}

std::vector<DefaultBinding> proposal_binding() { return {make_binding(sampling::Phase::propose, 0)}; }

void require_mc(const LaunchContext& ctx)
{
    if (!ctx.runtime.mc.rng || !ctx.runtime.mc.proposal)
        throw std::runtime_error("Polymer moves require an MC trial context");
}

} // namespace

PolymerRotationMove::PolymerRotationMove(Kind kind, std::vector<Path> paths, double max_angle)
    : kind_(kind), paths_(std::move(paths)), max_angle_(max_angle)
{
    validate_paths(paths_, 2);
    if (!(max_angle > 0 && max_angle <= std::numbers::pi))
        throw std::invalid_argument("Polymer move requires an angle in (0, pi] radians");
}

TorsionMove::TorsionMove(const std::vector<std::array<TagInt, 2>>& bonds, double max_angle)
    : PolymerRotationMove(Kind::Torsion, to_paths(bonds), max_angle)
{
}

EndMerRotationMove::EndMerRotationMove(const std::vector<std::array<TagInt, 3>>& paths, double max_angle)
    : PolymerRotationMove(Kind::EndMer, to_paths(paths), max_angle)
{
}

LibrationMove::LibrationMove(const std::vector<std::array<TagInt, 3>>& paths, double max_angle)
    : PolymerRotationMove(Kind::Libration, to_paths(paths), max_angle)
{
}

DimerFlipMove::DimerFlipMove(const std::vector<std::array<TagInt, 4>>& paths, double max_angle)
    : PolymerRotationMove(Kind::DimerFlip, to_paths(paths), max_angle)
{
}

PivotMove::PivotMove(const std::vector<std::array<TagInt, 2>>& bonds, double max_angle)
    : PolymerRotationMove(Kind::Pivot, to_paths(bonds), max_angle)
{
}

std::string PolymerRotationMove::name() const
{
    switch (kind_)
    {
    case Kind::Torsion:
        return "torsion";
    case Kind::EndMer:
        return "end_mer_rotation";
    case Kind::Libration:
        return "libration";
    case Kind::DimerFlip:
        return "dimer_flip";
    case Kind::Pivot:
        return "pivot";
    }
    throw std::logic_error("Unknown polymer rotation move");
}

std::vector<DefaultBinding> PolymerRotationMove::default_bindings() const { return proposal_binding(); }

void PolymerRotationMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    require_mc(ctx);
    auto& rng = *ctx.runtime.mc.rng;
    auto& frame = ctx.frame;
    const Topology topology(frame);
    const auto path = topology.bonded_path(paths_[pick(rng, paths_.size())]);
    if (kind_ == Kind::EndMer && topology.neighbors[path.back()].size() != 1)
        throw std::invalid_argument("EndMerRotationMove requires a terminal bead");

    const bool interior = kind_ == Kind::Libration || kind_ == Kind::DimerFlip;
    const int first = kind_ == Kind::EndMer ? path[2] : path[1];
    const int fixed = kind_ == Kind::EndMer ? path[1] : path[0];
    std::vector<Cut> cuts{{fixed, first}};
    if (interior)
        cuts.emplace_back(path[path.size() - 2], path.back());

    std::vector<Vec3> backbone(path.size());
    backbone[0] = topology.points[path[0]];
    for (std::size_t i = 1; i < path.size(); ++i)
        backbone[i] = backbone[i - 1] + mic(frame.box, topology.points[path[i]] - topology.points[path[i - 1]]);
    const Vec3 center = backbone[0];
    Vec3 axis = kind_ == Kind::Pivot ? gaussian_vector(rng, 1) : backbone[interior ? path.size() - 1 : 1] - center;
    if (!(axis.norm() > 0))
        return;
    axis = axis.normalized();

    std::vector<int> moving;
    std::vector<Vec3> old_positions(frame.nlocal());
    if (!unwrap_fragment(topology, frame.box, first, backbone[kind_ == Kind::EndMer ? 2 : 1], cuts, moving,
                         old_positions))
        return;

    const double angle = std::uniform_real_distribution<double>(-max_angle_, max_angle_)(rng);
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    std::vector<Vec3> updated = topology.points;
    for (const int row : moving)
        updated[row] = center + rotate(old_positions[row] - center, axis, c, s);
    for (std::size_t i = 0; i < path.size(); ++i)
    {
        if (path[i] == fixed || (interior && i == path.size() - 1))
            updated[path[i]] = backbone[i];
    }

    // The reverse move unwraps the trial along the same edges. A bond that
    // would pick a different periodic image invalidates the proposal.
    std::vector<Vec3> displacements;
    displacements.reserve(moving.size());
    for (const int row : moving)
    {
        for (const auto& [neighbor, type] : topology.neighbors[row])
        {
            if (!same_image(frame.box, updated[neighbor] - updated[row]))
                return;
        }
        displacements.push_back(updated[row] - old_positions[row]);
    }
    auto& txn = *ctx.runtime.mc.proposal;
    displace(frame, txn, moving, topology.points, displacements);
    txn.set_log_proposal_ratio(0);
}

ReptationMove::ReptationMove(std::vector<Path> chains, double bond_sigma)
    : chains_(std::move(chains)), bond_sigma_(bond_sigma)
{
    validate_paths(chains_, 3);
    if (!(bond_sigma > 0 && std::isfinite(bond_sigma)))
        throw std::invalid_argument("ReptationMove requires a finite positive bond sigma");
}

std::vector<DefaultBinding> ReptationMove::default_bindings() const { return proposal_binding(); }

void ReptationMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    require_mc(ctx);
    auto& frame = ctx.frame;
    auto& rng = *ctx.runtime.mc.rng;
    const Topology topology(frame);
    auto chain = topology.bonded_path(chains_[pick(rng, chains_.size())]);
    if (std::bernoulli_distribution(0.5)(rng))
        std::ranges::reverse(chain);

    const ParticleIdentity identity(frame);
    const int bond_type = topology.bond(chain[0], chain[1])->second;
    for (std::size_t i = 0; i < chain.size(); ++i)
    {
        const int row = chain[i];
        if (topology.neighbors[row].size() != (i == 0 || i + 1 == chain.size() ? 1 : 2) ||
            (i && topology.bond(chain[i - 1], row)->second != bond_type) || !identity.same(chain.front(), row))
            throw std::invalid_argument("ReptationMove requires an entire linear homopolymer");
    }
    std::vector<Vec3> bonds;
    bonds.reserve(chain.size() - 1);
    for (std::size_t i = 1; i < chain.size(); ++i)
        bonds.push_back(mic(frame.box, topology.points[chain[i]] - topology.points[chain[i - 1]]));
    const Vec3 added = gaussian_vector(rng, bond_sigma_);
    if (!same_image(frame.box, added))
        return;

    // A cyclic coordinate shift plus an endpoint draw has unit Cartesian
    // Jacobian. The reverse direction draws back the discarded bond.
    const double ratio = 0.5 * ((added / bond_sigma_).norm_squared() - (bonds.front() / bond_sigma_).norm_squared());
    if (!std::isfinite(ratio))
        return;
    bonds.push_back(added);
    auto& txn = *ctx.runtime.mc.proposal;
    displace(frame, txn, chain, topology.points, bonds);
    txn.set_log_proposal_ratio(ratio);
}

GeneralizedReptationMove::GeneralizedReptationMove(double bond_sigma) : bond_sigma_(bond_sigma)
{
    if (!(bond_sigma > 0 && std::isfinite(bond_sigma)))
        throw std::invalid_argument("GeneralizedReptationMove requires a finite positive bond sigma");
}

std::vector<DefaultBinding> GeneralizedReptationMove::default_bindings() const { return proposal_binding(); }

namespace
{
void prepare_linear_chains(Frame& frame, const Topology& topology)
{
    if (!frame.has_bonded())
        throw std::invalid_argument("Polymer move requires a bonded Frame");
    const auto angles = frame.span(kAtom_num_angle);
    const auto dihedrals = frame.span(kAtom_num_dihedral);
    const auto impropers = frame.span(kAtom_num_improper);
    const ParticleIdentity identity(frame);
    std::optional<int> first;
    int kind = 0;
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto partners = frame.span(kAtom_angle_atom);
    const auto types = frame.span(kAtom_angle_type);
    std::optional<int> angle_type;
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (angles[row])
        {
            angle_type = types(row, 0);
            break;
        }
    }
    std::vector<bool> visited(frame.nlocal());
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (dihedrals[row] || impropers[row])
        {
            throw std::invalid_argument("Polymer move does not "
                                        "support dihedrals or impropers");
        }
        const auto& bonds = topology.neighbors[row];
        if (angles[row] != static_cast<int>(angle_type && bonds.size() == 2))
            throw std::invalid_argument("Expected one angle per interior bead and none at endpoints");
        if (angles[row])
        {
            const auto left = tags[bonds[0].first];
            const auto right = tags[bonds[1].first];
            const auto a = partners(row, 0);
            const auto b = partners(row, 1);
            if (types(row, 0) != angle_type || !((a == left && b == right) || (a == right && b == left)))
                throw std::invalid_argument("Expected uniform angles between bonded neighbors");
        }
        if (bonds.empty())
            continue;
        if (!first)
        {
            first = row;
            kind = bonds.front().second;
        }
        if (bonds.size() > 2 || !identity.same(*first, row) ||
            !std::ranges::all_of(bonds, [kind](const auto& b) { return b.second == kind; }))
        {
            throw std::invalid_argument("Polymer move requires identical beads and bonds "
                                        "on unbranched chains");
        }
    }
    // Every path is reachable from an endpoint. A ring has none.
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (topology.neighbors[row].size() != 1 || visited[row])
            continue;
        int previous = row;
        visited[row] = true;
        int current = topology.neighbors[row].front().first;
        while (!visited[current])
        {
            visited[current] = true;
            const auto& edges = topology.neighbors[current];
            if (edges.size() == 1)
                break;
            const int next = edges[edges.front().first == previous ? 1 : 0].first;
            previous = current;
            current = next;
        }
    }
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (!visited[row] && !topology.neighbors[row].empty())
            throw std::invalid_argument("Polymer move rejects cycles");
    }
    // A linear chain needs at most two owned bonds and six 1-2/1-3/1-4
    // neighbors. Fix the strides before the first transactional snapshot.
    frame.grow_bond_per_atom(2);
    if (angle_type)
        frame.grow_angle_per_atom(1);
    frame.grow_maxspecial(6);
    frame.build_special_list();
}
} // namespace

void GeneralizedReptationMove::build(const BuildContext& ctx)
{
    auto& frame = ctx.frame;
    prepare_linear_chains(frame, Topology(frame));
    endpoints_.reserve(frame.nlocal());
}

void GeneralizedReptationMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    require_mc(ctx);
    auto& rng = *ctx.runtime.mc.rng;
    auto& frame = ctx.frame;
    auto& txn = *ctx.runtime.mc.proposal;
    const auto shell = frame.span(kAtom_nspecial);
    const auto special = frame.span(kAtom_special);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto& index = frame.meta.get(kTagIndex);
    endpoints_.clear();
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (shell(row, 0) == 1)
            endpoints_.push_back(row);
    }
    if (endpoints_.size() < 4)
        return;
    const auto donor_index = pick(rng, endpoints_.size());
    auto recipient_index = pick(rng, endpoints_.size() - 1);
    if (recipient_index >= donor_index)
        ++recipient_index;
    const int donor = endpoints_[donor_index];
    const int recipient = endpoints_[recipient_index];
    const int previous = index.at(special(donor, 0));
    if (shell(previous, 0) != 2)
        return; // Removing a bead from a dimer is a null proposal.
    int last = donor;
    int next = previous;
    while (shell(next, 0) == 2)
    {
        const int onward = index.at(special(next, special(next, 0) == tags[last] ? 1 : 0));
        last = next;
        next = onward;
    }
    if (next == recipient)
        return;

    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    auto point = [&](int row) { return Vec3{x[row], y[row], z[row]}; };
    const Vec3 new_bond = gaussian_vector(rng, bond_sigma_);
    if (!same_image(frame.box, new_bond))
        return;
    const Vec3 old_bond = mic(frame.box, point(donor) - point(previous));
    const double log_ratio = 0.5 * ((new_bond / bond_sigma_).norm_squared() - (old_bond / bond_sigma_).norm_squared());
    if (!std::isfinite(log_ratio))
        return;

    // A leaf transfer changes no distance between two other beads.
    // Each endpoint has at most one neighbor at each depth. Snapshot the
    // old and new shells of the leaf (disjoint because the chains differ).
    const int old_size = shell(donor, 2);
    const int new_size = 1 + shell(recipient, 1);
    std::array<int, 3> old_rows{};
    std::array<int, 3> new_rows{recipient};
    for (int i = 0; i < old_size; ++i)
        old_rows[i] = index.at(special(donor, i));
    for (int i = 1; i < new_size; ++i)
        new_rows[i] = index.at(special(recipient, i - 1));
    txn.begin(Transaction::Verb::Displace, frame, 1 + old_size + new_size);
    txn.record_touch(frame, donor);
    for (int i = 0; i < old_size; ++i)
        txn.record_touch(frame, old_rows[i]);
    for (int i = 0; i < new_size; ++i)
        txn.record_touch(frame, new_rows[i]);
    txn.set_log_proposal_ratio(log_ratio);
    txn.mark_connectivity_changed();
    const TagInt donor_tag = tags[donor];
    const TagInt recipient_tag = tags[recipient];
    const TagInt neighbor_tag = special(recipient, 0);

    // Frame::build_special_list orders each shell by row, not by tag.
    for (int depth = 0; depth < old_size; ++depth)
    {
        const int row = old_rows[depth];
        int pos = depth ? shell(row, depth - 1) : 0;
        if (special(row, pos) != donor_tag)
            ++pos;
        for (; pos + 1 < shell(row, 2); ++pos)
            special(row, pos) = special(row, pos + 1);
        for (int i = depth; i < 3; ++i)
            --shell(row, i);
    }
    for (int depth = 0; depth < new_size; ++depth)
    {
        const int row = new_rows[depth];
        int pos = depth ? shell(row, depth - 1) : 0;
        if (pos < shell(row, depth) && index.at(special(row, pos)) < donor)
            ++pos;
        for (int i = shell(row, 2); i > pos; --i)
            special(row, i) = special(row, i - 1);
        special(row, pos) = donor_tag;
        for (int i = depth; i < 3; ++i)
            ++shell(row, i);
        special(donor, depth) = tags[row];
    }
    for (int i = 0; i < 3; ++i)
        shell(donor, i) = std::min(i + 1, new_size);

    int kind = 0;
    auto counts = frame.span(kAtom_num_bond);
    auto partners = frame.span(kAtom_bond_atom);
    auto types = frame.span(kAtom_bond_type);
    auto remove = [&](int owner, TagInt partner) {
        for (int i = 0; i < counts[owner]; ++i)
        {
            if (partners(owner, i) == partner)
            {
                kind = types(owner, i);
                --counts[owner];
                partners(owner, i) = partners(owner, counts[owner]);
                types(owner, i) = types(owner, counts[owner]);
                return true;
            }
        }
        return false;
    };
    if (!remove(donor, tags[previous]) && !remove(previous, donor_tag))
        throw std::runtime_error("Polymer move: selected bond is missing");

    auto images = frame.span(kAtom_image);
    const auto recipient_image = std::array{images(recipient, 0), images(recipient, 1), images(recipient, 2)};
    const auto origin = point(recipient);
    write_displacement(frame, {&donor, 1}, {&new_bond, 1}, {&origin, 1}, {&recipient_image, 1});
    frame.add_bond(donor_tag, recipient_tag, kind);
    auto angles = frame.span(kAtom_num_angle);
    if (angles[previous])
    {
        const int type = frame.span(kAtom_angle_type)(previous, 0);
        angles[previous] = 0;
        frame.add_angle(donor_tag, recipient_tag, neighbor_tag, type);
    }
}

InterchainBridgeMove::InterchainBridgeMove(double search_radius, double min_exit_angle)
    : radius_(search_radius), min_exit_angle_(min_exit_angle), exit_cos_(std::cos(min_exit_angle_))
{
    if (!(radius_ > 0 && std::isfinite(radius_) && min_exit_angle >= 0 && min_exit_angle < std::numbers::pi))
        throw std::invalid_argument("Supply a finite positive search_radius and min_exit_angle in [0, pi)");
}

std::vector<DefaultBinding> InterchainBridgeMove::default_bindings() const { return proposal_binding(); }

void InterchainBridgeMove::build(const BuildContext& ctx)
{
    auto& frame = ctx.frame;
    constexpr auto selection = "Set atoms.group_mask to 1,2 on one adjacent P,Q pair per participating chain and 0 "
                               "elsewhere; leave two flanking atoms on each side at matching contour positions";
    if (!frame.has("atoms", kAtomGroupMask.key))
        throw std::invalid_argument(selection);
    const Topology topology(frame);
    prepare_linear_chains(frame, topology);
    const auto mask = frame.span(kAtomGroupMask);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    pivots_.clear();
    last_.reset();
    std::optional<std::pair<int, int>> contour;
    for (int row = 0; row < frame.nlocal(); ++row)
    {
        if (mask[row] < 0 || mask[row] > 2 || (mask[row] && topology.neighbors[row].size() != 2))
            throw std::invalid_argument(selection);
        if (topology.neighbors[row].size() != 1)
            continue;
        int p = -1;
        int q = -1;
        int n = 0;
        int previous = -1;
        TagInt pivot{};
        for (int current = row; current >= 0;)
        {
            if ((mask[current] == 1 && p >= 0) || (mask[current] == 2 && q >= 0))
                throw std::invalid_argument(selection);
            if (mask[current] == 1)
            {
                p = n;
                pivot = tags[current];
            }
            if (mask[current] == 2)
                q = n;
            ++n;
            int next = -1;
            for (const auto& edge : topology.neighbors[current])
            {
                if (edge.first != previous)
                    next = edge.first;
            }
            previous = current;
            current = next;
        }
        if (p < 0 && q < 0)
            continue;
        if (std::abs(p - q) != 1 || std::min(p, q) < 2 || std::max(p, q) > n - 3)
            throw std::invalid_argument(selection);
        if (p > q)
            continue; // Traverse both ways, record only H-L-P-Q-R-T.
        const std::pair shape{p, n - q - 1};
        if (contour && *contour != shape)
            throw std::invalid_argument(selection);
        contour = shape;
        pivots_.push_back(pivot);
    }
    if (pivots_.size() < 2)
        throw std::invalid_argument(selection);
    paths_.resize(pivots_.size());
    by_left_.resize(frame.nlocal());
    if (auto* txn = ctx.runtime.mc.proposal)
        txn->reserve_rows(frame, 12);
}

namespace
{
internal::BridgeRoots admissible(const internal::Bridge& source, const Vec3& r, const Vec3& t, const Box& box,
                                 double exit_cos)
{
    auto solutions = internal::bridge_closure(source, r, t);
    const auto rt = t - r;
    int count = 0;
    for (int k = 0; k < solutions.count; ++k)
    {
        const auto& root = solutions.roots[k];
        const auto rq = root.q - r;
        const double scale = rq.norm() * rt.norm();
        if (scale > 0 && rq.dot(rt) <= exit_cos * scale && same_image(box, root.p) &&
            same_image(box, root.q - root.p) && same_image(box, rq))
            solutions.roots[count++] = root;
    }
    solutions.count = count;
    return solutions;
}

// The only shell changes are paths through the cut. For example, P loses
// Q,R,T at depths 1,2,3 and gains the corresponding beads on the other tail.
// Same-side shell entries, even those beyond H and T, stay in place by depth.
void cross_links(Frame& frame, const std::array<int, 6>& a, const std::array<int, 6>& b)
{
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto& index = frame.meta.get(kTagIndex);
    auto counts = frame.span(kAtom_num_bond);
    auto partners = frame.span(kAtom_bond_atom);
    auto types = frame.span(kAtom_bond_type);
    auto angles = frame.span(kAtom_angle_atom);
    const auto bends = frame.span(kAtom_num_angle);
    auto special = frame.span(kAtom_special);
    const auto shell = frame.span(kAtom_nspecial);
    auto replace = [&](const auto& path, const auto& other) {
        const int p = path[2];
        const int q = path[3];
        bool found = false;
        for (int owner : {p, q})
        {
            for (int i = 0; i < counts[owner]; ++i)
            {
                if (partners(owner, i) != tags[owner == p ? q : p])
                    continue;
                const int kind = types(owner, i);
                const int end = --counts[owner];
                partners(owner, i) = partners(owner, end);
                types(owner, i) = types(owner, end);
                const int slot = counts[p]++;
                partners(p, slot) = tags[other[3]];
                types(p, slot) = kind;
                found = true;
                break;
            }
            if (found)
                break;
        }
        if (!found)
            throw std::runtime_error("Missing P-Q bond at marked cut");
        for (int k = 0; k < 6; ++k)
        {
            const int row = path[k];
            const int direction = k < 3 ? 1 : -1;
            if ((k == 2 || k == 3) && bends[row])
            {
                const int slot = angles(row, 0) == tags[path[k + direction]] ? 0 : 1;
                angles(row, slot) = tags[other[k + direction]];
            }
            for (int depth = k < 3 ? 3 - k : k - 2; depth <= 3; ++depth)
            {
                const int target = k + direction * depth;
                const int begin = depth == 1 ? 0 : shell(row, depth - 2);
                const int end = shell(row, depth - 1);
                const int pos = begin + static_cast<int>(special(row, begin) != tags[path[target]]);
                special(row, pos) = tags[other[target]];
                if (end - begin == 2 && index.at(special(row, begin)) > index.at(special(row, begin + 1)))
                    std::swap(special(row, begin), special(row, begin + 1));
            }
        }
    };
    replace(a, b);
    replace(b, a);
    frame.notify_topology_changed();
}
} // namespace

void InterchainBridgeMove::resolve_paths(const Frame& frame)
{
    const auto& box = frame.box;
    const auto tags = frame.span(kAtom_tag);
    const auto& index = frame.meta.get(kTagIndex);
    const auto special = frame.span(kAtom_special);
    const auto shell = frame.span(kAtom_nspecial);
    const auto mask = frame.span(kAtomGroupMask);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    auto point = [&](int row) { return Vec3{x[row], y[row], z[row]}; };
    auto onward = [&](int row, int previous) {
        if (shell(row, 0) != 2)
            throw std::runtime_error("Keep two fixed beads on each side of the marked cut");
        return index.at(special(row, special(row, 0) == tags[previous] ? 1 : 0));
    };
    // Re-resolve after either acceptance or rollback. No proposed graph is cached.
    if (frame.nlocal() != static_cast<int>(by_left_.size()))
        throw std::runtime_error("InterchainBridgeMove needs a fixed bead count");
    std::ranges::fill(by_left_, -1);
    for (std::size_t k = 0; k < paths_.size(); ++k)
    {
        auto& [rows, g, degree] = paths_[k];
        degree = 0;
        auto& [h, l, p, q, r, t] = rows;
        p = index.at(pivots_[k]);
        if (shell(p, 0) != 2)
            throw std::runtime_error("Keep marked cuts inside linear chains");
        q = index.at(special(p, 0));
        l = onward(p, q);
        if (mask[q] != 2)
            std::swap(l, q);
        if (mask[q] != 2 || mask[l] != 0 || mask[p] != 1)
            throw std::runtime_error("Keep marked P-Q pairs adjacent");
        h = onward(l, p);
        r = onward(q, p);
        t = onward(r, q);
        by_left_[l] = static_cast<int>(k);
        g.h = mic(box, point(h) - point(l));
        g.p = mic(box, point(p) - point(l));
        g.q = g.p + mic(box, point(q) - point(p));
        g.r = g.q + mic(box, point(r) - point(q));
        g.t = g.r + mic(box, point(t) - point(r));
    }
}

std::size_t InterchainBridgeMove::count_pairs(const LaunchContext& ctx, std::array<int, 2>& chosen,
                                              std::optional<std::size_t> forward_count)
{
    const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
    const NearestPairs list(ctx, NeighborListMode::Half, radius_, "InterchainBridgeMove");
    bool inverse = false;
    // L anchors stay fixed. Only edges incident to either exchanged path
    // can change feasibility. Their forward degrees count the chosen edge
    // twice, so retain M - (degree(a) + degree(b) - 1) untouched pairs.
    std::size_t count = 0;
    if (forward_count)
        count = *forward_count - (paths_[chosen[0]].degree + paths_[chosen[1]].degree - 1);
    for (auto& path : paths_)
    {
        const int l = path.rows[1];
        list.for_each(l, [&](int j, double dx, double dy, double dz, double distance2) {
            if (by_left_[j] < 0 || j == l || !(distance2 < radius_ * radius_))
                return;
            const int a = by_left_[l];
            const int b = by_left_[j];
            if (forward_count && a != chosen[0] && a != chosen[1] && b != chosen[0] && b != chosen[1])
                return;
            const auto& first = path.geometry;
            const auto& second = paths_[b].geometry;
            const Vec3 delta{dx, dy, dz};
            if (!internal::bridge_closure(first, second.r - delta, second.t - delta).count ||
                !internal::bridge_closure(second, first.r + delta, first.t + delta).count)
                return;
            const auto pair = tags[l] < tags[j] ? std::array{a, b} : std::array{b, a};
            ++count;
            if (forward_count)
            {
                inverse |= pair == chosen;
                return;
            }
            ++path.degree;
            ++paths_[b].degree;
            if (pick(*ctx.runtime.mc.rng, count) == 0)
                chosen = pair;
        });
    }
    return !forward_count || inverse ? count : 0;
}

void InterchainBridgeMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    last_.reset();
    require_mc(ctx);
    auto& frame = ctx.frame;
    const auto& box = frame.box;
    for (int d = 0; d < 3; ++d)
    {
        if (box.periodic()[d] && box.face_height(d) <= 2 * radius_)
            throw std::invalid_argument("Use a bridge search radius below half each periodic face height");
    }
    resolve_paths(frame);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    auto point = [&](int row) { return Vec3{x[row], y[row], z[row]}; };
    auto& rng = *ctx.runtime.mc.rng;
    std::array<int, 2> chosen{};
    Proposal stats{};
    stats.pairs[0] = count_pairs(ctx, chosen);
    if (!stats.pairs[0])
        return;
    const std::array old{paths_[chosen[0]], paths_[chosen[1]]};
    std::array<int, 4> mobile{};
    std::array<Vec3, 4> initial;
    std::array<Vec3, 4> delta;
    std::array<std::array<ImageInt, 3>, 4> images{};
    const auto image = frame.span(kAtom_image);
    for (int i = 0; i < 2; ++i)
    {
        const auto& rows = old[i].rows;
        const auto& source = old[i].geometry;
        const auto& tail = old[1 - i];
        stats.tags[i] = tags[rows[1]];
        const auto shift = mic(box, point(tail.rows[1]) - point(rows[1]));
        const auto roots = admissible(source, tail.geometry.r + shift, tail.geometry.t + shift, box, exit_cos_);
        if (!roots.count)
            return;
        stats.forward[i] = roots.count;
        auto& next = paths_[chosen[i]].geometry;
        next = roots.roots[pick(rng, roots.count)];
        // P belongs to the left path, Q travels with its own tail.
        for (int bead = 0; bead < 2; ++bead)
        {
            const int slot = 2 * i + bead;
            const int row = bead == 0 ? rows[2] : tail.rows[3];
            mobile[slot] = row;
            initial[slot] = point(row);
            auto& target = bead == 0 ? next.p : next.q;
            delta[slot] = target - (bead == 0 ? source.p : tail.geometry.q + shift);
            auto wrapped = initial[slot] + delta[slot];
            box.wrap_into(wrapped.x(), wrapped.y(), wrapped.z(), nullptr);
            for (int d = 0; d < 3; ++d)
            {
                images[slot][d] = image(row, d);
                target[d] += static_cast<StorageReal>(wrapped[d]) - wrapped[d];
            }
        }
        if (!same_image(box, next.p) || !same_image(box, next.q - next.p) || !same_image(box, next.r - next.q))
            return;
        const auto reverse = admissible(next, source.r, source.t, box, exit_cos_);
        stats.reverse[i] = reverse.count;
        int recovered = 0;
        const double tolerance = 512 * std::numeric_limits<StorageReal>::epsilon() *
                                 (1 + source.r.norm() + source.q.norm() + source.p.norm());
        for (int k = 0; k < reverse.count; ++k)
        {
            const auto& root = reverse.roots[k];
            if ((root.p - source.p).norm() <= tolerance && (root.q - source.q).norm() <= tolerance)
                ++recovered;
        }
        if (recovered != 1)
            return;
        stats.old_determinants[i] = source.determinant();
        stats.new_determinants[i] = next.determinant();
        stats.log_ratio += std::log(static_cast<double>(roots.count) / reverse.count) +
                           std::log(stats.old_determinants[i]) - std::log(stats.new_determinants[i]);
    }
    stats.pairs[1] = count_pairs(ctx, chosen, stats.pairs[0]);
    if (!stats.pairs[1])
        return;
    stats.log_ratio += std::log(static_cast<double>(stats.pairs[0]) / static_cast<double>(stats.pairs[1]));
    if (!std::isfinite(stats.log_ratio))
        return;
    auto& txn = *ctx.runtime.mc.proposal;
    txn.begin(Transaction::Verb::Displace, frame, 12);
    for (const auto& path : old)
    {
        for (int row : path.rows)
            txn.record_touch(frame, row);
    }
    txn.set_log_proposal_ratio(stats.log_ratio);
    txn.mark_connectivity_changed();
    cross_links(frame, old[0].rows, old[1].rows);
    write_displacement(frame, mobile, delta, initial, images);
    last_ = stats;
}
namespace
{

template <std::size_t N>
using ClosureVector = std::array<double, N>;

template <std::size_t N>
using ClosureMatrix = std::array<ClosureVector<N>, N>;

/// Pivoted elimination for the small closure equations. Return log|det A|;
/// a singular or badly conditioned configuration has no usable chart.
template <std::size_t N>
std::optional<double> solve(ClosureMatrix<N> matrix, ClosureVector<N>& rhs)
{
    double log_det = 0;
    for (std::size_t i = 0; i < N; ++i)
    {
        std::size_t pivot = i;
        for (std::size_t row = i + 1; row < N; ++row)
        {
            if (std::abs(matrix[row][i]) > std::abs(matrix[pivot][i]))
                pivot = row;
        }
        if (!(std::abs(matrix[pivot][i]) > 1e-10))
            return std::nullopt;
        std::swap(matrix[i], matrix[pivot]);
        std::swap(rhs[i], rhs[pivot]);
        log_det += std::log(std::abs(matrix[i][i]));
        for (std::size_t row = i + 1; row < N; ++row)
        {
            const double factor = matrix[row][i] / matrix[i][i];
            for (std::size_t col = i + 1; col < N; ++col)
                matrix[row][col] -= factor * matrix[i][col];
            rhs[row] -= factor * rhs[i];
        }
    }
    for (std::size_t i = N; i-- > 0;)
    {
        for (std::size_t col = i + 1; col < N; ++col)
            rhs[i] -= matrix[i][col] * rhs[col];
        rhs[i] /= matrix[i][i];
    }
    return log_det;
}

void apply_torsion(std::vector<Vec3>& points, std::size_t axis_index, double angle)
{
    const Vec3 origin = points[axis_index];
    const Vec3 axis = (points[axis_index + 1] - origin).normalized();
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    for (std::size_t i = axis_index + 2; i < points.size(); ++i)
        points[i] = origin + rotate(points[i] - origin, axis, c, s);
}

struct Closure
{
    Closure(const std::vector<Vec3>& original, bool parallel_rotation)
        : parallel(parallel_rotation), anchor(original[original.size() - 2]), scale((original[1] - original[0]).norm()),
          direction(tail_direction(original)), normal(tail_normal(original)), tangent(direction.cross(normal))
    {
    }

    [[nodiscard]] Vec3 tail_direction(std::span<const Vec3> points) const
    {
        const auto i = points.size() - (parallel ? 3 : 2);
        return (points[i + 1] - points[i]).normalized();
    }

    [[nodiscard]] Vec3 tail_normal(std::span<const Vec3> points) const
    {
        const auto i = points.size() - 3;
        const Vec3 a = points[i + 1] - points[i];
        const Vec3 b = points[i + 2] - points[i + 1];
        if (parallel)
            return a.cross(b).normalized();
        // ConRot only constrains one tail direction. The original bend
        // supplies a fixed tangent basis for the two scalar constraints.
        return b.cross(a).normalized();
    }

    template <std::size_t N>
    [[nodiscard]] ClosureVector<N> residual(std::span<const Vec3> points) const
    {
        const Vec3 dr = tail_direction(points) - direction;
        if constexpr (N == 5)
        {
            const Vec3 dx = (points[points.size() - 2] - anchor) / scale;
            return {dx.x(), dx.y(), dx.z(), dr.dot(normal), dr.dot(tangent)};
        }
        else
        {
            const Vec3 dn = tail_normal(points) - normal;
            return {dr.dot(normal), dr.dot(tangent), dn.dot(tangent)};
        }
    }

    template <std::size_t N>
    [[nodiscard]] ClosureMatrix<N> derivatives(std::span<const Vec3> points) const
    {
        ClosureMatrix<N> a{};
        const Vec3 dir = tail_direction(points);
        const std::size_t anchor_index = points.size() - 2;
        for (std::size_t col = 0; col < N; ++col)
        {
            const std::size_t k = col + 1;
            const Vec3 axis = (points[k + 1] - points[k]).normalized();
            const Vec3 dd = axis.cross(dir);
            if constexpr (N == 5)
            {
                const Vec3 dx = axis.cross(points[anchor_index] - points[k]) / scale;
                a[0][col] = dx.x();
                a[1][col] = dx.y();
                a[2][col] = dx.z();
                a[3][col] = dd.dot(normal);
                a[4][col] = dd.dot(tangent);
            }
            else
            {
                a[0][col] = dd.dot(normal);
                a[1][col] = dd.dot(tangent);
                a[2][col] = axis.cross(tail_normal(points)).dot(tangent);
            }
        }
        return a;
    }

    [[nodiscard]] bool closed(std::span<const Vec3> points) const
    {
        constexpr double tolerance = 1e-10;
        if (!((tail_direction(points) - direction).norm() < tolerance))
            return false;
        if (parallel)
            return (tail_normal(points) - normal).norm() < tolerance;
        return (points[points.size() - 2] - anchor).norm() < tolerance * scale;
    }

    bool parallel;
    Vec3 anchor;
    double scale;
    Vec3 direction;
    Vec3 normal;
    Vec3 tangent;
};

template <std::size_t N>
std::optional<double> close_backbone(const Closure& geometry, std::vector<Vec3>& points, double driver)
{
    apply_torsion(points, 0, driver);
    for (int iteration = 0; iteration < 25; ++iteration)
    {
        auto correction = geometry.residual<N>(points);
        for (double& value : correction)
            value = -value;
        const auto log_det = solve(geometry.derivatives<N>(points), correction);
        if (!log_det || std::any_of(correction.begin(), correction.end(),
                                    [](double theta) { return !std::isfinite(theta) || std::abs(theta) > 1; }))
            return std::nullopt;
        if (geometry.closed(points))
            return log_det;
        for (std::size_t j = 0; j < N; ++j)
            apply_torsion(points, j + 1, correction[j]);
    }
    return std::nullopt;
}

template <std::size_t N>
std::optional<double> reversible_closure(const std::vector<Vec3>& original, std::vector<Vec3>& current, double angle)
{
    const Closure geometry(original, N == 3);
    ClosureVector<N> zero{};
    const auto old_log_det = solve(geometry.derivatives<N>(original), zero);
    const auto new_log_det = close_backbone<N>(geometry, current, angle);
    if (!old_log_det || !new_log_det)
        return std::nullopt;
    // Newton recovers one local branch. Reject jumps which cannot retrace
    // the same branch. There is no root-count factor for this deterministic
    // branch selector. The conditional torsion measure is 1/|det A|.
    auto reverse = current;
    if (!close_backbone<N>(Closure(current, N == 3), reverse, -angle))
        return std::nullopt;
    for (std::size_t i = 0; i < original.size(); ++i)
    {
        if (!((original[i] - reverse[i]).norm() < 1e-8 * geometry.scale))
            return std::nullopt;
    }
    return *old_log_det - *new_log_det;
}

struct ClosureProposal
{
    double log_ratio;
    int forward, reverse;
};

/// Compare the bonds and bends of a closed `trial` with those of the `original`
/// backbone. Return nothing if the closure changed one, else whether every bond
/// stays inside one periodic image.
std::optional<bool> keeps_shape(std::span<const Vec3> trial, const std::vector<Vec3>& original, const Box& box,
                                double scale)
{
    bool admissible = true;
    for (std::size_t i = 1; i < trial.size(); ++i)
    {
        for (std::size_t gap = 1; gap <= std::min<std::size_t>(2, i); ++gap)
        {
            const auto d = trial[i] - trial[i - gap];
            if (!(std::abs(d.norm() - (original[i] - original[i - gap]).norm()) < 1e-9 * scale))
                return std::nullopt;
            if (gap == 1 && !same_image(box, d))
                admissible = false;
        }
    }
    return admissible;
}

/// Give the root draw a reproducible Cartesian order independent of subdivision
/// and of which circle parameter is at a seam.
std::array<int, 16> cartesian_order(const internal::ClosureRoots& roots, int count, const Vec3& origin, double scale)
{
    std::array<int, 16> order{};
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.begin() + count, [&](int a, int b) {
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                const auto x = std::round((roots.points[a][i][j] - origin[j]) / scale * 1e8);
                const auto y = std::round((roots.points[b][i][j] - origin[j]) / scale * 1e8);
                if (x != y)
                    return x < y;
            }
        }
        return a < b;
    });
    return order;
}

template <std::size_t N>
std::optional<ClosureProposal> complete_closure(const std::vector<Vec3>& original, std::vector<Vec3>& current,
                                                double angle, const Box& box, Random& rng)
{
    const Closure geometry(original, N == 3);
    ClosureVector<N> zero{};
    auto old = solve(geometry.derivatives<N>(original), zero);
    if (!old || !std::isfinite(*old))
        return std::nullopt;
    std::array<Vec3, 8> scratch;
    std::span<Vec3> trial(scratch.data(), original.size());
    std::ranges::copy(original, trial.begin());
    int forward = 0;
    double selected = 0;
    for (bool reverse : {false, true})
    {
        const auto& source = reverse ? current : original;
        const auto axis = (source[1] - source[0]).normalized();
        trial[2] = source[1] + rotate(source[2] - source[1], axis, std::cos(angle), std::sin(reverse ? -angle : angle));
        auto roots = internal::closure_roots(source, trial[2]);
        if (!roots.resolved)
            return std::nullopt;
        std::array<double, 16> logs{};
        int count = 0;
        int matches = 0;
        for (int k = 0; k < roots.count; ++k)
        {
            std::copy_n(roots.points[k].begin(), 3, trial.begin() + 3);
            if (!geometry.closed(trial))
                return std::nullopt;
            const auto admissible = keeps_shape(trial, original, box, geometry.scale);
            if (!admissible)
                return std::nullopt;
            if (!*admissible)
                continue;
            auto log = solve(geometry.derivatives<N>(trial), zero);
            if (!log || !std::isfinite(*log))
                return std::nullopt;
            if (reverse)
            {
                bool recovered = true;
                for (std::size_t i = 2; i < 6; ++i)
                    recovered &= (trial[i] - original[i]).norm() < 1e-8 * geometry.scale;
                matches += recovered;
            }
            roots.points[count] = roots.points[k];
            logs[count++] = *log;
        }
        if (!count)
            return std::nullopt;
        if (reverse)
        {
            if (matches != 1)
                return std::nullopt;
            return ClosureProposal{*old - selected + std::log(static_cast<double>(forward) / count), forward, count};
        }
        const auto order = cartesian_order(roots, count, original[1], geometry.scale);
        int choice = order[pick(rng, count)];
        current[2] = trial[2];
        std::copy_n(roots.points[choice].begin(), 3, current.begin() + 3);
        selected = logs[choice];
        forward = count;
    }
    return std::nullopt;
}

} // namespace

PolymerClosureMove::PolymerClosureMove(std::vector<Path> paths, double max_angle, bool parallel, bool all_roots)
    : paths_(std::move(paths)), max_angle_(max_angle), parallel_(parallel), all_roots_(all_roots)
{
    validate_paths(paths_, parallel ? 6 : 8, /*exact=*/true);
    if (!(max_angle > 0 && max_angle <= std::numbers::pi))
        throw std::invalid_argument("Polymer closure requires an angle in (0, pi] radians");
}

ConRotMove::ConRotMove(const std::vector<std::array<TagInt, 8>>& paths, double max_angle, bool all_roots)
    : PolymerClosureMove(to_paths(paths), max_angle, false, all_roots)
{
}

ParallelRotationMove::ParallelRotationMove(const std::vector<std::array<TagInt, 6>>& paths, double max_angle,
                                           bool all_roots)
    : PolymerClosureMove(to_paths(paths), max_angle, true, all_roots)
{
}

std::string PolymerClosureMove::name() const { return parallel_ ? "parallel_rotation" : "conrot"; }

std::vector<DefaultBinding> PolymerClosureMove::default_bindings() const { return proposal_binding(); }

void PolymerClosureMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    forward_.reset();
    reverse_.reset();
    ratio_.reset();
    require_mc(ctx);
    auto& rng = *ctx.runtime.mc.rng;
    auto& frame = ctx.frame;
    const Topology topology(frame);
    const auto path = topology.bonded_path(paths_[pick(rng, paths_.size())]);

    const std::size_t interior_end = parallel_ ? 3 : 6;
    for (std::size_t i = 2; i < interior_end; ++i)
    {
        if (topology.neighbors[path[i]].size() != 2)
            throw std::invalid_argument("Polymer closure requires a branch-free moving backbone");
    }
    std::vector<Vec3> original(path.size());
    original[0] = topology.points[path[0]];
    for (std::size_t i = 1; i < path.size(); ++i)
    {
        const Vec3 delta = mic(frame.box, topology.points[path[i]] - topology.points[path[i - 1]]);
        if (!(delta.norm() > 0))
            return;
        original[i] = original[i - 1] + delta;
    }

    std::vector<int> fragment;
    std::vector<Vec3> unwrapped(frame.nlocal());
    const std::vector<Cut> cuts{{path[1], path[2]}};
    if (parallel_ && !unwrap_fragment(topology, frame.box, path[2], original[2], cuts, fragment, unwrapped))
        return;
    if (parallel_ && std::ranges::find(fragment, path[0]) != fragment.end())
        return;

    const double angle = std::uniform_real_distribution<double>(-max_angle_, max_angle_)(rng);
    auto rotated = original;
    ClosureProposal proposal{};
    if (all_roots_)
    {
        auto complete = parallel_ ? complete_closure<3>(original, rotated, angle, frame.box, rng)
                                  : complete_closure<5>(original, rotated, angle, frame.box, rng);
        if (!complete)
            return;
        proposal = *complete;
    }
    else
    {
        const auto log_ratio = parallel_ ? reversible_closure<3>(original, rotated, angle)
                                         : reversible_closure<5>(original, rotated, angle);
        if (!log_ratio)
            return;

        proposal = {*log_ratio, 1, 1};
    }
    std::vector<int> moving;
    std::vector<Vec3> displacements;
    const auto check_bond = [&](std::size_t i) { return same_image(frame.box, rotated[i] - rotated[i - 1]); };
    for (std::size_t i = 2; i < interior_end; ++i)
    {
        if (!check_bond(i))
            return;
        moving.push_back(path[i]);
        displacements.push_back(rotated[i] - original[i]);
    }
    if (!check_bond(interior_end))
        return;
    if (parallel_)
    {
        // Both tail orientation constraints are satisfied. The component
        // beyond the moving atom is translated as a rigid body.
        const Vec3 translation = rotated[3] - original[3];
        for (const int row : fragment)
        {
            if (row == path[2])
                continue;
            moving.push_back(row);
            displacements.push_back(translation);
        }
    }
    auto& txn = *ctx.runtime.mc.proposal;
    displace(frame, txn, moving, topology.points, displacements);
    txn.set_log_proposal_ratio(proposal.log_ratio);
    forward_ = proposal.forward;
    reverse_ = proposal.reverse;
    ratio_ = proposal.log_ratio;
}

InterphaseRotationMove::InterphaseRotationMove(double max_angle) : max_angle_(max_angle)
{
    if (!(max_angle > 0 && max_angle <= std::numbers::pi))
        throw std::invalid_argument("Interphase rotation requires max_angle in (0, pi] radians");
}

std::vector<DefaultBinding> InterphaseRotationMove::default_bindings() const { return proposal_binding(); }

void InterphaseRotationMove::build(const BuildContext& ctx)
{
    if (active_)
        throw std::logic_error("InterphaseRotationMove: already active in a run");
    auto& frame = ctx.frame;
    if (!frame.has("atoms", kAtomGroupMask.key))
        throw std::invalid_argument("Supply atoms.group_mask with mobile (0) and frozen stem (1 or 2) labels");
    if (!frame.has("atoms", kAtom_tag.key) || !frame.has_bonded())
        throw std::invalid_argument("Supply unique atoms.tag and linear backbone bonds for interphase rotation");
    const Topology graph(frame);
    const auto labels = frame.span(kAtomGroupMask);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    population_ = frame.nlocal();
    loops_ = ties_ = 0;
    windows_.clear();
    forward_.reset();
    reverse_.reset();
    ratio_.reset();
    std::vector<bool> seen(population_);
    std::vector<int> chain;
    for (int i = 0; i < population_; ++i)
    {
        const auto& edges = graph.neighbors[i];
        if (labels[i] < 0 || labels[i] > 2)
            throw std::invalid_argument("Use only 0, 1 or 2 in atoms.group_mask for interphase rotation");
        if (edges.empty() || edges.size() > 2 || (edges.size() == 2 && edges.front().first == edges.back().first))
            throw std::invalid_argument("Supply unbranched linear chains with distinct backbone bonds");
    }
    for (int start = 0; start < population_; ++start)
    {
        if (seen[start] || graph.neighbors[start].size() != 1)
            continue;
        graph.trace_chain(start, seen, chain, tags.data());
        for (std::size_t i = 0; i < chain.size();)
        {
            if (labels[chain[i]] != 0)
            {
                ++i;
                continue;
            }
            const auto first = i;
            while (i < chain.size() && labels[chain[i]] == 0)
                ++i;
            if (first < 2 || i + 2 > chain.size() || labels[chain[first - 2]] != labels[chain[first - 1]] ||
                labels[chain[i]] != labels[chain[i + 1]])
                throw std::invalid_argument("Bound each mobile segment with two equally labeled frozen beads per end");
            if (i - first < 4)
                throw std::invalid_argument("Supply at least four mobile beads per interphase segment");
            if (labels[chain[first - 1]] == labels[chain[i]])
            {
                ++loops_;
            }
            else
            {
                ++ties_;
            }
            for (auto j = first; j + 4 <= i; ++j)
            {
                auto& window = windows_.emplace_back();
                for (std::size_t k = 0; k < window.size(); ++k)
                    window[k] = tags[chain[j - 2 + k]];
            }
        }
    }
    if (std::ranges::find(seen, false) != seen.end())
        throw std::invalid_argument("Interphase rotation requires linear chains without rings");
    if (windows_.empty())
        throw std::invalid_argument("Supply at least one anchored mobile segment for interphase rotation");
    original_.resize(8);
    rotated_.resize(8);
    if (auto* proposal = ctx.runtime.mc.proposal)
        proposal->reserve_rows(frame, 4);
    active_ = true;
}

void InterphaseRotationMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    forward_.reset();
    reverse_.reset();
    ratio_.reset();
    require_mc(ctx);
    auto& frame = ctx.frame;
    auto& rng = *ctx.runtime.mc.rng;
    if (frame.nlocal() != population_ || !frame.has_bonded())
        throw std::invalid_argument("Keep the interphase population and bond graph fixed");
    const auto& window = windows_[pick(rng, windows_.size())];
    const auto& index = frame.meta.get(kTagIndex);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto counts = frame.span(kAtom_num_bond);
    const auto partners = frame.span(kAtom_bond_atom);
    const auto labels = frame.span(kAtomGroupMask);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::array<int, 8> rows{};
    std::array<Vec3, 8> wrapped;
    for (std::size_t i = 0; i < window.size(); ++i)
    {
        const auto it = index.find(window[i]);
        if (it == index.end() || it->second < 0 || it->second >= population_ || tags[it->second] != window[i])
            throw std::invalid_argument("Keep all interphase tags owned and indexed throughout the run");
        const int row = it->second;
        if (counts[row] < 0 || counts[row] > partners.cols() || counts[row] > 2)
            throw std::invalid_argument("Keep the interphase backbone bonds fixed throughout the run");
        rows[i] = row;
        if (i >= 2 && i < 6 && labels[row] != 0)
            throw std::invalid_argument("Keep atoms.group_mask fixed during interphase rotation");
        wrapped[i] = {x[row], y[row], z[row]};
        if (i == 0)
        {
            original_[0] = wrapped[0];
            continue;
        }
        // A bond is stored only on its owner, which may be either endpoint.
        int edges = 0;
        for (auto j : {i - 1, i})
        {
            const TagInt other = window[j == i ? i - 1 : i];
            for (int k = 0; k < counts[rows[j]]; ++k)
            {
                if (partners(rows[j], k) == other)
                    ++edges;
            }
        }
        if (edges != 1)
            throw std::invalid_argument("Keep the interphase backbone bonds fixed throughout the run");
        const Vec3 delta = mic(frame.box, wrapped[i] - wrapped[i - 1]);
        if (!(delta.norm() > 0))
            return;
        original_[i] = original_[i - 1] + delta;
    }

    std::ranges::copy(original_, rotated_.begin());
    const double angle = std::uniform_real_distribution<double>(-max_angle_, max_angle_)(rng);
    const auto proposal = complete_closure<5>(original_, rotated_, angle, frame.box, rng);
    if (!proposal)
        return;

    auto& txn = *ctx.runtime.mc.proposal;
    txn.begin(Transaction::Verb::Displace, frame, 4);
    const auto image = std::as_const(frame).span(kAtom_image);
    std::array<std::array<ImageInt, 3>, 4> images{};
    std::array<Vec3, 4> deltas;
    for (std::size_t i = 0; i < 4; ++i)
    {
        const int row = rows[i + 2];
        txn.record_touch(frame, row);
        images[i] = {image(row, 0), image(row, 1), image(row, 2)};
        deltas[i] = rotated_[i + 2] - original_[i + 2];
    }
    write_displacement(frame, std::span(rows).subspan<2, 4>(), deltas, std::span(wrapped).subspan<2, 4>(), images);
    txn.set_log_proposal_ratio(proposal->log_ratio);
    forward_ = proposal->forward;
    reverse_ = proposal->reverse;
    ratio_ = proposal->log_ratio;
}

AtomIdentityExchangeMove::AtomIdentityExchangeMove(std::vector<std::array<TagInt, 2>> pairs) : pairs_(std::move(pairs))
{
    validate_paths(to_paths(pairs_), 2);
}

std::vector<DefaultBinding> AtomIdentityExchangeMove::default_bindings() const { return proposal_binding(); }

void AtomIdentityExchangeMove::build(const BuildContext& ctx)
{
    auto& frame = ctx.frame;
    // An incoming index can cover only part of the owned rows.
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    const auto& index = frame.meta.get(kTagIndex);
    if (index.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("Polymer moves require unique owned atom tags");
    for (const auto& pair : pairs_)
    {
        for (const auto tag : pair)
        {
            if (!index.contains(tag))
                throw std::invalid_argument("Polymer move references an unknown atom tag");
        }
    }
}

namespace
{
// Each record lives on j. A reversed proper path lives on k, while an
// improper is ordered even when both exchanged tags occur in the same term.
// Compare multiplicities in these rows only, without changing scoring order.
template <std::size_t N, bool Ordered = false>
void require_exchange_symmetry(const auto& owned, const auto& counts, const auto& atoms, const auto& types,
                               const std::array<TagInt, 2>& tags, bool bonded, const auto& row_for, const char* family)
{
    using Term = std::array<TagInt, N>;
    const auto selected = [&](TagInt tag) { return tag == tags[0] || tag == tags[1]; };
    const auto term_at = [&](int row, int slot) {
        const int offset = slot * static_cast<int>(N - 1);
        Term term{atoms(row, offset), owned[row], atoms(row, offset + 1)};
        if constexpr (N == 4)
            term[3] = atoms(row, offset + 2);
        return term;
    };
    const auto multiplicity = [&](Term term, int type) {
        const auto count_order = [&] {
            const int row = row_for(term[1]);
            int matches = 0;
            for (int slot = 0; slot < counts[row]; ++slot)
                matches += types(row, slot) == type && term_at(row, slot) == term;
            return matches;
        };
        int matches = count_order();
        if constexpr (!Ordered)
        {
            std::ranges::reverse(term);
            matches += count_order();
        }
        return matches;
    };
    const auto invalid = [&] {
        throw std::invalid_argument(std::string("AtomIdentityExchangeMove requires matching typed ") + family +
                                    " terms on distinct owned atoms at bonded terminal sites");
    };
    for (int row = 0; row < static_cast<int>(owned.size()); ++row)
    {
        for (int slot = 0; slot < counts[row]; ++slot)
        {
            const auto term = term_at(row, slot);
            if (!std::ranges::any_of(term, selected))
                continue;
            if (!bonded || (!Ordered && (selected(term[1]) || (N == 4 && selected(term[2])))))
                invalid();
            auto image = term;
            for (auto& tag : image)
            {
                if (row_for(tag) < 0 || std::ranges::count(term, tag) != 1)
                    invalid();
                if (selected(tag))
                    tag = tag == tags[0] ? tags[1] : tags[0];
            }
            const int type = types(row, slot);
            if (multiplicity(term, type) != multiplicity(image, type))
                invalid();
        }
    }
}

template <class RowFor>
void require_matching_terminals(const Frame& frame, const std::array<TagInt, 2>& tags, int a, int b,
                                const RowFor& row_for)
{
    const int n = frame.nlocal();
    const auto selected = [&](TagInt tag) { return tag == tags[0] || tag == tags[1]; };
    const std::span owned(frame.span(kAtom_tag).data(), n);
    const auto count = frame.span(kAtom_num_bond);
    const auto partners = frame.span(kAtom_bond_atom);
    const auto types = frame.span(kAtom_bond_type);
    // A bond is stored once, on either endpoint. Compare the two
    // optional (center, type) records, including the both-empty case.
    std::optional<std::pair<int, int>> left;
    std::optional<std::pair<int, int>> right;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < count[i]; ++j)
        {
            if (i != a && i != b && !selected(partners(i, j)))
                continue;
            int terminal = i;
            int center = row_for(partners(i, j));
            if (center < 0)
                throw std::runtime_error("Polymer moves require all bonded atoms on one rank");
            if (center == a || center == b)
                std::swap(terminal, center);
            auto& edge = terminal == a ? left : right;
            if (edge || center == a || center == b)
            {
                throw std::invalid_argument("AtomIdentityExchangeMove requires distinct terminal "
                                            "sites");
            }
            edge.emplace(center, types(i, j));
        }
    }
    if (left != right)
    {
        throw std::invalid_argument("AtomIdentityExchangeMove requires two unbonded atoms or "
                                    "matching terminal bonds to one center");
    }

    require_exchange_symmetry<3>(owned, frame.span(kAtom_num_angle), frame.span(kAtom_angle_atom),
                                 frame.span(kAtom_angle_type), tags, left.has_value(), row_for, "angle");
    require_exchange_symmetry<4>(owned, frame.span(kAtom_num_dihedral), frame.span(kAtom_dihedral_atom),
                                 frame.span(kAtom_dihedral_type), tags, left.has_value(), row_for, "dihedral");
    require_exchange_symmetry<4, true>(owned, frame.span(kAtom_num_improper), frame.span(kAtom_improper_atom),
                                       frame.span(kAtom_improper_type), tags, left.has_value(), row_for, "improper");
}
} // namespace

void AtomIdentityExchangeMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    require_mc(ctx);
    auto& frame = ctx.frame;
    auto& txn = *ctx.runtime.mc.proposal;
    const auto& tags = pairs_[pick(*ctx.runtime.mc.rng, pairs_.size())];
    const auto owned = std::as_const(frame).span(kAtom_tag);
    const auto& index = frame.meta.get(kTagIndex);
    const int n = frame.nlocal();
    const auto row_for = [&](TagInt tag) {
        const auto it = index.find(tag);
        if (it != index.end() && it->second >= 0 && it->second < n && owned[it->second] == tag)
            return it->second;
        // A population move can compact the owned rows between proposals.
        int row = -1;
        for (int i = 0; i < n; ++i)
        {
            if (owned[i] != tag)
                continue;
            if (row >= 0)
                throw std::runtime_error("Polymer moves require unique owned atom tags");
            row = i;
        }
        return row;
    };
    const int a = row_for(tags[0]);
    const int b = row_for(tags[1]);
    if (a < 0 || b < 0)
        throw std::invalid_argument("Polymer move references an unknown atom tag");

    if (frame.has_bonded())
        require_matching_terminals(frame, tags, a, b, row_for);

    txn.begin(Transaction::Verb::Displace, frame, 2);
    txn.record_touch(frame, a);
    txn.record_touch(frame, b);
    txn.set_log_proposal_ratio(0);
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    auto images = frame.span(kAtom_image);
    std::swap(x[a], x[b]);
    std::swap(y[a], y[b]);
    std::swap(z[a], z[b]);
    for (int d = 0; d < 3; ++d)
        std::swap(images(a, d), images(b, d));
}

CBMCMove::CBMCMove(std::vector<Path> paths, int trials, double bond_sigma, double bias_beta, bool move_branches)
    : CBMCMove(std::move(paths), trials, bond_sigma, bias_beta, move_branches, Endpoint::Free)
{
}

CBMCMove::CBMCMove(std::vector<Path> paths, int trials, double bond_sigma, double bias_beta, bool move_branches,
                   Endpoint endpoint)
    : paths_(std::move(paths)), trials_(trials), bond_sigma_(bond_sigma), bias_beta_(bias_beta),
      fixed_endpoint_(endpoint == Endpoint::Fixed), move_branches_(move_branches)
{
    validate_paths(paths_, fixed_endpoint_ ? 3 : 2);
    if (trials < 1 || !(bond_sigma > 0 && std::isfinite(bond_sigma)) || !(bias_beta >= 0 && std::isfinite(bias_beta)))
    {
        throw std::invalid_argument("CBMC requires trials >= 1, finite sigma > "
                                    "0 and finite bias_beta >= 0");
    }
    std::size_t stages = 0;
    for (const auto& path : paths_)
        stages = std::max(stages, path.size() - 1 - static_cast<std::size_t>(fixed_endpoint_));
    offsets_.resize(stages + 1);
    log_weights_.resize(trials_);
    proposal_.forward.reserve(stages * trials_);
    proposal_.reverse.reserve(stages * trials_);
    proposal_.chosen.reserve(stages);
    proposal_.log_forward.reserve(stages);
    proposal_.log_reverse.reserve(stages);
}

ExtendedCBMCMove::ExtendedCBMCMove(std::vector<Path> paths, int trials, double bond_sigma, double bias_beta,
                                   bool move_branches)
    : CBMCMove(std::move(paths), trials, bond_sigma, bias_beta, move_branches, Endpoint::Fixed)
{
}

std::string CBMCMove::name() const { return fixed_endpoint_ ? "extended_cbmc" : "cbmc"; }

std::vector<DefaultBinding> CBMCMove::default_bindings() const { return proposal_binding(); }

void CBMCMove::build(const BuildContext& ctx)
{
    parent_.reserve(ctx.frame.capacity());
    const auto rows = move_branches_ ? ctx.frame.capacity() : offsets_.size() - 1;
    if (auto* proposal = ctx.runtime.mc.proposal)
        proposal->reserve_rows(ctx.frame, static_cast<int>(rows));
    moving_.reserve(rows);
    deltas_.reserve(rows);
    original_.reserve(rows);
    original_images_.reserve(rows);
}

namespace
{
// The rows that move with each regrown bead: the bead, then its branches.
void collect_moving_rows(const Topology& topology, const std::vector<int>& path, std::size_t end, bool move_branches,
                         std::vector<int>& parent, std::vector<int>& moving, std::vector<std::size_t>& offsets)
{
    // Mark every backbone row before exploring any tree. bonded_path
    // guarantees the consecutive edges, so the degree also detects duplicates.
    constexpr int backbone = -2;
    constexpr int unseen = -1;
    parent.assign(topology.neighbors.size(), unseen);
    for (int row : path)
        parent[row] = backbone;
    for (std::size_t i = 0; i < path.size(); ++i)
    {
        const auto& edges = topology.neighbors[path[i]];
        const auto degree =
            std::count_if(edges.begin(), edges.end(), [&](const auto& edge) { return parent[edge.first] == backbone; });
        if (degree != (i == 0 || i + 1 == path.size() ? 1 : 2))
        {
            throw std::invalid_argument("CBMC path must have exactly one bond between consecutive "
                                        "tags and no other internal bonds");
        }
    }

    // Each root and its descendants occupy one contiguous range. The
    // output doubles as a traversal queue. A revisit means two routes
    // to a bead, including an attachment to a fixed anchor.
    moving.clear();
    for (std::size_t i = 1; i < end; ++i)
    {
        moving.push_back(path[i]);
        if (move_branches)
        {
            for (auto k = offsets[i - 1]; k < moving.size(); ++k)
            {
                const int row = moving[k];
                for (const auto& edge : topology.neighbors[row])
                {
                    const int next = edge.first;
                    if (next == parent[row] || (row == path[i] && parent[next] == backbone))
                        continue;
                    if (parent[next] != unseen)
                    {
                        throw std::invalid_argument("CBMC moving branches must be trees with a single "
                                                    "path attachment");
                    }
                    parent[next] = row;
                    moving.push_back(next);
                }
            }
        }
        offsets[i] = moving.size();
    }
}
} // namespace

void CBMCMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    complete_ = false;
    require_mc(ctx);
    const auto& evaluate = ctx.runtime.mc.evaluate_trial;
    if (!evaluate)
        throw std::logic_error("CBMC requires the MC energy evaluator");

    auto& rng = *ctx.runtime.mc.rng;
    auto& frame = ctx.frame;
    auto& txn = *ctx.runtime.mc.proposal;
    const Topology topology(frame);
    const auto path = topology.bonded_path(paths_[pick(rng, paths_.size())]);
    const std::size_t end = path.size() - (fixed_endpoint_ ? 1 : 0);
    collect_moving_rows(topology, path, end, move_branches_, parent_, moving_, offsets_);

    std::vector<Vec3> old(path.size());
    old[0] = topology.points[path[0]];
    for (std::size_t i = 1; i < path.size(); ++i)
        old[i] = old[i - 1] + mic(frame.box, topology.points[path[i]] - topology.points[path[i - 1]]);

    // Every candidate starts from the same wrapped coordinates and images.
    record_displacement(frame, txn, moving_, topology.points, original_, original_images_);
    deltas_.resize(moving_.size());
    const auto install = [&](const std::vector<Vec3>& points) {
        for (std::size_t j = 1; j < end; ++j)
            std::fill(deltas_.data() + offsets_[j - 1], deltas_.data() + offsets_[j], points[j] - old[j]);
        // A score can resize the ghost halo and invalidate old column views.
        // Rebind once per candidate write under its own resolution window.
        const detail::ScopeExit restore(
            [&frame, saved = frame.resolution_window()] { frame.restore_resolution_window(saved); });
        frame.begin_resolution_window(kResolveBudgetPerLaunch);
        write_displacement(frame, moving_, deltas_, original_, original_images_);
        frame.end_resolution_window("CBMC trial coordinates");
    };

    const auto mean = [&](const Vec3& previous, std::size_t i) {
        if (!fixed_endpoint_)
            return previous;
        return previous + (old.back() - previous) / static_cast<double>(path.size() - i);
    };
    const auto sigma = [&](std::size_t i) {
        if (!fixed_endpoint_)
            return bond_sigma_;
        const auto remaining = static_cast<double>(path.size() - i);
        return bond_sigma_ * std::sqrt((remaining - 1) / remaining);
    };

    std::vector<Vec3> suffix_noise(path.size());
    std::vector<Vec3> trial = old;
    constexpr double invalid = -std::numeric_limits<double>::infinity();
    const auto weight = [&](const std::vector<Vec3>& prefix, std::size_t i, const Vec3& candidate) {
        std::copy_n(prefix.begin(), i, trial.begin());
        trial[i] = candidate;
        if (!same_image(frame.box, trial[i] - trial[i - 1]))
            return invalid;
        for (std::size_t j = i + 1; j < end && (bias_beta_ != 0 || fixed_endpoint_); ++j)
        {
            trial[j] = mean(trial[j - 1], j) + suffix_noise[j];
            if (!same_image(frame.box, trial[j] - trial[j - 1]))
                return invalid;
        }
        if (fixed_endpoint_ && !same_image(frame.box, old.back() - trial[end - 1]))
            return invalid;
        if (bias_beta_ == 0)
            return 0.0;
        install(trial);
        const auto energy = (*evaluate)();
        if (std::isnan(energy) || energy == invalid)
            throw std::runtime_error("Invalid candidate energy in CBMC");
        const double log_weight = -bias_beta_ * energy;
        if (log_weight == -invalid)
            throw std::runtime_error("CBMC candidate weight overflow");
        return log_weight;
    };

    const auto reject = [&] {
        txn.rollback(frame);
        txn.begin(Transaction::Verb::None, frame);
    };
    std::vector<Vec3> grown = old;
    std::vector<Vec3> candidates(trials_);
    std::vector<double> forward(trials_);
    std::vector<double> reverse(trials_);
    proposal_.forward.resize((end - 1) * trials_);
    proposal_.reverse.resize((end - 1) * trials_);
    proposal_.chosen.resize(end - 1);
    proposal_.log_forward.resize(end - 1);
    proposal_.log_reverse.resize(end - 1);
    const auto normalize = [](std::vector<double>& weights, double shift, double* probabilities) {
        double total = 0;
        for (double& log_w : weights)
        {
            log_w = std::exp(log_w - shift);
            total += log_w;
        }
        for (double w : weights)
            *probabilities++ = w / total;
        return std::log(total);
    };

    double log_ratio = 0;
    for (std::size_t i = 1; i < end; ++i)
    {
        // The future beads in a candidate score are provisional. Share
        // independent suffix noise between the forward and reverse pools
        // so both use exactly the same conditional scoring function.
        if (bias_beta_ != 0 || fixed_endpoint_)
        {
            for (std::size_t j = i + 1; j < end; ++j)
                suffix_noise[j] = gaussian_vector(rng, sigma(j));
        }
        const Vec3 forward_mean = mean(grown[i - 1], i);
        const Vec3 reverse_mean = mean(old[i - 1], i);
        const double width = sigma(i);
        for (int k = 0; k < trials_; ++k)
        {
            candidates[k] = forward_mean + gaussian_vector(rng, width);
            forward[k] = weight(grown, i, candidates[k]);
        }
        const double maximum = *std::ranges::max_element(forward);
        const double old_weight = weight(old, i, old[i]);
        if (maximum == invalid || old_weight == invalid)
        {
            reject();
            return;
        }
        log_weights_ = forward;
        const auto offset = (i - 1) * trials_;
        const double log_forward_sum = normalize(forward, maximum, proposal_.forward.data() + offset);
        const auto chosen = std::discrete_distribution<int>(forward.begin(), forward.end())(rng);
        grown[i] = candidates[chosen];
        reverse[0] = old_weight;
        for (int k = 1; k < trials_; ++k)
            reverse[k] = weight(old, i, reverse_mean + gaussian_vector(rng, width));
        const double reverse_max = *std::ranges::max_element(reverse);
        const double log_reverse_sum = normalize(reverse, reverse_max, proposal_.reverse.data() + offset);
        proposal_.chosen[i - 1] = chosen;
        proposal_.log_forward[i - 1] = maximum + log_forward_sum;
        proposal_.log_reverse[i - 1] = reverse_max + log_reverse_sum;
        const double log_reference_ratio = 0.5 * (((grown[i] - forward_mean) / width).norm_squared() -
                                                  ((old[i] - reverse_mean) / width).norm_squared());
        log_ratio += log_reference_ratio + (old_weight - reverse_max) - (log_weights_[chosen] - maximum) +
                     log_forward_sum - log_reverse_sum;
    }
    if (!std::isfinite(log_ratio))
    {
        reject();
        return;
    }
    install(grown);
    txn.set_log_proposal_ratio(log_ratio);
    proposal_.log_ratio = log_ratio;
    complete_ = true;
}

} // namespace ATV::cpu::mc
