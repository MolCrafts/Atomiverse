#include "atomiverse/cpu/multiscale/continuum_tie.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/internal/point_location.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "internal/surface_trace.h"
#include "internal/tie_geometry.h"

namespace ATV::cpu
{

namespace
{

/// Axes of the entries of `kStress`: xx yy zz xy xz yz.
constexpr int kVoigt[6][2]{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};

/// Whether a point is near enough to an element to be worth locating. The
/// margin allows for edges that bulge past their nodes.
bool near(std::span<const Vec3> position, const Vec3& point)
{
    constexpr double kMargin = 0.25;
    Vec3 low = position[0];
    Vec3 high = position[0];
    for (const Vec3& at : position)
    {
        for (int d = 0; d < 3; ++d)
        {
            low[d] = std::min(low[d], at[d]);
            high[d] = std::max(high[d], at[d]);
        }
    }
    const double margin = kMargin * (high - low).norm();
    for (int d = 0; d < 3; ++d)
    {
        if (point[d] < low[d] - margin || point[d] > high[d] + margin)
            return false;
    }
    return true;
}

/// Combine the values of all ranks in place; nothing to do on one rank.
template <typename T>
void over_ranks(const Context& runtime, std::span<T> values, bool sum)
{
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(runtime))
        MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()),
                      std::is_same_v<T, double> ? MPI_DOUBLE : MPI_INT, sum ? MPI_SUM : MPI_MAX,
                      runtime.md.dd->cart_comm);
#else
    (void)runtime, (void)values, (void)sum;
#endif
}

} // namespace

void add_ties(Frame& frame, const fem::Element& element, std::span<const TagInt> atom, std::span<const Vec3> point)
{
    if (atom.size() != point.size())
        throw std::invalid_argument("add_ties: give one point per atom");
    if (frame.blocks.contains("ties"))
        throw std::invalid_argument("add_ties: the frame already has ties");
    const int size = static_cast<int>(element.nodes().size());
    Block ties(static_cast<int>(atom.size()));
    ties.insert(kTieAtom.key, {.dtype = ColDType::Tag});
    ties.insert(kTieNodes.key, {.dtype = ColDType::Int, .cols = size});
    ties.insert(kTieWeights.key, {.dtype = ColDType::Acc, .cols = size});
    const auto nodes = ties.span(kTieNodes);
    const auto weights = ties.span(kTieWeights);
    struct Match
    {
        bool found = false;
        bool precise = false;
        bool conflict = false;
    };
    std::vector<Match> matches(atom.size());
    internal::NodalWeightRanges ranges;
    // Neighbors extrapolate differently to a point just off their shared face. The locator
    // accepts 1e-9 of an element, which a skew or quadratic one amplifies.
    constexpr double kExtrapolated = 1e-7;
    std::vector<Vec3> relative(size);
    std::vector<double> value(size);
    fem::for_each_element(frame, element, [&](int, std::span<const int> node, std::span<const Vec3> position) {
        // Keep precision when a small cell sits far from the origin.
        for (int a = 0; a < size; ++a)
            relative[a] = position[a] - position[0];
        for (std::size_t t = 0; t < atom.size(); ++t)
        {
            if (!near(position, point[t]))
                continue;
            const auto hit = fem::internal::PointLocation::find(element, relative, point[t] - position[0]);
            auto& match = matches[t];
            if (!hit || (match.precise && !hit->precise))
                continue;
            element.values(hit->at, value);
            const int row = static_cast<int>(t);
            if (match.found && match.precise == hit->precise)
            {
                // Sum each hit separately, including repeated global nodes.
                // Absent nodes have zero weight on that side of the comparison.
                std::map<int, std::pair<double, double>> loads;
                for (int a = 0; a < size; ++a)
                {
                    loads[nodes(row, a)].first += weights(row, a);
                    loads[node[a]].second += value[a];
                }
                for (const auto& [n, load] : loads)
                {
                    if (!ranges.include(row, n, load.first, load.second,
                                        match.precise ? internal::NodalWeightRanges::kTolerance : kExtrapolated))
                        match.conflict = true;
                }
                continue;
            }
            // A precise hit supersedes all extrapolations, even conflicting ones.
            if (match.found)
                ranges.reset(row);
            for (int a = 0; a < size; ++a)
            {
                nodes(row, a) = node[a];
                weights(row, a) = value[a];
            }
            match = {.found = true, .precise = hit->precise};
        }
    });
    for (std::size_t t = 0; t < matches.size(); ++t)
    {
        if (!matches[t].found)
        {
            throw std::invalid_argument("add_ties: point " + std::to_string(t) +
                                        " lies outside the mesh; move it onto the solid");
        }
        if (matches[t].conflict)
            throw std::invalid_argument("add_ties: point " + std::to_string(t) + " has conflicting nodal weights");
    }
    std::ranges::copy(atom, ties.span(kTieAtom).data());
    frame.blocks.emplace("ties", std::move(ties));
}

void add_surface_ties(Frame& frame, std::span<const std::vector<int>> faces, std::span<const TagInt> atom,
                      std::span<const Vec3> point)
{
    if (frame.blocks.contains("ties"))
        throw std::invalid_argument("add_surface_ties: the frame already has ties");
    if (atom.empty() || atom.size() != point.size() || atom.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("add_surface_ties: give one reference point per atom and at least one atom");
    if (faces.empty() || !frame.blocks.contains("nodes") || frame.block("nodes").rows() <= 0)
        throw std::invalid_argument("add_surface_ties: supply reference nodes and faces");

    const auto scalar = [&](const auto& key) {
        try
        {
            const auto column = std::as_const(frame).span(key);
            if (column.cols() != 1 || frame.block(key.block).unset(key.key))
                throw std::invalid_argument("add_surface_ties: supply one value per row of " + std::string(key.key));
            return column;
        }
        catch (const column_error& e)
        {
            throw std::invalid_argument("add_surface_ties: " + std::string(e.what()));
        }
    };
    std::unordered_set<TagInt> tags;
    for (const TagInt tag : atom)
    {
        if (tag < 0 || !tags.insert(tag).second)
            throw std::invalid_argument("add_surface_ties: give distinct nonnegative atom tags");
    }
    // A mesh-only frame may be prepared before the atoms are loaded.
    if (frame.nlocal() > 0)
    {
        const auto owned = scalar(kAtom_tag);
        if (frame.block("atoms").rows() < frame.nlocal())
            throw std::invalid_argument("add_surface_ties: supply one tag per atom");
        std::unordered_set<TagInt> available;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (owned[i] < 0 || !available.insert(owned[i]).second)
                throw std::invalid_argument("add_surface_ties: the frame needs unique nonnegative atom tags");
        }
        for (const TagInt tag : atom)
        {
            if (!available.contains(tag))
                throw std::invalid_argument("add_surface_ties: unknown atom tag " + std::to_string(tag));
        }
    }
    std::vector<Vec3> position(frame.block("nodes").rows());
    for (int d = 0; d < 3; ++d)
    {
        const auto axis = scalar(fem::kNodePosition[d]);
        for (std::size_t i = 0; i < position.size(); ++i)
        {
            if (!std::isfinite(axis[i]))
                throw std::invalid_argument("add_surface_ties: supply finite node positions");
            position[i][d] = axis[i];
        }
        for (const Vec3& site : point)
        {
            if (!std::isfinite(site[d]))
                throw std::invalid_argument("add_surface_ties: supply finite reference points");
        }
    }

    const auto rows = internal::surface_trace(position, faces, point);
    const int width = static_cast<int>(std::ranges::max_element(rows, {}, &internal::SurfaceRow::size)->size());
    Block ties(static_cast<int>(atom.size()));
    ties.insert(kTieAtom.key, {.dtype = ColDType::Tag});
    ties.insert(kTieNodes.key, {.dtype = ColDType::Int, .cols = width});
    ties.insert(kTieWeights.key, {.dtype = ColDType::Acc, .cols = width});
    std::ranges::copy(atom, ties.span(kTieAtom).data());
    const auto nodes = ties.span(kTieNodes);
    const auto weights = ties.span(kTieWeights);
    for (int t = 0; t < ties.rows(); ++t)
    {
        int a = 0;
        for (const auto& [node, weight] : rows[t])
        {
            nodes(t, a) = node;
            weights(t, a) = weight;
            ++a;
        }
    }
    frame.blocks.emplace("ties", std::move(ties));
}

ContinuumTie::ContinuumTie(double stiffness) : stiffness_(stiffness)
{
    if (!(stiffness > 0) || !std::isfinite(stiffness))
        throw std::invalid_argument("ContinuumTie needs a positive stiffness");
}

std::vector<DefaultBinding> ContinuumTie::default_bindings() const
{
    return {ATV::make_binding(ATV::md::Phase::force)};
}

void ContinuumTie::build(const BuildContext& ctx)
{
    const Frame& frame = ctx.frame;
    axis_.clear();
    for (int d = 0; d < 3; ++d)
    {
        if (frame.has("nodes", fem::Elasticity::kUnknowns[d].value.key))
        {
            axis_.push_back(d);
            // Resolved here so that a missing column fails before a step.
            (void)frame.span(kNodeTieForce[d]);
        }
    }
    internal::validate_ties(frame);
    const auto atom = frame.span(kTieAtom);
    const int ties = frame.block("ties").rows();
    const int nodes = frame.block("nodes").rows();
    const TagInt* tag = std::as_const(frame).span(kAtom_tag).data();
    const std::unordered_set<TagInt> owned(tag, tag + frame.nlocal());
    std::vector<int> exists(ties);
    for (int t = 0; t < ties; ++t)
        exists[t] = static_cast<int>(owned.contains(atom[t]));
    over_ranks(ctx.runtime, std::span(exists), /*sum=*/false);
    for (int t = 0; t < ties; ++t)
    {
        if (!exists[t])
            internal::reject_tie(t, "names atom " + std::to_string(atom[t]) + ", which does not exist");
    }
    wire_.assign(axis_.size() * nodes + 2, 0.0);
}

void ContinuumTie::launch(const LaunchContext& ctx)
{
    if (!ctx.at(ATV::md::Phase::force))
        return;
    Frame& frame = ctx.frame;
    const std::array<const StorageReal*, 3> x{frame.span(kAtom_x).data(), frame.span(kAtom_y).data(),
                                              frame.span(kAtom_z).data()};
    const std::array<AccReal*, 3> f{frame.span(kAtom_fx).data(), frame.span(kAtom_fy).data(),
                                    frame.span(kAtom_fz).data()};
    std::array<const AccReal*, 3> node_x{};
    std::array<const AccReal*, 3> node_u{};
    std::array<AccReal*, 3> node_f{};
    for (int d = 0; d < 3; ++d)
        node_x[d] = frame.span(fem::kNodePosition[d]).data();
    for (const int d : axis_)
    {
        node_u[d] = frame.span(fem::Elasticity::kUnknowns[d].value).data();
        node_f[d] = frame.span(kNodeTieForce[d]).data();
        std::fill_n(node_f[d], frame.block("nodes").rows(), 0.0);
    }
    const auto atom = frame.span(kTieAtom);
    const auto nodes = frame.span(kTieNodes);
    const auto weights = frame.span(kTieWeights);
    const auto& row_of = frame.meta.get(kTagIndex); // owned atoms
    const int ties = frame.block("ties").rows();
    double energy = 0;
    int evaluated = 0;
    std::array<double, 6> virial{};
    for (int t = 0; t < ties; ++t)
    {
        const auto found = row_of.find(atom[t]);
        if (found == row_of.end())
            continue; // another rank owns this atom
        const int row = found->second;
        ++evaluated;
        Vec3 point;
        for (int a = 0; a < nodes.cols(); ++a)
        {
            const int n = nodes(t, a);
            const double w = weights(t, a);
            for (int d = 0; d < 3; ++d)
                point[d] += w * node_x[d][n];
            for (const int d : axis_)
                point[d] += w * node_u[d][n];
        }
        Vec3 gap(x[0][row] - point[0], x[1][row] - point[1], x[2][row] - point[2]);
        frame.box.min_image(gap[0], gap[1], gap[2]);
        energy += 0.5 * stiffness_ * gap.norm_squared();
        if (ctx.forces_requested)
        {
            for (int d = 0; d < 3; ++d)
                f[d][row] -= stiffness_ * gap[d];
        }
        for (int v = 0; v < 6; ++v)
            virial[v] -= stiffness_ * gap[kVoigt[v][0]] * gap[kVoigt[v][1]];
        for (int a = 0; a < nodes.cols(); ++a)
        {
            for (const int d : axis_)
                node_f[d][nodes(t, a)] += weights(t, a) * stiffness_ * gap[d];
        }
    }
    // The driver sums the energy and the stress over the ranks itself.
    frame.meta.get(kEnergy) += energy;
    if (ctx.stress_requested)
    {
        for (int v = 0; v < 6; ++v)
            frame.meta.get(kStress)[v] += virial[v];
    }
    energy_ = energy;
    const std::size_t count = frame.block("nodes").rows();
    double* out = wire_.data();
    for (const int d : axis_)
        out = std::copy_n(node_f[d], count, out);
    out[0] = energy;
    out[1] = evaluated;
    over_ranks(ctx.runtime, std::span(wire_), /*sum=*/true);
    const double* in = wire_.data();
    for (const int d : axis_)
    {
        std::copy_n(in, count, node_f[d]);
        in += count;
    }
    energy_ = in[0];
    if (in[1] != ties)
    {
        throw std::runtime_error("ContinuumTie: the ranks evaluated " + std::to_string(std::lround(in[1])) +
                                 " ties instead of " + std::to_string(ties) + "; an atom was lost or is owned twice");
    }
}

} // namespace ATV::cpu
