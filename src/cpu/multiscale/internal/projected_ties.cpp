/// @file cpu/multiscale/internal/projected_ties.cpp
#include "atomiverse/cpu/multiscale/internal/projected_ties.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "tie_geometry.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

template <typename F, typename T>
auto scalar(F& frame, const ColKey<T>& key)
{
    const auto column = frame.span(key);
    if (column.cols() != 1)
        throw std::invalid_argument(std::string("ProjectedTies: supply one value per row of ") + key.key);
    return column.data();
}

int atom_row(const TagIndex& index, TagInt tag, int count, const TagInt* tags)
{
    const auto found = index.find(tag);
    if (tag < 0 || found == index.end() || found->second < 0 || found->second >= count || tags[found->second] != tag)
        throw std::invalid_argument("ProjectedTies: supply the tied atom and rebuild the tag index");
    return found->second;
}

} // namespace

ProjectedTies::ProjectedTies(const Frame& frame, std::span<const double> mass) : node_count_(mass.size())
{
    cpu::internal::validate_ties(frame);
    if (node_count_ != static_cast<std::size_t>(frame.block("nodes").rows()))
        throw std::invalid_argument("ProjectedTies: supply one mass per node");

    for (int d = 0; d < 3; ++d)
    {
        (void)scalar(frame, fem::Elasticity::kUnknowns[d].load);
        (void)scalar(frame, kNodeVelocity[d]);
        (void)scalar(frame, kNodeTieForce[d]);
    }
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
        (void)scalar(frame, key);
    for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
        (void)scalar(frame, key);

    const auto atom = frame.span(kTieAtom);
    const auto node = frame.span(kTieNodes);
    const auto weight = frame.span(kTieWeights);
    const int ties = frame.block("ties").rows();
    // Sort the two bases independently of the order in which ties were supplied.
    std::vector<int> order(ties);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, {}, [&](int i) { return atom[i]; });
    const auto& index = frame.meta.get(kTagIndex);
    const auto* tags = scalar(frame, kAtom_tag);
    const auto* masses = scalar(frame, kAtom_mass);
    const int count = frame.nlocal();
    for (int i = 0; i < count; ++i)
    {
        if (atom_row(index, tags[i], count, tags) != i)
            throw std::invalid_argument("ProjectedTies: supply unique atom tags and rebuild the tag index");
    }
    for (int t : order)
    {
        if (!tag_.empty() && atom[t] == tag_.back())
            throw std::invalid_argument("ProjectedTies: supply only one tie per atom");
        tag_.push_back(atom[t]);
        atom_mass_.push_back(masses[atom_row(index, atom[t], count, tags)]);
        for (int a = 0; a < node.cols(); ++a)
        {
            if (weight(t, a) != 0)
                node_.push_back(node(t, a));
        }
    }
    std::ranges::sort(node_);
    node_.erase(std::ranges::unique(node_).begin(), node_.end());
    for (int n : node_)
        node_mass_.push_back(mass[n]);

    if (node_.size() > tag_.size())
        throw std::invalid_argument("ProjectedTies: use at least one atom per participating node");
    weights_.resize(tag_.size() * node_.size());
    for (std::size_t i = 0; i < order.size(); ++i)
    {
        const int t = order[i];
        for (int a = 0; a < node.cols(); ++a)
        {
            if (weight(t, a) == 0)
                continue;
            const auto j = std::ranges::lower_bound(node_, node(t, a)) - node_.begin();
            auto& w = weights_[i * node_.size() + j];
            if (w != 0)
                throw std::invalid_argument("ProjectedTies: name each contributing node once per tie");
            w = weight(t, a);
        }
    }
    projection_.emplace(atom_mass_, node_mass_, weights_);
    row_.resize(tag_.size());
    atoms_.resize(tag_.size());
    nodes_.resize(node_.size());
    atom_change_.resize(tag_.size());
    node_change_.resize(node_.size());
    check_positions(frame);
}

GroupProjection& ProjectedTies::resolve_(const Frame& frame)
{
    if (node_count_ != static_cast<std::size_t>(frame.block("nodes").rows()))
        throw std::invalid_argument("ProjectedTies: the number of nodes changed");
    for (const auto& unknown : fem::Elasticity::kUnknowns)
    {
        const auto* held = scalar(frame, unknown.held);
        for (int n : node_)
        {
            if (held[n] != 0)
                throw std::invalid_argument("ProjectedTies: release all three directions of every participating node");
        }
    }

    const auto& index = frame.meta.get(kTagIndex);
    const int count = frame.nlocal();
    if (index.size() != static_cast<std::size_t>(count))
        throw std::invalid_argument("ProjectedTies: supply unique atom tags and rebuild the tag index");
    const auto* tags = scalar(frame, kAtom_tag);
    const auto* mass = scalar(frame, kAtom_mass);
    for (std::size_t i = 0; i < tag_.size(); ++i)
    {
        row_[i] = atom_row(index, tag_[i], count, tags);
        if (mass[row_[i]] != atom_mass_[i])
            throw std::invalid_argument("ProjectedTies: rebuild the projection after changing atom masses");
    }
    if (!projection_)
        throw std::logic_error("ProjectedTies: missing mass projection");
    return *projection_;
}

void ProjectedTies::check_positions(const Frame& frame)
{
    auto& projection = resolve_(frame);
    // Sum differences before removing a periodic translation. A large common
    // offset then cancels before multiplication by the interpolation weights.
    constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
    std::array<const AccReal*, 3> coordinates{};
    double extent = 0;
    for (int d = 0; d < 3; ++d)
    {
        const auto* x = scalar(frame, position[d]);
        const auto* reference = scalar(frame, fem::kNodePosition[d]);
        coordinates[d] = reference;
        const auto* u = scalar(frame, fem::Elasticity::kUnknowns[d].value);
        for (int n : node_)
            extent = std::max(extent, std::abs(reference[n] - reference[node_.front()]));
        for (std::size_t i = 0; i < row_.size(); ++i)
        {
            const double at = x[row_[i]];
            double scale = std::abs(at);
            double gap = 0;
            for (std::size_t j = 0; j < node_.size(); ++j)
            {
                const int n = node_[j];
                const double w = weights_[i * node_.size() + j];
                if (w == 0)
                    continue;
                gap += w * ((at - reference[n]) - u[n]);
                scale = std::max({scale, std::abs(reference[n]), std::abs(u[n])});
            }
            if (!std::isfinite(gap))
                throw std::invalid_argument("ProjectedTies: supply finite atom and node positions");
            atoms_[i][d] = gap;
            atom_change_[i][d] = 32 * std::numeric_limits<StorageReal>::epsilon() * scale;
        }
    }
    // A tie at a single corner has no span of its own. Use the nearest
    // distinct mesh point so that changing length units scales the allowance.
    if (node_.size() == 1)
    {
        for (std::size_t n = 0; n < node_count_; ++n)
        {
            double spacing = 0;
            for (const auto* x : coordinates)
                spacing = std::max(spacing, std::abs(x[n] - x[node_.front()]));
            if (spacing > 0 && (extent == 0 || spacing < extent))
                extent = spacing;
        }
    }
    for (auto& gap : atoms_)
        frame.box.min_image(gap[0], gap[1], gap[2]);

    // Only Hᵀ A gap must vanish. Individual gaps may contain thermal motion.
    std::ranges::fill(nodes_, Vec3::zeros());
    projection.residual(atoms_, nodes_, node_change_);
    for (std::size_t j = 0; j < node_.size(); ++j)
    {
        for (int d = 0; d < 3; ++d)
        {
            // Position tolerance scales with the interface, with a separate
            // allowance for the precision of translated input coordinates.
            double tolerance = 0;
            for (std::size_t i = 0; i < row_.size(); ++i)
            {
                tolerance += atom_mass_[i] * std::abs(weights_[i * node_.size() + j]) *
                             std::max(1e-10 * extent, atom_change_[i][d]);
            }
            if (!(std::abs(node_change_[j][d]) <= tolerance))
            {
                throw std::invalid_argument(
                    "ProjectedTies: atom positions do not match the moving surface in the mean");
            }
        }
    }
}

void ProjectedTies::project_velocities(Frame& frame)
{
    auto& projection = resolve_(frame);
    constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
    std::array<StorageReal*, 3> v{};
    std::array<AccReal*, 3> nodal{};
    for (int d = 0; d < 3; ++d)
    {
        v[d] = scalar(frame, velocity[d]);
        nodal[d] = scalar(frame, kNodeVelocity[d]);
        for (std::size_t i = 0; i < row_.size(); ++i)
            atoms_[i][d] = v[d][row_[i]];
        for (std::size_t j = 0; j < node_.size(); ++j)
            nodes_[j][d] = nodal[d][node_[j]];
    }
    projection.project(atoms_, nodes_, atom_change_, node_change_);
    for (const auto& atom : atoms_)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (std::abs(atom[d]) > std::numeric_limits<StorageReal>::max())
                throw std::overflow_error("ProjectedTies: projected velocity exceeds atom precision");
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        for (std::size_t i = 0; i < row_.size(); ++i)
            v[d][row_[i]] = static_cast<StorageReal>(atoms_[i][d]);
        for (std::size_t j = 0; j < node_.size(); ++j)
            nodal[d][node_[j]] = nodes_[j][d];
    }
}

void ProjectedTies::project_forces(Frame& frame, std::span<const double> elastic_force)
{
    if (elastic_force.size() != 3 * node_count_)
        throw std::invalid_argument("ProjectedTies: supply three elastic forces per node");
    auto& projection = resolve_(frame);
    constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};
    std::array<AccReal*, 3> f{};
    std::array<AccReal*, 3> reaction{};
    for (int d = 0; d < 3; ++d)
    {
        f[d] = scalar(frame, force[d]);
        reaction[d] = scalar(frame, kNodeTieForce[d]);
        const auto* load = scalar(std::as_const(frame), fem::Elasticity::kUnknowns[d].load);
        for (std::size_t i = 0; i < row_.size(); ++i)
            atoms_[i][d] = f[d][row_[i]] / atom_mass_[i];
        for (std::size_t j = 0; j < node_.size(); ++j)
        {
            const int n = node_[j];
            nodes_[j][d] = (elastic_force[3 * static_cast<std::size_t>(n) + d] + load[n]) / node_mass_[j];
        }
    }
    projection.project(atoms_, nodes_, atom_change_, node_change_);
    for (std::size_t i = 0; i < row_.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(f[d][row_[i]] + atom_change_[i][d]))
                throw std::overflow_error("ProjectedTies: nonfinite projected atom force");
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        for (std::size_t i = 0; i < row_.size(); ++i)
            f[d][row_[i]] += atom_change_[i][d];
        std::fill_n(reaction[d], node_count_, 0.);
        for (std::size_t j = 0; j < node_.size(); ++j)
            reaction[d][node_[j]] = node_change_[j][d];
    }
}

} // namespace ATV::cpu::multiscale::internal
