/// @file cpu/multiscale/internal/projected_slab.cpp
#include "atomiverse/cpu/multiscale/internal/projected_slab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
using ATV::md::Phase;
constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};

template <typename F, typename T>
auto scalar(F& frame, const ColKey<T>& key)
{
    const auto column = frame.span(key);
    if (column.cols() != 1)
        throw std::invalid_argument(std::string("ProjectedSlab: supply one value per row of ") + key.key);
    return column.data();
}

bool finite(const Vec3& v) { return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()); }
} // namespace

ProjectedSlab::ProjectedSlab(std::span<const double> alpha, int ny, int nz, double blend, double longitudinal,
                             double transverse, std::span<const double> midpoint, MidpointRule rule)
    : projection_(alpha, ny, nz), weights_(axial_weights(alpha)), ny_(ny), nz_(nz), plane_(ny * nz), face_(plane_ / 4),
      blend_(blend), longitudinal_(longitudinal), transverse_(transverse), rule_(rule),
      midpoint_(midpoint.begin(), midpoint.end()), row_(std::size_t{17} * plane_), atoms_(row_.size()),
      atom_change_(row_.size()), node_change_(std::size_t{9} * face_), reaction_(row_.size()), old_atoms_(row_.size()),
      old_nodes_(node_change_.size())
{
    if (rule != MidpointRule::Product && rule != MidpointRule::Cross)
        throw std::invalid_argument("ProjectedSlab: unknown midpoint rule");
    if (rule == MidpointRule::Cross && midpoint.empty())
        throw std::invalid_argument("ProjectedSlab: supply weights for cross interpolation");
}

std::vector<DefaultBinding> ProjectedSlab::default_bindings() const
{
    return {make_binding(Phase::initial_integrate, 10), make_binding(Phase::pre_force), make_binding(Phase::post_force),
            make_binding(Phase::final_integrate, 10)};
}

bool ProjectedSlab::supports_input_changes(InputChange changes) const
{
    return Bias::supports_input_changes(changes) && !has_input_change(changes, InputChange::Cell);
}

void ProjectedSlab::set_timestep(double timestep)
{
    if (!(timestep > 0) || !std::isfinite(timestep))
        throw std::invalid_argument("ProjectedSlab: use a finite positive timestep");
    dt_ = timestep;
}

std::span<const double> ProjectedSlab::masses() const { return solid_ ? solid_->masses() : std::span<const double>{}; }

void ProjectedSlab::build(const BuildContext& ctx)
{
    if (ctx.runtime.units.style != units::Style::lj || ctx.runtime.md.respa || !(dt_ > 0))
        throw std::invalid_argument("ProjectedSlab: use reduced units and ordinary velocity Verlet");
    const Frame& frame = ctx.frame;
    if (!frame.blocks.contains("nodes") || !frame.blocks.contains("ties"))
        throw std::invalid_argument("ProjectedSlab: supply nodes and overlap atom tags");
    const int count = frame.block("nodes").rows();
    if (count % face_ || count < 10 * face_ || count > 137 * face_)
        throw std::invalid_argument("ProjectedSlab: supply nine overlap planes and 1 to 128 further node planes");
    // The right half cell of the last overlap plane belongs entirely to the solid.
    std::vector<double> beta(count / face_ - 1, 1.);
    std::ranges::copy(weights_.solid_fraction, beta.begin());
    SlabElasticity solid(beta, ny_ / 2, nz_ / 2, blend_, longitudinal_, transverse_);
    std::optional<MidpointCorrection> correction;
    if (!midpoint_.empty())
        correction.emplace(beta, ny_ / 2, nz_ / 2, midpoint_, rule_);

    nodes_.resize(count);
    trial_.resize(count);
    if (correction)
        extra_.resize(count);
    check_inputs_(frame);
    // A rejected replacement must not pair new masses with the old acceleration.
    acceleration_.assign(count, Vec3{});
    solid_.emplace(std::move(solid));
    correction_ = std::move(correction);
    initial_velocity_ = true;
    std::ranges::fill(reaction_, Vec3{});
    evaluations_ = 0;
    energy_ = 0;
}

void ProjectedSlab::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    check_inputs_(ctx.frame);
    initial_velocity_ |= has_input_change(changes, InputChange::Velocity);
}

void ProjectedSlab::resolve_(const Frame& frame)
{
    const int count = frame.nlocal();
    const auto& index = frame.meta.get(kTagIndex);
    if (index.size() != static_cast<std::size_t>(count) || frame.block("ties").rows() != 17 * plane_ ||
        frame.block("nodes").rows() != static_cast<int>(nodes_.size()))
        throw std::invalid_argument("ProjectedSlab: supply a complete lattice and rebuild the tag index");
    const auto* site = scalar(frame, kTieAtom);
    const auto* tags = scalar(frame, kAtom_tag);
    const auto* mass = scalar(frame, kAtom_mass);
    for (std::size_t i = 0; i < row_.size(); ++i)
    {
        const auto found = index.find(site[i]);
        if (site[i] < 0 || found == index.end() || found->second < 0 || found->second >= count ||
            tags[found->second] != site[i])
            throw std::invalid_argument("ProjectedSlab: supply each overlap atom and rebuild the tag index");
        row_[i] = found->second;
        if (mass[row_[i]] != weights_.atom_mass[i / plane_])
            throw std::invalid_argument("ProjectedSlab: assign the partitioned atom masses in lattice order");
    }
}

void ProjectedSlab::check_inputs_(const Frame& frame)
{
    if (!frame.box.is_orthorhombic() || frame.box.periodic() != std::array{false, true, true} ||
        frame.box.length(1) != ny_ || frame.box.length(2) != nz_)
        throw std::invalid_argument("ProjectedSlab: use the fixed transverse lattice periods and an open x axis");
    if (!frame.has("ties", "atom") || frame.block("ties").columns().size() != 1)
        throw std::invalid_argument("ProjectedSlab: supply just the atom tag at each overlap site");
    resolve_(frame);
    const auto& index = frame.meta.get(kTagIndex);
    const auto* tag = scalar(frame, kAtom_tag);
    const auto* mass = scalar(frame, kAtom_mass);
    const int count = frame.nlocal();
    for (int i = 0; i < count; ++i)
    {
        const auto found = index.find(tag[i]);
        if (tag[i] < 0 || found == index.end() || found->second != i || !std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument("ProjectedSlab: supply unique indexed atoms with finite positive masses");
    }
    std::vector<unsigned char> seen(count);
    for (int row : row_)
    {
        if (seen[row]++)
            throw std::invalid_argument("ProjectedSlab: assign a distinct atom to each overlap site");
    }

    for (int d = 0; d < 3; ++d)
    {
        const auto* x = scalar(frame, position[d]);
        const auto* v = scalar(frame, velocity[d]);
        (void)scalar(frame, force[d]);
        for (int i = 0; i < count; ++i)
        {
            if (!std::isfinite(x[i]) || !std::isfinite(v[i]))
                throw std::invalid_argument("ProjectedSlab: supply finite atom positions and velocities");
        }
        const auto& unknown = fem::Elasticity::kUnknowns[d];
        const auto* u = scalar(frame, unknown.value);
        const auto* load = scalar(frame, unknown.load);
        const auto* held = scalar(frame, unknown.held);
        const auto* speed = scalar(frame, kNodeVelocity[d]);
        (void)scalar(frame, kNodeTieForce[d]);
        const auto* ref = scalar(frame, fem::kNodePosition[d]);
        for (int i = 0; i < static_cast<int>(nodes_.size()); ++i)
        {
            const int offset = d == 0 ? i / face_ : d == 1 ? (i % face_) / (nz_ / 2) : i % (nz_ / 2);
            if (!std::isfinite(ref[i]) || std::abs((ref[i] - ref[0]) - 2 * offset) > 1e-10)
                throw std::invalid_argument("ProjectedSlab: supply reference nodes at spacing two, z fastest");
            if (held[i] || load[i] != 0 || !std::isfinite(u[i]) || !std::isfinite(speed[i]))
            {
                throw std::invalid_argument(
                    "ProjectedSlab: use free unloaded nodes and finite displacements and velocities");
            }
            nodes_[i][d] = u[i];
        }
    }
    check_gap_(frame);
}

void ProjectedSlab::check_gap_(const Frame& frame)
{
    // Interpolate displacement, never the absolute coordinates across a seam.
    // Removing the moving site before wrapping preserves common translations.
    std::array<const StorageReal*, 3> x{};
    Vec3 origin{};
    for (int d = 0; d < 3; ++d)
    {
        x[d] = scalar(frame, position[d]);
        origin[d] = scalar(frame, fem::kNodePosition[d])[0];
    }
    for (int i = 0; i < 17 * plane_; ++i)
    {
        const int a = i / plane_;
        const int b = i / nz_ % ny_;
        const int c = i % nz_;
        const std::array site{a, b, c};
        const int corners = (1 + a % 2) * (1 + b % 2) * (1 + c % 2);
        for (int d = 0; d < 3; ++d)
        {
            // A shift can dwarf both the lattice spacing and the period.
            // Reduce each weighted term before rounding the final gap.
            const auto reduce = [&](double v) { return d == 0 ? v : std::remainder(v, frame.box.length(d)); };
            CompensatedSum gap;
            gap.add(reduce(x[d][row_[i]]));
            gap.add(-reduce(origin[d]));
            gap.add(-site[d]);
            for (int l = a / 2; l <= (a + 1) / 2; ++l)
            {
                for (int j = b / 2; j <= (b + 1) / 2; ++j)
                {
                    for (int k = c / 2; k <= (c + 1) / 2; ++k)
                    {
                        const int n = l * face_ + (j % (ny_ / 2)) * (nz_ / 2) + k % (nz_ / 2);
                        gap.add(-reduce(nodes_[n][d] / corners));
                    }
                }
            }
            atoms_[i][d] = reduce(gap.value());
            if (!(std::abs(atoms_[i][d]) < .5))
                throw std::invalid_argument("ProjectedSlab: keep each atom within its moving lattice site");
        }
    }
    // Test H^T D gap, normalized by the local row sum of H^T D.
    std::ranges::fill(nodes_, Vec3{});
    projection_.residual(atoms_, std::span(nodes_).first(node_change_.size()), node_change_);
    for (int j = 0; j < 9; ++j)
    {
        double weight = 0;
        for (int i = 0; i < 17; ++i)
            weight += 4 * weights_.test_weight[i] * weights_.interpolation[i * 9 + j];
        for (int k = 0; k < face_; ++k)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (std::abs(node_change_[j * face_ + k][d]) > 1e-10 * weight)
                    throw std::invalid_argument("ProjectedSlab: match the mean displacements in the overlap");
            }
        }
    }
}

void ProjectedSlab::project_velocity_(Frame& frame)
{
    resolve_(frame);
    std::array<StorageReal*, 3> v{};
    std::array<AccReal*, 3> speed{};
    const auto front = std::span(nodes_).first(node_change_.size());
    for (int d = 0; d < 3; ++d)
    {
        v[d] = scalar(frame, velocity[d]);
        speed[d] = scalar(frame, kNodeVelocity[d]);
        for (std::size_t i = 0; i < row_.size(); ++i)
            atoms_[i][d] = v[d][row_[i]];
        for (std::size_t i = 0; i < front.size(); ++i)
            front[i][d] = speed[d][i];
    }
    projection_.project(atoms_, front, atom_change_, node_change_);
    for (const auto& atom : atoms_)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (std::abs(atom[d]) > std::numeric_limits<StorageReal>::max())
                throw std::overflow_error("ProjectedSlab: projected velocity exceeds atom precision");
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        for (std::size_t i = 0; i < row_.size(); ++i)
            old_atoms_[i][d] = std::exchange(v[d][row_[i]], static_cast<StorageReal>(atoms_[i][d]));
        for (std::size_t i = 0; i < front.size(); ++i)
            old_nodes_[i][d] = std::exchange(speed[d][i], front[i][d]);
    }
}

void ProjectedSlab::restore_velocity_(Frame& frame) const
{
    for (int d = 0; d < 3; ++d)
    {
        auto* v = scalar(frame, velocity[d]);
        auto* speed = scalar(frame, kNodeVelocity[d]);
        for (std::size_t i = 0; i < row_.size(); ++i)
            v[row_[i]] = static_cast<StorageReal>(old_atoms_[i][d]);
        for (std::size_t i = 0; i < old_nodes_.size(); ++i)
            speed[i] = old_nodes_[i][d];
    }
}

void ProjectedSlab::assemble_(Frame& frame)
{
    resolve_(frame);
    std::array<AccReal*, 3> f{};
    std::array<AccReal*, 3> tied{};
    for (int d = 0; d < 3; ++d)
    {
        f[d] = scalar(frame, force[d]);
        // The next kick also reads forces outside the overlap.
        const int count = frame.nlocal();
        for (int i = 0; i < count; ++i)
        {
            if (!std::isfinite(f[d][i]))
                throw std::invalid_argument("ProjectedSlab: supply finite atom forces");
        }
        tied[d] = scalar(frame, kNodeTieForce[d]);
        const auto* u = scalar(std::as_const(frame), fem::Elasticity::kUnknowns[d].value);
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            nodes_[i][d] = u[i];
        for (std::size_t i = 0; i < row_.size(); ++i)
            atoms_[i][d] = f[d][row_[i]] / weights_.atom_mass[i / plane_];
    }

    if (!solid_)
        throw std::logic_error("ProjectedSlab: missing elastic solid");
    double energy = solid_->evaluate(nodes_, trial_);
    if (correction_)
        energy += correction_->evaluate(nodes_, extra_);
    const auto mass = masses();
    for (std::size_t i = 0; i < trial_.size(); ++i)
    {
        if (correction_)
            trial_[i] = trial_[i] + extra_[i];
        trial_[i] = trial_[i] / mass[i];
        if (!finite(trial_[i]))
            throw std::overflow_error("ProjectedSlab: nonfinite nodal acceleration");
    }

    // M times the correction is a reaction force. Publish it on each
    // side but use the already corrected acceleration to kick the solid.
    projection_.project(atoms_, std::span(trial_).first(node_change_.size()), atom_change_, node_change_);
    auto& total = frame.meta.get(kEnergy);
    const double sum = total + energy;
    if (!std::isfinite(sum))
        throw std::overflow_error("ProjectedSlab: nonfinite total energy");
    for (std::size_t i = 0; i < row_.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(f[d][row_[i]] + atom_change_[i][d]))
                throw std::overflow_error("ProjectedSlab: nonfinite projected atom force");
        }
    }

    for (int d = 0; d < 3; ++d)
    {
        for (std::size_t i = 0; i < row_.size(); ++i)
            f[d][row_[i]] += atom_change_[i][d];
        for (std::size_t i = 0; i < node_change_.size(); ++i)
            tied[d][i] = node_change_[i][d];
        std::fill(tied[d] + node_change_.size(), tied[d] + nodes_.size(), 0.);
    }
    total = sum;
    energy_ = energy;
    acceleration_.swap(trial_);
    reaction_.swap(atom_change_);
    ++evaluations_;
}

void ProjectedSlab::advance_(Frame& frame, bool drift)
{
    std::array<AccReal*, 3> v{};
    std::array<AccReal*, 3> u{};
    for (int d = 0; d < 3; ++d)
    {
        v[d] = scalar(frame, kNodeVelocity[d]);
        u[d] = scalar(frame, fem::Elasticity::kUnknowns[d].value);
        for (std::size_t i = 0; i < nodes_.size(); ++i)
        {
            trial_[i][d] = v[d][i] + acceleration_[i][d] * (.5 * dt_);
            if (drift)
                nodes_[i][d] = u[d][i] + trial_[i][d] * dt_;
            if (!std::isfinite(trial_[i][d]) || (drift && !std::isfinite(nodes_[i][d])))
                throw std::overflow_error("ProjectedSlab: nonfinite nodal update");
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        for (std::size_t i = 0; i < nodes_.size(); ++i)
        {
            v[d][i] = trial_[i][d];
            if (drift)
                u[d][i] = nodes_[i][d];
        }
    }
}

void ProjectedSlab::initialize_forces(const LaunchContext& ctx)
{
    if (ctx.at(Phase::pre_force) && initial_velocity_)
    {
        project_velocity_(ctx.frame);
    }
    else if (ctx.at(Phase::post_force))
    {
        // The force evaluator must see the projected initial velocities.
        // Undo that projection if the initial force assembly rejects its input.
        try
        {
            assemble_(ctx.frame);
        }
        catch (...)
        {
            if (initial_velocity_)
                restore_velocity_(ctx.frame);
            throw;
        }
        initial_velocity_ = false;
    }
}

void ProjectedSlab::launch(const LaunchContext& ctx)
{
    if (ctx.at(Phase::initial_integrate))
    {
        advance_(ctx.frame, true);
    }
    else if (ctx.at(Phase::post_force))
    {
        assemble_(ctx.frame);
    }
    else if (ctx.at(Phase::final_integrate))
    {
        advance_(ctx.frame, false);
    }
}

} // namespace ATV::cpu::multiscale::internal
