/// @file cpu/dynamics/fix_smd_cvel.cpp
/// @brief Constant-velocity steering of one or two unwrapped centers of mass.
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{
FixSmdCvel::FixSmdCvel(double K, double velocity, std::array<std::optional<double>, 3> anchor, double r0,
                       std::optional<int> type_id, std::optional<int> group_mask, const std::string& mode)
    : k_(K), velocity_(velocity), r0_(r0), endpoint_(anchor), type_(type_id), group_mask_(group_mask)
{
    validate(mode);
    if (!anchor[0] && !anchor[1] && !anchor[2])
        throw std::invalid_argument("FixSmdCvel: enable at least one axis");
    for (auto a : anchor)
    {
        if (a && !std::isfinite(*a))
            throw std::invalid_argument("FixSmdCvel: use finite anchor coordinates");
    }
}

FixSmdCvel::FixSmdCvel(double K, double velocity, int group_mask, int couple_mask, Direction direction, double r0,
                       const std::string& mode)
    : k_(K), velocity_(velocity), r0_(r0), endpoint_(Couple{couple_mask, direction}), group_mask_(group_mask)
{
    validate(mode);
    if (couple_mask <= 0)
        throw std::invalid_argument("FixSMD: use a positive couple_mask");
    bool enabled = false;
    for (const auto& axis : direction)
    {
        if (const auto* value = std::get_if<double>(&axis))
        {
            if (!std::isfinite(*value))
                throw std::invalid_argument("FixSMD: use finite direction components");
            enabled = true;
        }
        else if (std::get<Axis>(axis) == Axis::automatic)
        {
            enabled = true;
        }
        else if (std::get<Axis>(axis) != Axis::disabled)
        {
            throw std::invalid_argument("FixSMD: invalid direction axis");
        }
    }
    if (!enabled)
        throw std::invalid_argument("FixSMD: enable at least one axis");
}

void FixSmdCvel::validate(const std::string& mode) const
{
    if (mode != "cvel")
        throw std::invalid_argument("FixSMD: use mode='cvel'");
    if (group_mask_ && (type_ || *group_mask_ <= 0))
        throw std::invalid_argument("FixSMD: use a positive group_mask without type_id");
    if (!std::isfinite(k_) || k_ <= 0 || !std::isfinite(velocity_) || !std::isfinite(r0_) || r0_ < 0)
        throw std::invalid_argument("FixSmdCvel: use finite K > 0, velocity and r0 >= 0");
}

void FixSmdCvel::set_timestep(double dt)
{
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("FixSmdCvel: use a positive finite timestep");
    if (owner_ && dt != dt_)
        throw std::runtime_error("FixSmdCvel: cannot change the live timestep");
    dt_ = dt;
}

namespace
{
double inverse_mass(double total)
{
    if (!std::isfinite(total) || total <= 0)
        throw std::invalid_argument("FixSmdCvel: select nonempty groups with finite mass");
    return 1 / total;
}
} // namespace

void FixSmdCvel::build(const BuildContext& ctx)
{
    if (owner_)
        throw std::runtime_error("FixSmdCvel: use a separate spring per live driver");
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::runtime_error("FixSmdCvel: use single-rank Verlet");
    if (dt_ == 0.0)
        throw std::invalid_argument("FixSmdCvel: supply a Verlet integrator");
    auto& f = ctx.frame;
    if (type_ && !f.has("atoms", "type"))
        throw std::invalid_argument("FixSmdCvel: supply atoms.type_id");
    if (group_mask_)
    {
        const auto& columns = f.block(kAtomGroupMask.block).columns();
        const auto it = columns.find(kAtomGroupMask.key);
        if (it == columns.end() || it->second.dtype() != kAtomGroupMask.dtype || !(it->second.flags() & kColMigrate) ||
            f.span(kAtomGroupMask).cols() != 1)
            throw std::invalid_argument("FixSMD: supply atoms.group_mask as one integer per atom with kColMigrate");
    }
    const auto* couple = std::get_if<Couple>(&endpoint_);
    const auto mass = f.span(kAtom_mass);
    const auto checked_mass = [&](int i) {
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument("FixSmdCvel: supply finite positive masses");
        return mass[i];
    };
    first_ = {};
    second_ = {};
    double total_a = 0;
    double total_b = 0;
    const int n = owned_count(ctx);
    if (requires_tag_index())
    {
        const auto values = group_mask_ ? f.span(kAtomGroupMask) : f.span(kAtom_type);
        const auto tags = std::as_const(f).span(kAtom_tag);
        const auto& index = f.meta.get(kTagIndex);
        for (int i = 0; i < n; ++i)
        {
            if (group_mask_ && values[i] < 0)
                throw std::invalid_argument("FixSMD: supply nonnegative atoms.group_mask");
            const bool a = group_mask_ ? (values[i] & *group_mask_) != 0 : values[i] == type_;
            const bool b = couple != nullptr && (values[i] & couple->mask) != 0;
            if (a && b)
                throw std::invalid_argument("FixSMD: select disjoint groups");
            if (!a && !b)
                continue;
            const auto it = index.find(tags[i]);
            if (it == index.end() || it->second != i)
                throw std::invalid_argument("FixSmdCvel: supply unique atom tags");
            auto& group = a ? first_ : second_;
            group.tags.push_back(tags[i]);
            group.rows.push_back(i);
            (a ? total_a : total_b) += checked_mass(i);
        }
    }
    else
    {
        for (int i = 0; i < n; ++i)
            total_a += checked_mass(i);
    }
    first_.inv_mass = inverse_mass(total_a);
    if (couple)
        second_.inv_mass = inverse_mass(total_b);
    direction_.fill(1);
    com2_.reset();
    revision_ = f.row_revision();
    last_step_.reset();
    accumulated_work_ = 0;
    owner_ = &ctx.runtime;
}

void FixSmdCvel::destroy(const DestroyContext& ctx)
{
    if (owner_ == &ctx.runtime)
    {
        owner_ = nullptr;
        dt_ = 0;
    }
}

void FixSmdCvel::evaluate(const LaunchContext& ctx, BigInt step)
{
    auto& f = ctx.frame;
    if (requires_tag_index() && revision_ != f.row_revision())
    {
        const ResolveView view(ctx);
        const auto tags = std::as_const(f).span(kAtom_tag);
        for (auto* group : {&first_, &second_})
        {
            for (std::size_t a = 0; a < group->tags.size(); ++a)
            {
                const auto tag = group->tags[a];
                const int i = view.resolve(tag);
                if (i < 0 || i >= view.n_local() || tags[i] != tag)
                    throw std::runtime_error("FixSmdCvel: missing steered atom");
                group->rows[a] = i;
            }
        }
        revision_ = f.row_revision();
    }
    const auto center = [&](const Group& group) {
        const bool selected = !group.rows.empty();
        const int n = selected ? static_cast<int>(group.rows.size()) : owned_count(ctx);
        const StorageReal* mass = f.span(kAtom_mass);
        const ImageInt* image = std::as_const(f).span(kAtom_image);
        const StorageReal* x = f.span(kAtom_x);
        const StorageReal* y = f.span(kAtom_y);
        const StorageReal* z = f.span(kAtom_z);
        double sx = 0;
        double sy = 0;
        double sz = 0;
        [[maybe_unused]] const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) reduction(+ : sx, sy, sz) num_threads(team) if (team > 1)
        for (int a = 0; a < n; ++a)
        {
            const int i = selected ? group.rows[a] : a;
            const auto offset = cpu::internal::image_offset(f.box, image, i);
            sx += mass[i] * (x[i] + offset[0]);
            sy += mass[i] * (y[i] + offset[1]);
            sz += mass[i] * (z[i] + offset[2]);
        }
        return std::array<double, 3>{sx * group.inv_mass, sy * group.inv_mass, sz * group.inv_mass};
    };
    const auto* couple = std::get_if<Couple>(&endpoint_);
    const bool advance = last_step_ != step;
    com_ = center(first_);
    if (couple)
    {
        couple_force(couple->axes, center(second_), advance);
    }
    else
    {
        tether_force(std::get<Anchor>(endpoint_), advance);
    }
    f.meta.get(kEnergy) += last_energy_;
    if (advance)
    {
        next_target_ = current_target_ + velocity_ * dt_;
        last_step_ = step;
    }
    if (!couple && ctx.stress_requested)
    {
        // The virial is F_a x_b, summed here using the mass fractions.
        auto& w = f.meta.get(kStress);
        for (int j = 0; j < 3; ++j)
            w[j] += force_[j] * com_[j];
        w[3] += force_[0] * com_[1];
        w[4] += force_[0] * com_[2];
        w[5] += force_[1] * com_[2];
    }
    if (!ctx.forces_requested)
        return;
    const StorageReal* mass = f.span(kAtom_mass);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);
    const auto scatter = [&](const Group& group, double sign) {
        const bool selected = !group.rows.empty();
        const int n = selected ? static_cast<int>(group.rows.size()) : owned_count(ctx);
        const double scale = sign * group.inv_mass;
        const double ax = scale * force_[0];
        const double ay = scale * force_[1];
        const double az = scale * force_[2];
        [[maybe_unused]] const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int a = 0; a < n; ++a)
        {
            const int i = selected ? group.rows[a] : a;
            fx[i] += mass[i] * ax;
            fy[i] += mass[i] * ay;
            fz[i] += mass[i] * az;
        }
    };
    scatter(first_, 1);
    if (couple)
        scatter(second_, -1);
}

void FixSmdCvel::tether_force(const Anchor& anchor, bool advance)
{
    std::array<double, 3> d{};
    double full = 0;
    double projected = 0;
    for (int j = 0; j < 3; ++j)
    {
        const double delta = com_[j] - anchor[j].value_or(0);
        full += delta * delta;
        d[j] = anchor[j] ? delta : 0;
        projected += d[j] * d[j];
    }
    distance_ = std::sqrt(full);
    const double r = std::sqrt(projected);
    constexpr double guard = 0.001;
    if (!last_step_)
    {
        next_target_ = r;
        for (int j = 0; j < 3; ++j)
            direction_[j] = r > guard ? -d[j] / r : 1;
    }
    // Setup at index s and the preceding drift at index s-1 share one target.
    if (advance)
        current_target_ = next_target_;
    const double extension = r - r0_ - current_target_;
    last_energy_ = 0.5 * k_ * extension * extension;
    const double scale = r > guard ? -k_ * extension / r : 0;
    projected_force_ = 0;
    for (int j = 0; j < 3; ++j)
    {
        force_[j] = scale * d[j];
        projected_force_ += force_[j] * direction_[j];
    }
    if (advance)
        accumulated_work_ -= projected_force_ * velocity_ * dt_;
}

void FixSmdCvel::couple_force(const Direction& axes, const std::array<double, 3>& second_center, bool advance)
{
    using Vector = std::array<double, 3>;
    constexpr double guard = 0.001;
    const auto norm = [](const Vector& x) { return std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0)); };
    com2_ = second_center;
    Vector delta{};
    Vector seed{};
    for (int j = 0; j < 3; ++j)
    {
        delta[j] = second_center[j] - com_[j];
        if (const auto* value = std::get_if<double>(&axes[j]))
        {
            seed[j] = *value;
        }
        else if (std::get<Axis>(axes[j]) == Axis::automatic)
        {
            seed[j] = delta[j];
        }
    }
    distance_ = norm(delta);
    if (!last_step_)
    {
        next_target_ = norm(seed);
        if (next_target_ > guard)
        {
            for (int j = 0; j < 3; ++j)
                direction_[j] = seed[j] / next_target_;
        }
    }
    // Repeated force requests at one step must start from the same incoming direction.
    if (advance)
    {
        current_target_ = next_target_;
        incoming_ = direction_;
    }
    for (int j = 0; j < 3; ++j)
    {
        if (std::holds_alternative<double>(axes[j]))
            seed[j] = current_target_ * incoming_[j];
    }
    const double length = norm(seed);
    Vector residual{};
    for (int j = 0; j < 3; ++j)
    {
        direction_[j] = length > guard ? seed[j] / length : incoming_[j];
        const auto* choice = std::get_if<Axis>(&axes[j]);
        if (!choice || *choice != Axis::disabled)
            residual[j] = delta[j] - current_target_ * direction_[j];
    }
    // At frozen R and n, U = K (|P(delta - R n)| - r0)^2 / 2 and F_A = dU/d(delta).
    const double radius = norm(residual);
    const double extension = radius - r0_;
    last_energy_ = 0.5 * k_ * extension * extension;
    const double scale = radius > guard ? k_ * extension / radius : 0;
    for (int j = 0; j < 3; ++j)
        force_[j] = scale * residual[j];
    projected_force_ = std::inner_product(force_.begin(), force_.end(), direction_.begin(), 0.0);
    if (advance)
        accumulated_work_ += projected_force_ * std::abs(velocity_) * dt_;
}
} // namespace ATV::cpu::md
