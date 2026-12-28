/// @file cpu/dynamics/fix_smd_cvel.cpp
/// @brief Constant-velocity steering of a group's centre of mass by a spring
///        tethered to a moving point.
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/dynamics/internal/move_origins.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::md {
FixSmdCvel::FixSmdCvel(double K, double velocity,
                       std::array<std::optional<double>, 3> anchor, double r0,
                       std::optional<int> type_id,
                       std::optional<int> group_mask, const std::string& mode)
    : k_(K), velocity_(velocity), r0_(r0), anchor_(anchor), type_(type_id),
      group_mask_(group_mask) {
    if (mode != "cvel")
        throw std::invalid_argument("FixSMD: use mode='cvel'");
    if (group_mask && (type_id || *group_mask <= 0))
        throw std::invalid_argument(
            "FixSMD: use a positive group_mask without type_id");
    if (!std::isfinite(K) || K <= 0 || !std::isfinite(velocity)
        || !std::isfinite(r0) || r0 < 0)
        throw std::invalid_argument(
            "FixSmdCvel: use finite K > 0, velocity and r0 >= 0");
    if (!anchor[0] && !anchor[1] && !anchor[2])
        throw std::invalid_argument("FixSmdCvel: enable at least one axis");
    for (auto a : anchor)
        if (a && !std::isfinite(*a))
            throw std::invalid_argument(
                "FixSmdCvel: use finite anchor coordinates");
}

void FixSmdCvel::set_timestep(double dt) {
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument(
            "FixSmdCvel: use a positive finite timestep");
    if (owner_ && dt != dt_)
        throw std::runtime_error("FixSmdCvel: cannot change the live timestep");
    dt_ = dt;
}

void FixSmdCvel::build(const BuildContext& ctx) {
    if (owner_)
        throw std::runtime_error(
            "FixSmdCvel: use a separate tether per live driver");
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::runtime_error("FixSmdCvel: use single-rank Verlet");
    if (!dt_)
        throw std::invalid_argument("FixSmdCvel: supply a Verlet integrator");
    auto& f = ctx.frame;
    if (type_ && !f.has("atoms", "type"))
        throw std::invalid_argument("FixSmdCvel: supply atoms.type_id");
    if (group_mask_ && !f.has("atoms", "group_mask"))
        throw std::invalid_argument("FixSMD: supply atoms.group_mask");
    const auto mass = f.span(kAtom_mass);
    double total = 0;
    tags_.clear();
    rows_.clear();
    const int n = owned_count(ctx);
    const auto add_mass = [&](int i) {
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument(
                "FixSmdCvel: supply finite positive masses");
        total += mass[i];
    };
    if (requires_tag_index()) {
        const auto values =
            group_mask_ ? f.span(kAtomGroupMask) : f.span(kAtom_type);
        const auto tags = std::as_const(f).span(kAtom_tag);
        const auto& index = f.meta.get(kTagIndex);
        for (int i = 0; i < n; ++i) {
            if (group_mask_ && values[i] < 0)
                throw std::invalid_argument(
                    "FixSMD: supply nonnegative atoms.group_mask");
            if (group_mask_ ? !(values[i] & *group_mask_) : values[i] != *type_)
                continue;
            const auto it = index.find(tags[i]);
            if (it == index.end() || it->second != i)
                throw std::invalid_argument(
                    "FixSmdCvel: supply unique atom tags");
            tags_.push_back(tags[i]);
            rows_.push_back(i);
            add_mass(i);
        }
    } else {
        for (int i = 0; i < n; ++i)
            add_mass(i);
    }
    if (!std::isfinite(total) || total <= 0)
        throw std::invalid_argument(
            "FixSmdCvel: select a nonempty group with finite mass");
    inv_mass_ = 1 / total;
    revision_ = f.row_revision();
    last_step_.reset();
    accumulated_work_ = 0;
    owner_ = &ctx.runtime;
}

void FixSmdCvel::destroy(const DestroyContext& ctx) {
    if (owner_ == &ctx.runtime) {
        owner_ = nullptr;
        dt_ = 0;
    }
}

void FixSmdCvel::evaluate(const LaunchContext& ctx, BigInt step) {
    auto& f = ctx.frame;
    const bool selected = !rows_.empty();
    const int n = selected ? static_cast<int>(rows_.size()) : owned_count(ctx);
    if (selected && revision_ != f.row_revision()) {
        const ResolveView view(ctx);
        const auto tags = std::as_const(f).span(kAtom_tag);
        for (int a = 0; a < n; ++a) {
            int i = view.resolve(tags_[a]);
            if (i < 0 || i >= view.n_local() || tags[i] != tags_[a])
                throw std::runtime_error("FixSmdCvel: missing tethered atom");
            rows_[a] = i;
        }
        revision_ = f.row_revision();
    }
    const auto mass = f.span(kAtom_mass);
    const auto image = std::as_const(f).span(kAtom_image);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    double sx = 0, sy = 0, sz = 0;
    [[maybe_unused]] const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) reduction(+ : sx, sy, sz)            \
    num_threads(team) if (team > 1)
    for (int a = 0; a < n; ++a) {
        const int i = selected ? rows_[a] : a;
        const auto offset = internal::image_offset(f.box, image, i);
        sx += mass[i] * (x[i] + offset[0]);
        sy += mass[i] * (y[i] + offset[1]);
        sz += mass[i] * (z[i] + offset[2]);
    }
    com_ = {sx * inv_mass_, sy * inv_mass_, sz * inv_mass_};
    std::array<double, 3> d;
    double full = 0, projected = 0;
    for (int j = 0; j < 3; ++j) {
        const double delta = com_[j] - anchor_[j].value_or(0);
        full += delta * delta;
        d[j] = anchor_[j] ? delta : 0;
        projected += d[j] * d[j];
    }
    distance_ = std::sqrt(full);
    const double r = std::sqrt(projected);
    constexpr double guard = 0.001;
    if (!last_step_) {
        next_target_ = r;
        for (int j = 0; j < 3; ++j)
            direction_[j] = r > guard ? -d[j] / r : 1;
    }
    // Setup at index s and the preceding drift at index s-1 share one target.
    const bool advance = last_step_ != step;
    if (advance)
        current_target_ = next_target_;
    const double extension = r - r0_ - current_target_;
    last_energy_ = 0.5 * k_ * extension * extension;
    f.meta.get(kEnergy) += last_energy_;
    const double scale = r > guard ? -k_ * extension / r : 0;
    projected_force_ = 0;
    for (int j = 0; j < 3; ++j) {
        force_[j] = scale * d[j];
        projected_force_ += force_[j] * direction_[j];
    }
    if (advance) {
        accumulated_work_ -= projected_force_ * velocity_ * dt_;
        next_target_ = current_target_ + velocity_ * dt_;
        last_step_ = step;
    }
    if (ctx.stress_requested) {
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
    const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
               fz = f.span(kAtom_fz);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int a = 0; a < n; ++a) {
        const int i = selected ? rows_[a] : a;
        const double fraction = mass[i] * inv_mass_;
        fx[i] += fraction * force_[0];
        fy[i] += fraction * force_[1];
        fz[i] += fraction * force_[2];
    }
}
} // namespace ATV::cpu::md
