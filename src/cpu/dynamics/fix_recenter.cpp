#include "atomiverse/cpu/dynamics/fix_recenter.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{
FixRecenter::FixRecenter(Target target, std::optional<int> group_mask, std::optional<int> shift_mask)
    : target_(target), group_mask_(group_mask), shift_mask_(shift_mask == group_mask ? std::nullopt : shift_mask)
{
    if (group_mask.value_or(1) <= 0 || shift_mask.value_or(1) <= 0)
        throw std::invalid_argument("FixRecenter: use positive group_mask and shift_mask bits");
    for (const auto& axis : target_)
    {
        if (const auto* value = std::get_if<double>(&axis); value && !std::isfinite(*value))
            throw std::invalid_argument("FixRecenter: use finite target coordinates");
    }
}

void FixRecenter::build(const BuildContext& ctx)
{
    if (owner_)
        throw std::runtime_error("FixRecenter: use a separate component per live driver");
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::runtime_error("FixRecenter: use single-rank Verlet");
    const auto& frame = ctx.frame;
    if (!frame.has("atoms", "mass") || frame.block("atoms").unset("mass"))
        throw std::invalid_argument("FixRecenter: supply atoms.mass in run units");
    const int n = owned_count(ctx);
    const auto mass = frame.span(kAtom_mass);
    double total = 0;
    const auto add_mass = [&](int i) {
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument("FixRecenter: supply finite positive masses");
        total += mass[i];
    };
    if (requires_tag_index())
    {
        if (!frame.has("atoms", "group_mask"))
            throw std::invalid_argument("FixRecenter: supply atoms.group_mask");
        const auto mask = frame.span(kAtomGroupMask);
        const auto tags = frame.span(kAtom_tag);
        const auto& index = frame.meta.get(kTagIndex);
        measured_ = {};
        moved_ = {};
        for (int i = 0; i < n; ++i)
        {
            if (mask[i] < 0)
                throw std::invalid_argument("FixRecenter: supply nonnegative atoms.group_mask");
            const auto select = [&](Selection& group) {
                const auto it = index.find(tags[i]);
                if (it == index.end() || it->second != i)
                    throw std::invalid_argument("FixRecenter: supply unique atom tags");
                group.tags.push_back(tags[i]);
                group.rows.push_back(i);
            };
            if (!group_mask_ || (mask[i] & *group_mask_))
            {
                add_mass(i);
                if (group_mask_)
                    select(measured_);
            }
            if (shift_mask_ && (mask[i] & *shift_mask_))
                select(moved_);
        }
    }
    else
    {
        for (int i = 0; i < n; ++i)
            add_mass(i);
    }
    if (!std::isfinite(total) || total <= 0)
        throw std::invalid_argument("FixRecenter: select a nonempty group with finite mass");
    inv_mass_ = 1.0 / total;
    revision_ = frame.row_revision();
    if (std::ranges::find(target_, Target::value_type{Axis::initial}) != target_.end())
        initial_ = center(frame);
    com_ = {};
    shift_ = {};
    owner_ = &ctx.runtime;
}

std::array<double, 3> FixRecenter::center(const Frame& frame) const
{
    const StorageReal* mass = frame.span(kAtom_mass);
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    const ImageInt* image = frame.span(kAtom_image);
    // Sum m (r + H n) once, without assembling unwrapped positions.
    const auto sum = [&](int count, auto row) {
        double sx = 0;
        double sy = 0;
        double sz = 0;
        [[maybe_unused]] const int team = device::team_for(count, 4096);
#pragma omp parallel for schedule(static) reduction(+ : sx, sy, sz) num_threads(team) if (team > 1)
        for (int a = 0; a < count; ++a)
        {
            const int i = row(a);
            const auto offset = cpu::internal::image_offset(frame.box, image, i);
            sx += mass[i] * (x[i] + offset[0]);
            sy += mass[i] * (y[i] + offset[1]);
            sz += mass[i] * (z[i] + offset[2]);
        }
        return std::array{sx * inv_mass_, sy * inv_mass_, sz * inv_mass_};
    };
    const int n = frame.nlocal();
    const int selected = static_cast<int>(measured_.rows.size());
    if (group_mask_ && selected != n)
        return sum(selected, [&](int a) { return measured_.rows[a]; });
    return sum(n, [](int i) { return i; });
}

void FixRecenter::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    if (requires_tag_index() && revision_ != frame.row_revision())
    {
        const ResolveView view(ctx);
        const auto tags = std::as_const(frame).span(kAtom_tag);
        for (auto* group : {&measured_, &moved_})
        {
            for (std::size_t a = 0; a < group->tags.size(); ++a)
            {
                const int i = view.resolve(group->tags[a]);
                if (i < 0 || i >= view.n_local() || tags[i] != group->tags[a])
                    throw std::runtime_error("FixRecenter: missing selected atom");
                group->rows[a] = i;
            }
        }
        revision_ = frame.row_revision();
    }
    com_ = center(frame);
    for (int d = 0; d < 3; ++d)
    {
        if (const auto* value = std::get_if<double>(&target_[d]))
        {
            shift_[d] = *value - com_[d];
        }
        else
        {
            shift_[d] = std::get<Axis>(target_[d]) == Axis::initial ? initial_[d] - com_[d] : 0;
        }
    }
    if (shift_ == std::array<double, 3>{})
        return;
    StorageReal* x = frame.span(kAtom_x);
    StorageReal* y = frame.span(kAtom_y);
    StorageReal* z = frame.span(kAtom_z);
    const auto translate = [&](int count, auto row) {
        [[maybe_unused]] const int team = device::team_for(count, 4096);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int a = 0; a < count; ++a)
        {
            const int i = row(a);
            x[i] += shift_[0];
            y[i] += shift_[1];
            z[i] += shift_[2];
        }
    };
    const auto& rows = shift_mask_ ? moved_.rows : measured_.rows;
    const int n = owned_count(ctx);
    const int selected = static_cast<int>(rows.size());
    if (requires_tag_index() && selected != n)
    {
        translate(selected, [&](int a) { return rows[a]; });
    }
    else
    {
        translate(n, [](int i) { return i; });
    }
}

double FixRecenter::distance() const noexcept { return std::hypot(shift_[0], shift_[1], shift_[2]); }

void FixRecenter::destroy(const DestroyContext& ctx)
{
    if (owner_ == &ctx.runtime)
        owner_ = nullptr;
}
} // namespace ATV::cpu::md
