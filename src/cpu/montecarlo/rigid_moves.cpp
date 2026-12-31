#include "atomiverse/cpu/montecarlo/rigid_moves.h"
#include "atomiverse/core/random.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/montecarlo/internal/move_geometry.h"

namespace ATV::cpu::mc::internal
{
RigidMove::RigidMove(Kind kind, double limit) : kind_(kind), limit_(limit)
{
    if (!(limit > 0 && std::isfinite(limit)) || (kind == Kind::Rotation && limit > std::numbers::pi))
    {
        throw std::invalid_argument(kind == Kind::Rotation ? "RigidRotateMove requires 0 < max_angle <= pi radians"
                                                           : "RigidTranslateMove requires a finite positive delta");
    }
}

std::vector<DefaultBinding> RigidMove::default_bindings() const { return {make_binding(sampling::Phase::propose, 0)}; }

void RigidMove::build(const BuildContext& ctx)
{
    if (active_)
        throw std::logic_error("Rigid move already active in a run");
    auto& frame = ctx.frame;
    const int n = frame.nlocal();
    if (!frame.has_bonded())
        throw std::invalid_argument("Rigid moves require a Frame with bonds");
    const auto& index = frame.meta.get(kTagIndex);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto bonds = frame.span(kAtom_bond_atom);
    const auto count = frame.span(kAtom_num_bond);
    for (int i = 0; i < n; ++i)
    {
        const auto it = index.find(tags[i]);
        if (index.size() != static_cast<std::size_t>(n) || it == index.end() || it->second != i)
            throw std::invalid_argument("Rigid moves require unique owned tags and a complete tag index");
        for (int j = 0; j < count[i]; ++j)
        {
            if (tags[i] == bonds(i, j))
                throw std::invalid_argument("Rigid moves require distinct bond endpoints, remove self-bonds");
        }
    }
    frame.build_special_list();
    sites_.reserve(n);
    offsets_.reserve(n / 2 + 1);
    seen_.resize(n);
    rows_.reserve(n);
    source_.resize(n);
    relative_.resize(n);
    trial_.resize(n);
    deltas_.reserve(n);
    points_.reserve(n);
    images_.reserve(n);
    partition_(frame);
    for (std::size_t i = 0; i + 1 < offsets_.size(); ++i)
    {
        if (!unfold_(frame, i))
            throw std::invalid_argument("Rigid moves require consistent minimum-image bonds without periodic winding");
    }
    if (auto* txn = ctx.runtime.mc.proposal)
    {
        txn->reserve_rows(frame, static_cast<int>(sites_.size()));
        epoch_ = txn->connectivity_epoch();
    }
    active_ = true;
}

void RigidMove::destroy(const DestroyContext& /*ctx*/)
{
    sites_.clear();
    offsets_.clear();
    rows_.clear();
    epoch_ = 0;
    active_ = false;
}

// Each breadth-first tree occupies one contiguous range. The symmetric
// first shell includes sites whose bonds are all stored on other rows.
void RigidMove::partition_(const Frame& frame)
{
    const auto tags = frame.span(kAtom_tag);
    const auto shell = frame.span(kAtom_nspecial);
    const auto special = frame.span(kAtom_special);
    const auto& index = frame.meta.get(kTagIndex);
    sites_.clear();
    offsets_.clear();
    std::ranges::fill(seen_, 0);
    for (int root = 0; root < frame.nlocal(); ++root)
    {
        if (seen_[root] || !shell(root, 0))
            continue;
        offsets_.push_back(sites_.size());
        sites_.push_back({tags[root], tags[root]});
        seen_[root] = 1;
        for (auto k = offsets_.back(); k < sites_.size(); ++k)
        {
            const int row = index.at(sites_[k].tag);
            for (int j = 0; j < shell(row, 0); ++j)
            {
                const int child = index.at(special(row, j));
                if (!seen_[child])
                {
                    seen_[child] = 1;
                    sites_.push_back({tags[child], tags[row]});
                }
            }
        }
    }
    if (sites_.empty())
        throw std::invalid_argument("Rigid moves require at least one bonded molecule");
    offsets_.push_back(sites_.size());
    if (kind_ == Kind::Rotation)
    {
        if (frame.block("atoms").unset("mass"))
            throw std::invalid_argument("RigidRotateMove requires an explicit atoms.mass column");
        const auto mass = frame.span(kAtom_mass);
        for (const auto& site : sites_)
        {
            const double m = mass[index.at(site.tag)];
            if (!(m > 0 && std::isfinite(m)))
                throw std::invalid_argument("RigidRotateMove requires finite positive masses on bonded sites");
        }
    }
}

bool RigidMove::unfold_(const Frame& frame, std::size_t molecule)
{
    const auto& index = frame.meta.get(kTagIndex);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    rows_.clear();
    for (auto k = offsets_[molecule]; k < offsets_[molecule + 1]; ++k)
    {
        const auto [tag, parent] = sites_[k];
        const int row = index.at(tag);
        rows_.push_back(row);
        source_[row] = {x[row], y[row], z[row]};
        const int p = index.at(parent);
        relative_[row] = row == p ? Vec3::zeros() : relative_[p] + mic(frame.box, source_[row] - source_[p]);
    }
    return consistent_(frame, source_);
}

// Check every edge, including ring closures. On a trial, compare with
// the actual wrapped storage precision to ensure the inverse sees the same tree.
bool RigidMove::consistent_(const Frame& frame, const std::vector<Vec3>& wrapped) const
{
    const auto& index = frame.meta.get(kTagIndex);
    const auto shell = frame.span(kAtom_nspecial);
    const auto special = frame.span(kAtom_special);
    constexpr double eps = 64 * std::numeric_limits<StorageReal>::epsilon();
    for (int i : rows_)
    {
        for (int b = 0; b < shell(i, 0); ++b)
        {
            const int j = index.at(special(i, b));
            const Vec3 error = relative_[j] - relative_[i] - mic(frame.box, wrapped[j] - wrapped[i]);
            const double scale = 1 + relative_[i].norm() + relative_[j].norm() + wrapped[i].norm() + wrapped[j].norm();
            if (!(error.norm() <= eps * scale))
                return false;
        }
    }
    return true;
}

void RigidMove::launch(const LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    const auto& mc = ctx.runtime.mc;
    if (!mc.rng || !mc.proposal)
        throw std::runtime_error("Rigid moves require an MC trial context");
    if (mc.proposal->connectivity_epoch() != epoch_)
    {
        partition_(ctx.frame);
        epoch_ = mc.proposal->connectivity_epoch();
    }
    auto& rng = *mc.rng;
    const auto molecule = random::UniformInt<std::size_t>(0, offsets_.size() - 2)(rng);
    random::UniformReal draw(-limit_, limit_);
    if (kind_ == Kind::Translation)
    {
        propose(ctx, molecule, {draw(rng), draw(rng), draw(rng)}, 0);
    }
    else
    {
        const auto axis = gaussian_vector(rng, 1);
        if (axis.norm_squared() > 0)
            propose(ctx, molecule, axis.normalized(), draw(rng));
    }
}

void RigidMove::propose(const LaunchContext& ctx, std::size_t molecule, const Vec3& shift_or_axis, double angle)
{
    auto& frame = ctx.frame;
    if (!unfold_(frame, molecule))
        return;
    if (kind_ == Kind::Rotation)
    {
        const auto mass = std::as_const(frame).span(kAtom_mass);
        Vec3 center = Vec3::zeros();
        double total = 0;
        for (int row : rows_)
        {
            center = center + relative_[row] * mass[row];
            total += mass[row];
        }
        center = center / total;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        deltas_.clear();
        for (int row : rows_)
        {
            const Vec3 next = center + rotate(relative_[row] - center, shift_or_axis, c, s);
            deltas_.push_back(next - relative_[row]);
            relative_[row] = next;
        }
    }
    else
    {
        deltas_.assign(rows_.size(), shift_or_axis);
    }

    for (std::size_t k = 0; k < rows_.size(); ++k)
    {
        const int row = rows_[k];
        auto v = source_[row] + deltas_[k];
        frame.box.wrap_into(v.x(), v.y(), v.z(), nullptr);
        trial_[row] = {static_cast<StorageReal>(v.x()), static_cast<StorageReal>(v.y()),
                       static_cast<StorageReal>(v.z())};
    }
    if (!consistent_(frame, trial_))
        return;

    // Opposite shifts or angles undo the trial. Both maps preserve volume
    // and the reverse proposal draws from the same component distribution.
    auto& txn = *ctx.runtime.mc.proposal;
    record_displacement(frame, txn, rows_, source_, points_, images_);
    txn.set_log_proposal_ratio(0);
    write_displacement(frame, rows_, deltas_, points_, images_);
}
} // namespace ATV::cpu::mc::internal
