#include "atomiverse/cpu/path/internal/static_forces.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::path::internal
{

StaticForces::Session::Session(StaticForces& forces, const Frame& like) : forces_(&forces)
{
    forces.build();
    forces.setup_pass(forces.prepare_frame(like));
}

Frame& StaticForces::prepare_frame(const Frame& like)
{
    writes_charges_ = scan_pending_infra_().has_charge_updater;
    auto& work = frame_.emplace(like);
    const auto tags = like.span(kAtom_tag);
    tags_.assign(tags.data(), tags.data() + like.nlocal());
    return work;
}

void StaticForces::build_on(Runtime& runtime)
{
    auto& work = prepare_frame(runtime.frame());
    const auto style = runtime.context().units;
    Runtime::ScopedFrame binding(runtime, work, style);
    Evaluate::build_on(runtime);
}

BigInt StaticForces::run_nested_erased(Context& ctx, Frame& at, BigInt budget)
{
    // A physical child rebuilds the halo on entry. Start with this replica's
    // image flags, even when the previous replica crossed a periodic boundary.
    auto& work = load_positions(at, false);
    Runtime::ScopedFrame binding(*ctx.exec.runtime, work, units());
    const auto passes = run_nested(ctx, work, budget);
    publish_results(at, work);
    return passes;
}

StaticForces::Session::~Session()
{
    if (!forces_)
        return;
    forces_->backend_->unwind_failed_run();
    forces_->mutation_lock_ = nullptr;
}

void StaticForces::Session::close()
{
    forces_->teardown_pass();
    forces_ = nullptr;
}

void StaticForces::install_defaults()
{
    Evaluate::install_defaults();
    // Forces return to the caller row by row.
    this->for_each_pending_mut([](Component& c) {
        if (NeighborProvider* list = c.neighbor_provider())
            list->forbid_row_reordering();
    });
}

void StaticForces::validate_components() const { this->require_force(); }

void StaticForces::evaluate(Frame& at, BigInt step)
{
    if (!backend_ || !backend_->has_frame())
        throw std::logic_error("Path: evaluate within a session");
    const auto& md = backend_->context().md;
    auto& work = load_positions(at, md.pair_list != nullptr || md.full_pair_list != nullptr);
    step_once(step);
    publish_results(at, work);
}

Frame& StaticForces::load_positions(const Frame& at, bool reuse_neighbors)
{
    if (!frame_)
        throw std::logic_error("Path: missing work Frame");
    Frame& work = *frame_;
    const int n = static_cast<int>(tags_.size());
    if (at.nlocal() != n)
        throw std::invalid_argument("Path: atom count changed");
    for (auto key : kPosition)
    {
        const auto x = at.span(key);
        if (!std::all_of(x.data(), x.data() + n, [](double v) { return std::isfinite(v); }))
            throw std::domain_error("Path: nonfinite position");
        std::copy_n(x.data(), n, work.span(key).data());
    }
    const auto* input = at.span(kAtom_image).data();
    auto* image = work.span(kAtom_image).data();
    if (reuse_neighbors && work.box.periodic() != std::array<bool, 3>{})
    {
        // Keep the image chosen at the last neighbor rebuild. Restoring the
        // unwrapped path coordinates would look like a box-length displacement
        // on every subsequent skin check. Preserve q = r + H image.
        auto x = work.span(kAtom_x);
        auto y = work.span(kAtom_y);
        auto z = work.span(kAtom_z);
        for (int i = 0; i < n; ++i, input += 3, image += 3)
        {
            if (input[0] == image[0] && input[1] == image[1] && input[2] == image[2])
                continue;
            const Vec3 shift = work.box.to_cartesian({static_cast<double>(input[0]) - image[0],
                                                      static_cast<double>(input[1]) - image[1],
                                                      static_cast<double>(input[2]) - image[2]});
            x[i] += shift[0];
            y[i] += shift[1];
            z[i] += shift[2];
        }
    }
    else
    {
        std::copy_n(input, 3 * n, image);
    }
    return work;
}

void StaticForces::publish_results(Frame& at, Frame& work)
{
    const int n = static_cast<int>(tags_.size());
    if (work.nlocal() != n || (!std::equal(tags_.begin(), tags_.end(), std::as_const(work).span(kAtom_tag).data()) &&
                               !work.restore_import_order(tags_.data(), n)))
        throw std::domain_error("Path: evaluator changed atom identities");
    write_result(at);
}

void StaticForces::write_charges(Frame& at) const
{
    if (!writes_charges_)
        return;
    if (!frame_ || at.nlocal() != static_cast<int>(tags_.size()))
        throw std::logic_error("Path: charge output requires a matching image");
    std::copy_n(frame_->span(kAtom_charge).data(), at.nlocal(), at.span(kAtom_charge).data());
}

void StaticForces::write_result(Frame& at) const
{
    if (!frame_ || at.nlocal() != static_cast<int>(tags_.size()))
        throw std::logic_error("Path: result requires matching atom count and active session");
    const Frame& work = *frame_;
    const int n = static_cast<int>(tags_.size());
    if (!std::isfinite(work.meta.get(kEnergy)))
        throw std::domain_error("Path: nonfinite energy");
    for (auto key : kForce)
    {
        const auto f = work.span(key);
        if (!std::all_of(f.data(), f.data() + n, [](double v) { return std::isfinite(v); }))
            throw std::domain_error("Path: nonfinite force");
        std::copy_n(f.data(), n, at.span(key).data());
    }
    write_charges(at);
    for (const auto* key : kEnergyAccumulators)
        at.meta.get(*key) = work.meta.get(*key);
    at.meta.get(kStress) = work.meta.get(kStress);
    if (!units::has_frame_units(at))
        units::annotate(at, units::frame_profile(work));
}

void StaticForces::measure(const Frame& at, bool first, std::optional<std::span<const std::size_t>> free)
{
    const int n = at.nlocal();
    const auto mobile = free ? std::nullopt : cpu::minimizer::internal::mobile_count(at, false);
    const int* fixed = mobile ? at.span(ATV::minimizer::kAtomFixed).data() : nullptr;
    double force_max = 0;
    double force_sum = 0;
    double move_max = 0;
    double move_sum = 0;
    std::array<const StorageReal*, 3> x{};
    std::array<const AccReal*, 3> f{};
    for (int d = 0; d < 3; ++d)
    {
        x[d] = at.span(kPosition[d]).data();
        f[d] = at.span(kForce[d]).data();
    }
    const std::size_t rows = n;
    const auto count = free ? free->size() : rows;
    last_.resize(free ? count : 3 * rows);
    for (std::size_t j = 0; j < count;)
    {
        const auto i = free ? (*free)[j] / 3 : j++;
        if (fixed && fixed[i])
            continue;
        double force2 = 0;
        double move2 = 0;
        const auto accumulate = [&](std::size_t d, StorageReal previous) {
            const double move = x[d][i] - previous;
            force2 += f[d][i] * f[d][i];
            move2 += move * move;
        };
        if (free)
        {
            // Consecutive offsets for one atom contribute to a single norm.
            do
            {
                const auto d = (*free)[j] % 3;
                accumulate(d, std::exchange(last_[j], x[d][i]));
                ++j;
            } while (j < count && (*free)[j] / 3 == i);
        }
        else
        {
            for (std::size_t d = 0; d < 3; ++d)
                accumulate(d, last_[d * rows + i]);
        }
        force_max = std::max(force_max, force2);
        force_sum += force2;
        move_max = std::max(move_max, move2);
        move_sum += move2;
    }
    const double axes = free ? std::max<std::size_t>(1, free->size()) : std::max(1, 3 * mobile.value_or(n));
    auto& m = metrics();
    const double energy = at.meta.get(kEnergy);
    m.energy_change = first ? std::numeric_limits<double>::max() : std::abs(energy - m.energy);
    m.energy = energy;
    m.max_force = std::sqrt(force_max);
    m.rms_force = std::sqrt(force_sum / axes);
    m.has_displacement = !first;
    m.max_displacement = first ? 0 : std::sqrt(move_max);
    m.rms_displacement = first ? 0 : std::sqrt(move_sum / axes);
    if (!free)
    {
        for (std::size_t d = 0; d < 3; ++d)
            std::copy_n(x[d], rows, last_.data() + d * rows);
    }
}

Verdict StaticForces::judge(BigInt iteration, const Frame& at)
{
    mutable_outer_status().reset();
    return poll_criteria_(iteration, at, backend_->context());
}

} // namespace ATV::cpu::path::internal
