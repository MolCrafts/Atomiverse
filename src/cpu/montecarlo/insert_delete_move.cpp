/// @file cpu/montecarlo/insert_delete_move.cpp
/// @brief cpu::mc::InsertDeleteMove implementation.

#include "atomiverse/cpu/montecarlo/insert_delete_move.h"
#include "atomiverse/core/random.h"

#include <cmath>
#include <random>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/frame/internal/next_tag.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace ATV::cpu::mc
{

InsertDeleteMove::InsertDeleteMove(int type, int atomic_number, double mass, bool allow_hosts)
    : type_(type), atomic_number_(atomic_number), mass_(mass), allow_hosts_(allow_hosts)
{
    if (type <= 0)
        throw std::invalid_argument("InsertDeleteMove: type must be > 0");
    if (atomic_number < 0 || atomic_number > 118)
        throw std::invalid_argument("InsertDeleteMove: atomic_number must be in 0..118");
    if (!std::isfinite(mass) || mass <= 0.0)
        throw std::invalid_argument("InsertDeleteMove: mass must be finite and positive");
}

void InsertDeleteMove::build(const cpu::BuildContext& ctx)
{
    // A deletion can remove the highest tag before the first insertion.
    cpu::internal::seed_next_tag(ctx.frame);
    if (auto* proposal = ctx.runtime.mc.proposal)
        proposal->reserve_rows(ctx.frame, 2);
}

void InsertDeleteMove::launch(const cpu::LaunchContext& ctx)
{
    if (ctx.step < 0)
        return; // energy-only bootstrap pass

    std::mt19937_64* rng = ctx.runtime.mc.rng;
    mc::Transaction* txn = ctx.runtime.mc.proposal;
    if (rng == nullptr || txn == nullptr)
    {
        throw std::runtime_error("InsertDeleteMove::launch: ctx.mc.rng / ctx.mc.proposal not "
                                 "published — InsertDeleteMove must run under an MC preset");
    }

    const auto& frame = ctx.frame;
    const int count = frame.nlocal();
    if (frame.has_bonded())
        throw std::invalid_argument("InsertDeleteMove requires an unbonded Frame");
    const double volume = frame.box.volume();
    if (!std::isfinite(volume) || volume <= 0.0)
        throw std::invalid_argument("InsertDeleteMove requires a positive finite box volume");

    const bool has_type = frame.has("atoms", kAtom_type.key);
    const bool has_element = frame.has("atoms", kAtom_atomic_number.key);
    if (!has_type && !has_element)
        throw std::invalid_argument("InsertDeleteMove requires atom type or element identity");
    const auto masses = frame.span(kAtom_mass);
    const auto charges = frame.span(kAtom_charge);
    const auto* types = has_type ? frame.span(kAtom_type).data() : nullptr;
    const auto* elements = has_element ? frame.span(kAtom_atomic_number).data() : nullptr;
    const auto is_guest = [&](int i) {
        return (!types || types[i] == type_) && (!elements || elements[i] == atomic_number_);
    };
    int guests = 0;
    for (int i = 0; i < count; ++i)
    {
        if (!is_guest(i))
        {
            if (!allow_hosts_)
                throw std::invalid_argument("InsertDeleteMove requires a single species unless allow_hosts is set");
            continue;
        }
        if (masses[i] != static_cast<StorageReal>(mass_) || charges[i] != 0.0)
            throw std::invalid_argument("InsertDeleteMove requires neutral guests with the configured mass");
        ++guests;
    }

    random::UniformReal u01(0.0, 1.0);

    if (u01(*rng) < 0.5)
    {
        // ── Insert at a uniform fractional position ─────────────────────
        txn->begin(Transaction::Verb::Insert, ctx.frame);
        txn->set_log_proposal_ratio(guests == count ? 0.0 : std::log((count + 1.0) / (guests + 1.0)));
        txn->set_exchange_mass(mass_);
        // The new owner row takes the first ghost slot; the trial's own
        // exchange/borders rebuild the shell behind it, but `set_nlocal` still
        // checks owners + ghosts.
        if (ctx.frame.n_total() + 1 > ctx.frame.capacity())
            ctx.frame.grow(ctx.frame.n_total() + 1);
        // Resolve spans after grow(), which invalidates the old pointers.
        const int slot = count;
        const double u0 = u01(*rng);
        const double u1 = u01(*rng);
        const double u2 = u01(*rng);
        const auto position = ctx.frame.box.to_cartesian({u0, u1, u2});
        ctx.frame.span(kAtom_x)[slot] = static_cast<StorageReal>(position[0]);
        ctx.frame.span(kAtom_y)[slot] = static_cast<StorageReal>(position[1]);
        ctx.frame.span(kAtom_z)[slot] = static_cast<StorageReal>(position[2]);
        // Zero everything else — this slot may hold a stale deleted row.
        ctx.frame.span(kAtom_vx)[slot] = 0;
        ctx.frame.span(kAtom_vy)[slot] = 0;
        ctx.frame.span(kAtom_vz)[slot] = 0;
        ctx.frame.span(kAtom_fx)[slot] = 0;
        ctx.frame.span(kAtom_fy)[slot] = 0;
        ctx.frame.span(kAtom_fz)[slot] = 0;
        ctx.frame.span(kAtom_charge)[slot] = 0;
        auto image = ctx.frame.span(kAtom_image);
        for (int axis = 0; axis < 3; ++axis)
            image(slot, axis) = 0;
        ctx.frame.span(kAtom_mass)[slot] = static_cast<StorageReal>(mass_);
        if (has_type)
            ctx.frame.span(kAtom_type)[slot] = type_;
        if (has_element)
            ctx.frame.span(kAtom_atomic_number)[slot] = atomic_number_;
        ctx.frame.span(kAtom_tag)[slot] = ctx.frame.acquire_tag();
        ctx.frame.set_nlocal(count + 1);
        return;
    }

    if (guests == 0)
    {
        // "A trial deletion from N = 0 is simply rejected" — empty
        // proposal; the policy rolls it back without a Boltzmann draw.
        txn->begin(Transaction::Verb::None, ctx.frame);
        return;
    }
    // Select a guest rank without allocating an index list or drawing once per row.
    random::UniformInt<int> pick(0, guests - 1);
    int rank = pick(*rng);
    int victim = rank;
    if (guests != count)
    {
        for (victim = 0; victim < count; ++victim)
        {
            if (is_guest(victim) && rank-- == 0)
                break;
        }
    }
    txn->begin(Transaction::Verb::Delete, ctx.frame);
    txn->set_log_proposal_ratio(guests == count ? 0.0 : std::log(static_cast<double>(guests) / count));
    txn->set_exchange_mass(mass_);
    txn->record_touch(ctx.frame, victim); // full row, topology included
    // The compaction survivor's source row becomes the first ghost slot
    // once nlocal drops, and the trial's borders overwrite it with a
    // periodic image. Rollback must restore it from the patch too, or the
    // survivor comes back as an image of some other atom — on top of it.
    if (victim != count - 1)
        txn->record_touch(ctx.frame, count - 1);
    ctx.frame.copy_row(victim, count - 1);
    ctx.frame.set_nlocal(count - 1);
}

} // namespace ATV::cpu::mc
