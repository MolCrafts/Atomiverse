/// @file cpu/montecarlo/insert_delete_move.cpp
/// @brief cpu::mc::InsertDeleteMove implementation.

#include "atomiverse/cpu/montecarlo/insert_delete_move.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace ATV {
namespace cpu {
namespace mc {

InsertDeleteMove::InsertDeleteMove(int type, int atomic_number, double mass)
    : type_(type), atomic_number_(atomic_number), mass_(mass) {
    if (type <= 0)
        throw std::invalid_argument("InsertDeleteMove: type must be > 0");
    if (atomic_number < 0 || atomic_number > 118)
        throw std::invalid_argument(
            "InsertDeleteMove: atomic_number must be in 0..118");
    if (!std::isfinite(mass) || mass <= 0.0)
        throw std::invalid_argument(
            "InsertDeleteMove: mass must be finite and positive");
}

void InsertDeleteMove::launch(const cpu::LaunchContext& ctx) {
    if (ctx.step < 0)
        return; // energy-only bootstrap pass

    std::mt19937_64* rng = ctx.runtime.mc.rng;
    mc::Transaction* txn = ctx.runtime.mc.proposal;
    if (rng == nullptr || txn == nullptr) {
        throw std::runtime_error(
            "InsertDeleteMove::launch: ctx.mc.rng / ctx.mc.proposal not "
            "published — InsertDeleteMove must run under an MC preset");
    }

    const auto& frame = ctx.frame;
    const int count = frame.nlocal();
    if (frame.has_bonded())
        throw std::invalid_argument(
            "InsertDeleteMove requires an unbonded single-species Frame");
    const double volume = frame.box.volume();
    if (!std::isfinite(volume) || volume <= 0.0)
        throw std::invalid_argument(
            "InsertDeleteMove requires a positive finite box volume");

    const bool has_type = frame.has("atoms", kAtom_type.key);
    const bool has_element = frame.has("atoms", kAtom_atomic_number.key);
    if (!has_type && !has_element)
        throw std::invalid_argument(
            "InsertDeleteMove requires atom type or element identity");
    const auto masses = frame.span(kAtom_mass);
    const auto charges = std::as_const(frame).span(kAtom_charge);
    const auto* types = has_type ? frame.span(kAtom_type).data() : nullptr;
    const auto* elements =
        has_element ? frame.span(kAtom_atomic_number).data() : nullptr;
    for (int i = 0; i < count; ++i) {
        if ((types && types[i] != type_)
            || (elements && elements[i] != atomic_number_)
            || masses[i] != static_cast<StorageReal>(mass_)
            || charges[i] != 0.0)
            throw std::invalid_argument(
                "InsertDeleteMove requires all atoms to match the configured "
                "neutral exchange species (type, element and mass)");
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);

    if (u01(*rng) < 0.5) {
        // ── Insert at a uniform fractional position ─────────────────────
        txn->begin(Transaction::Verb::Insert, ctx.frame);
        txn->log_proposal_ratio = 0.0;
        txn->exchange_mass = mass_;
        const int nlocal = ctx.frame.nlocal();
        // The new owner row takes the first ghost slot; the trial's own
        // exchange/borders rebuild the shell behind it, but `set_nlocal` still
        // checks owners + ghosts.
        if (ctx.frame.n_total() + 1 > ctx.frame.capacity())
            ctx.frame.grow(ctx.frame.n_total() + 1);
        // Resolved AFTER grow() -- grow() invalidates any span/pointer taken
        // before it (generation-aware Span contract, cpu/frame/block.h).
        StorageReal* __restrict sp_x = ctx.frame.span(kAtom_x);
        StorageReal* __restrict sp_y = ctx.frame.span(kAtom_y);
        StorageReal* __restrict sp_z = ctx.frame.span(kAtom_z);
        StorageReal* __restrict sp_vx = ctx.frame.span(kAtom_vx);
        StorageReal* __restrict sp_vy = ctx.frame.span(kAtom_vy);
        StorageReal* __restrict sp_vz = ctx.frame.span(kAtom_vz);
        AccReal* __restrict sp_fx = ctx.frame.span(kAtom_fx);
        AccReal* __restrict sp_fy = ctx.frame.span(kAtom_fy);
        AccReal* __restrict sp_fz = ctx.frame.span(kAtom_fz);
        StorageReal* __restrict sp_charge = ctx.frame.span(kAtom_charge);
        Span<ImageInt> sp_image = ctx.frame.span(kAtom_image);
        StorageReal* __restrict sp_mass = ctx.frame.span(kAtom_mass);
        // Identity columns are stamped where the Frame carries them.
        int* __restrict sp_type = ctx.frame.has("atoms", kAtom_type.key)
                                      ? ctx.frame.span(kAtom_type).data()
                                      : nullptr;
        int* __restrict sp_species =
            ctx.frame.has("atoms", kAtom_atomic_number.key)
                ? ctx.frame.span(kAtom_atomic_number).data()
                : nullptr;
        TagInt* __restrict sp_tag = ctx.frame.span(kAtom_tag);

        const int slot = nlocal;
        const double u0 = u01(*rng), u1 = u01(*rng), u2 = u01(*rng);
        const auto position = ctx.frame.box.to_cartesian({u0, u1, u2});
        sp_x[slot] = static_cast<StorageReal>(position[0]);
        sp_y[slot] = static_cast<StorageReal>(position[1]);
        sp_z[slot] = static_cast<StorageReal>(position[2]);
        // Zero everything else — this slot may hold a stale deleted row.
        sp_vx[slot] = 0;
        sp_vy[slot] = 0;
        sp_vz[slot] = 0;
        sp_fx[slot] = 0;
        sp_fy[slot] = 0;
        sp_fz[slot] = 0;
        sp_charge[slot] = 0;
        sp_image(slot, 0) = 0;
        sp_image(slot, 1) = 0;
        sp_image(slot, 2) = 0;
        if (ctx.frame.has_bonded()) {
            auto num_bond = ctx.frame.span(kAtom_num_bond);
            auto num_angle = ctx.frame.span(kAtom_num_angle);
            auto num_dihedral = ctx.frame.span(kAtom_num_dihedral);
            auto num_improper = ctx.frame.span(kAtom_num_improper);
            auto nspecial = ctx.frame.span(kAtom_nspecial);
            num_bond[slot] = 0;
            num_angle[slot] = 0;
            num_dihedral[slot] = 0;
            num_improper[slot] = 0;
            nspecial(slot, 0) = 0;
            nspecial(slot, 1) = 0;
            nspecial(slot, 2) = 0;
        }
        sp_mass[slot] = static_cast<StorageReal>(mass_);
        if (sp_type)
            sp_type[slot] = type_;
        if (sp_species)
            sp_species[slot] = atomic_number_;
        sp_tag[slot] = ctx.frame.acquire_tag();
        ctx.frame.set_nlocal(nlocal + 1);
    } else {
        // ── Delete a uniformly chosen atom ──────────────────────────────
        const int nlocal = ctx.frame.nlocal();
        if (nlocal == 0) {
            // "A trial deletion from N = 0 is simply rejected" — empty
            // proposal; the policy rolls it back without a Boltzmann draw.
            txn->begin(Transaction::Verb::None, ctx.frame);
            return;
        }
        std::uniform_int_distribution<int> pick(0, nlocal - 1);
        const int victim = pick(*rng);
        txn->begin(Transaction::Verb::Delete, ctx.frame);
        txn->log_proposal_ratio = 0.0;
        txn->exchange_mass = mass_;
        txn->record_touch(ctx.frame, victim); // full row, topology included
        // The compaction survivor's source row becomes the first ghost slot
        // once nlocal drops, and the trial's borders overwrite it with a
        // periodic image. Rollback must restore it from the patch too, or the
        // survivor comes back as an image of some other atom — on top of it.
        if (victim != nlocal - 1)
            txn->record_touch(ctx.frame, nlocal - 1);
        ctx.frame.copy_row(victim, nlocal - 1);
        ctx.frame.set_nlocal(nlocal - 1);
    }
}

} // namespace mc
} // namespace cpu
} // namespace ATV
