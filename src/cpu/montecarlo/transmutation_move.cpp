#include "atomiverse/cpu/montecarlo/transmutation_move.h"

#include <cmath>
#include <random>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace ATV::cpu::mc
{
TransmutationMove::TransmutationMove(int type_a, int type_b) : type_a_(type_a), type_b_(type_b)
{
    if (type_a < 0 || type_b < 0 || type_a == type_b)
        throw std::invalid_argument("TransmutationMove requires distinct nonnegative type IDs");
}

void TransmutationMove::build(const cpu::BuildContext& ctx)
{
    if (!sites_.empty())
        throw std::logic_error("TransmutationMove is already active in a chain");
    const auto& frame = ctx.frame;
    if (!frame.has("atoms", kAtom_type.key))
        throw std::invalid_argument("TransmutationMove requires atoms.type_id on the Frame");
    if (frame.has_bonded())
        throw std::invalid_argument("TransmutationMove requires an unbonded Frame");
    if (!ctx.runtime.mc.proposal)
        throw std::logic_error("TransmutationMove requires an MC transaction");

    // MC preserves row order. A flip preserves membership in the union, so
    // one O(N) scan suffices for O(1) proposals throughout the chain.
    const auto types = frame.span(kAtom_type);
    const auto masses = frame.span(kAtom_mass);
    std::vector<LocalInt> sites;
    for (LocalInt i = 0; i < frame.nlocal(); ++i)
    {
        if (types[i] != type_a_ && types[i] != type_b_)
            continue;
        if (!std::isfinite(masses[i]) || masses[i] <= 0 || (!sites.empty() && masses[i] != masses[sites.front()]))
            throw std::invalid_argument("TransmutationMove requires equal positive finite masses on A and B sites");
        sites.push_back(i);
    }
    if (sites.empty())
        throw std::invalid_argument("TransmutationMove requires at least one owned A or B site in atoms.type_id");
    ctx.runtime.mc.proposal->reserve_rows(frame, 1);
    sites_.swap(sites);
}

void TransmutationMove::launch(const cpu::LaunchContext& ctx)
{
    if (ctx.step < 0)
        return;
    auto& mc = ctx.runtime.mc;
    if (sites_.empty() || !mc.rng || !mc.proposal)
        throw std::logic_error("TransmutationMove requires a built MC chain");
    std::uniform_int_distribution<std::size_t> pick(0, sites_.size() - 1);
    const LocalInt row = sites_[pick(*mc.rng)];
    auto types = ctx.frame.span(kAtom_type);
    const bool forward = types[row] == type_a_;
    mc.proposal->begin(forward ? Transaction::Verb::AtoB : Transaction::Verb::BtoA, ctx.frame);
    mc.proposal->set_log_proposal_ratio(0.0); // Same site with probability 1/M in both directions.
    mc.proposal->record_touch(ctx.frame, row);
    types[row] = forward ? type_b_ : type_a_;
}
} // namespace ATV::cpu::mc
