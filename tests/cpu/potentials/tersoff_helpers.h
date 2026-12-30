#pragma once
#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace ATV::test
{
template <class Term>
void launch_tersoff(Term& term, cpu::Frame& frame, bool forces = true, bool stress = true)
{
    const double cutoff = term.neighbor_cutoff();
    PeriodicNeighborFixture fixture(frame, cutoff + .3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{cutoff, .3, 1, 0, true};
    list.configure_lists(false, true);
    list.build({ctx, frame});
    list.launch({ctx, frame, 0, 0});
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0, forces, stress});
    ctx.md.chunk_forces->flush();
    if (forces)
        ctx.md.comm->reverse_comm({ctx, frame, 0, 0});
    term.destroy({ctx, frame});
    list.destroy({ctx, frame});
}

} // namespace ATV::test
