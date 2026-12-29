#pragma once

#include <span>

#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/pbc.h"
#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::test
{

// Direct-kernel fixture: use the real communication owner to prepare periodic
// image rows, without running a trajectory or copying the halo algorithm.
//
// `ghosts` is the kernel under test's own `declare_ghosts()` table (e.g. the
// charge a Coulomb style reads on a neighbour); the fixture folds it onto the
// engine base set the way the Driver does, so the border pass carries it.
struct PeriodicNeighborFixture
{
    cpu::Runtime runtime;
    cpu::Context& context;
    GhostContract contract;

    explicit PeriodicNeighborFixture(cpu::Frame& frame, double reach, std::span<const GhostField> ghosts = {})
        : context(runtime.context())
    {
        runtime.init();
        runtime.set_frame(frame);
        contract.declare(base_fields::kEngine);
        contract.declare(ghosts);
        context.md.ghost = &contract;
        cpu::md::wrap_owned(frame, frame.nlocal());
        context.md.comm->set_ghost_cutoff(reach);
        const cpu::LaunchContext launch{context, frame, 0, 0};
        context.md.comm->setup(launch);
        context.md.comm->exchange(launch);
        context.md.comm->borders(launch);
    }
};

// The images plus the half and the full list of the frame, published as a
// driver with a NeighborList would.
struct ListedFrame : PeriodicNeighborFixture
{
    cpu::PairList half, full;

    static constexpr double kSkin = 0.1;

    ListedFrame(cpu::Frame& frame, double cutoff) : PeriodicNeighborFixture(frame, cutoff + kSkin)
    {
        cpu::CellList cells(cutoff, kSkin);
        cells.init(frame, cutoff + kSkin);
        cells.build(frame);
        full = cells.build_full(frame);
        half = cells.build_half(frame);
        full.cutoff = half.cutoff = cutoff;
        context.md.neighbor_skin = kSkin;
        context.md.pair_list = &half;
        context.md.full_pair_list = &full;
    }
};

} // namespace ATV::test
