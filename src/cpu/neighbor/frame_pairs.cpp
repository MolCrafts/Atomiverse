/// @file src/cpu/neighbor/frame_pairs.cpp
#include "atomiverse/cpu/neighbor/frame_pairs.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/communication/domain_runtime.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/pbc.h"
#include "atomiverse/cpu/neighbor/cell_list.h"

namespace ATV::cpu
{

struct FramePairs::State
{
    Frame positions;
    Context context;
    GhostContract contract;
    communication::DomainRuntime domain;
    PairList list;

    explicit State(int n) : positions(n) {}
};

FramePairs::FramePairs(const Frame& frame, double reach, NeighborListMode mode)
    : state_(std::make_unique<State>(frame.nlocal()))
{
    if (!(reach > 0))
        throw std::invalid_argument("FramePairs: the reach must be positive");
    auto& [positions, context, contract, domain, list] = *state_;
    const int n = frame.nlocal();
    positions.box = frame.box;
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        std::copy_n(frame.span(key).data(), n, positions.span(key).data());
    auto tags = positions.span(kAtom_tag);
    std::iota(tags.data(), tags.data() + n, TagInt{1});

    domain.allocate(context);
    domain.bind_frame(positions, context);
    contract.declare(base_fields::kEngine);
    context.md.ghost = &contract;
    md::wrap_owned(positions, n);
    const LaunchContext launch = this->context();
    context.md.comm->set_ghost_cutoff(reach);
    context.md.comm->setup(launch);
    context.md.comm->borders(launch);

    CellList cells(reach, 0);
    cells.init(positions, reach);
    cells.build(positions);
    if (mode == NeighborListMode::Half)
    {
        cells.refresh_half(positions, positions.n_total(), list);
        context.md.pair_list = &list;
    }
    else
    {
        cells.refresh_full(positions, positions.n_total(), list);
        context.md.full_pair_list = &list;
    }
    list.cutoff = reach;
}

FramePairs::~FramePairs() = default;

LaunchContext FramePairs::context() { return {state_->context, state_->positions, 0, 0}; }

} // namespace ATV::cpu
