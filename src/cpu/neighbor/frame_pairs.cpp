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
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace ATV::cpu
{

struct FramePairs::State
{
    Frame positions;
    Context context;
    GhostContract contract;
    communication::DomainRuntime domain;
    PairList list;

    NeighborList<>* provider = nullptr;

    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(const Frame& frame, double reach) : positions(frame.nlocal())
    {
        if (!(reach > 0))
            throw std::invalid_argument("FramePairs: the reach must be positive");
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
        const LaunchContext launch{context, positions};
        context.md.comm->set_ghost_cutoff(reach);
        context.md.comm->setup(launch);
        context.md.comm->borders(launch);
    }

    ~State()
    {
        if (provider)
            provider->destroy({context, positions});
    }
};

FramePairs::FramePairs(const Frame& frame, NeighborList<>& neighbor)
{
    const double skin = neighbor.validated_skin();
    state_ = std::make_unique<State>(frame, neighbor.neighbor_reach());
    state_->context.md.neighbor_skin = skin;
    neighbor.configure_lists(false, true);
    state_->provider = &neighbor;
    neighbor.build({state_->context, state_->positions});
    neighbor.launch(context());
}

FramePairs::FramePairs(const Frame& frame, double reach, NeighborListMode mode)
    : state_(std::make_unique<State>(frame, reach))
{
    auto& positions = state_->positions;
    auto& list = state_->list;
    auto& runtime = state_->context;
    CellList cells(reach, 0);
    cells.init(positions, reach);
    cells.build(positions);
    if (mode == NeighborListMode::Half)
    {
        cells.refresh_half(positions, positions.n_total(), list);
        runtime.md.pair_list = &list;
    }
    else
    {
        cells.refresh_full(positions, positions.n_total(), list);
        runtime.md.full_pair_list = &list;
    }
    list.cutoff = reach;
}

FramePairs::~FramePairs() = default;

LaunchContext FramePairs::context() { return {state_->context, state_->positions, 0, 0}; }

} // namespace ATV::cpu
