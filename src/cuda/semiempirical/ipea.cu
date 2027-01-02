/// @file cuda/semiempirical/ipea.cu
/// @brief IPEA lifecycle on the shared shell workspace.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "gfn1_workspace.cuh"
#include <stdexcept>

namespace ATV::cuda::semiempirical
{
IPEA::IPEA(int charge, int multiplicity) : SccControls("IPEA", 250, 0.4), charge_(charge)
{
    if (multiplicity != 1)
        throw std::invalid_argument("IPEA: use multiplicity 1 for closed shells");
}
IPEA::IPEA(IPEA&&) noexcept = default;
IPEA::~IPEA() = default;
void IPEA::require_changeable_() const
{
    if (work_)
        throw std::logic_error("IPEA: set the SCC controls before build; the device graph holds their values");
}
void IPEA::invalidate_results() noexcept
{
    clear_results_();
    mutable_scc_iterations_() = 0;
    residual_ = 0;
}
void IPEA::build(const BuildContext& ctx)
{
    invalidate_results();
    auto workspace = std::make_unique<internal::Gfn1Workspace>();
    workspace->prepare(ctx, *this);
    work_ = std::move(workspace);
}
void IPEA::upload_geometry(std::span<const Position> positions, double angstrom_per_unit)
{
    work_->upload(positions, angstrom_per_unit);
}

void IPEA::launch(const LaunchContext& ctx)
{
    invalidate_results();
    if (!ctx.runtime.md.pair_list)
        throw std::logic_error("IPEA: register a NeighborList spanning the molecule");
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime, ctx.frame);
    work_->evaluate(scope.frame(), ctx.runtime.host_box, static_cast<cudaStream_t>(ctx.runtime.stream),
                    ctx.forces_requested, 0, ctx.runtime.md.pair_list);
    scope.publish();
}
void IPEA::on_retrieve(const BuildContext& ctx)
{
    clear_results_();
    gfn1::State st;
    work_->retrieve(st, mutable_charges_(), mutable_standalone_forces_());
    set_energy_ev_((st.energy + st.nuclear) * units::kHartreeInEv);
    mutable_scc_iterations_() = st.iterations;
    residual_ = st.metrics.residual;
    accept_results_(ctx);
}
void IPEA::destroy(const DestroyContext& ctx)
{
    if (work_)
        work_->loop.release(ctx);
    work_.reset();
}
} // namespace ATV::cuda::semiempirical
