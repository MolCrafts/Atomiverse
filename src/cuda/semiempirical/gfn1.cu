/// @file cuda/semiempirical/gfn1.cu
/// @brief GFN1 lifecycle and order of device stages.
#include "atomiverse/core/unit_constants.h"
#include "gfn1_workspace.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::semiempirical
{
void internal::Gfn1Workspace::evaluate(Frame frame, const Box& box, const PairList& list, cudaStream_t stream,
                                       bool forces)
{
    ATV_CUDA_CHECK(cudaMemsetAsync(s.state, 0, sizeof(gfn1::State), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.q, 0, s.shells * sizeof(double), stream));
    geometry(frame, box, list, stream);
    orthogonalize(stream);
    if (!s.g.ipea && !newton && (cholesky || solver))
        start_basis(stream);
    loop.solve(stream);
    // The IPEA stopping test has already evaluated the accepted energy.
    if (!s.g.ipea)
    {
        interactions().electronic_energy(s.out, s.g.gamma, s.cubic, p, s.g.h0, width, &s.state->entropy, s.charges,
                                         &s.state->internal, &s.state->energy, stream);
    }
    publish_results(frame, stream, forces);
}

GFN1::GFN1(GFN1&&) noexcept = default;
GFN1::~GFN1() = default;
void GFN1::set_electric_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("GFN1: electric field components must be finite");
    if (field == electric_field_)
        return;
    electric_field_ = field;
    clear_results_();
    invalidate_results();
    mutable_scc_iterations_() = 0;
    electron_count_ = entropy_ = scc_residual_ = 0;
}
void GFN1::require_changeable_() const
{
    if (work_)
        throw std::logic_error("GFN1: set the SCC controls before build; the device graph holds their values");
}
void GFN1::build(const BuildContext& ctx)
{
    invalidate_results();
    auto workspace = std::make_unique<internal::Gfn1Workspace>();
    workspace->prepare(ctx, *this);
    work_ = std::move(workspace);
}
void GFN1::upload_geometry(std::span<const Position> positions, double angstrom_per_unit)
{
    work_->upload(positions, angstrom_per_unit);
}

void GFN1::launch(const LaunchContext& ctx)
{
    invalidate_results();
    if (!ctx.runtime.md.pair_list)
        throw std::logic_error("GFN1: register a NeighborList spanning the molecule");
    std::ranges::copy(electric_field_, work_->s.g.field.x);
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime, ctx.frame);
    work_->evaluate(scope.frame(), ctx.runtime.host_box, *ctx.runtime.md.pair_list,
                    static_cast<cudaStream_t>(ctx.runtime.stream), ctx.forces_requested);
    scope.publish();
}
void GFN1::destroy(const DestroyContext& ctx)
{
    if (work_)
        work_->loop.release(ctx);
    work_.reset();
}

} // namespace ATV::cuda::semiempirical
