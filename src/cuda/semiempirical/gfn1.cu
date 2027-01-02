/// @file cuda/semiempirical/gfn1.cu
/// @brief GFN1 lifecycle and order of device stages.
#include "atomiverse/core/unit_constants.h"
#include "gfn1_workspace.cuh"
#include <stdexcept>

namespace ATV::cuda::semiempirical
{
void GFN1::Workspace::evaluate(Frame frame, const Box& box, cudaStream_t stream, bool forces, double kelvin)
{
    if (!scc || !filling)
        throw std::logic_error("GFN1: evaluate before the loop is captured");
    const auto& interactions = *scc;
    ATV_CUDA_CHECK(cudaMemsetAsync(s.state, 0, sizeof(gfn1::State), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.q, 0, 2 * s.atoms * sizeof(double), stream));
    geometry(frame, box, stream);
    orthogonalize(stream);
    loop.solve(stream);
    interactions.electronic_energy(s.out, s.g.gamma, s.cubic, p, s.g.h0,
                                   kelvin * units::kB_ev_per_k * units::kEvInHartree, &s.state->entropy, s.charges,
                                   &s.state->internal, &s.state->energy, stream);
    publish_results(frame, stream, forces);
}

GFN1::GFN1(GFN1&&) noexcept = default;
GFN1::~GFN1() = default;
void GFN1::require_changeable_() const
{
    if (work_)
        throw std::logic_error("GFN1: set the SCC controls before build; the device graph holds their values");
}
void GFN1::build(const BuildContext& ctx)
{
    invalidate_results();
    auto workspace = std::make_unique<Workspace>();
    workspace->prepare(ctx, *this);
    work_ = std::move(workspace);
}
void GFN1::upload_geometry(std::span<const Position> positions, double angstrom_per_unit)
{
    auto& s = work_->s;
    s.input = work_->allocate(positions.size(), positions.data());
    s.input_to_bohr = angstrom_per_unit * units::kAngstromInBohr;
}

void GFN1::launch(const LaunchContext& ctx)
{
    invalidate_results();
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime, ctx.frame);
    work_->evaluate(scope.frame(), ctx.runtime.host_box, static_cast<cudaStream_t>(ctx.runtime.stream),
                    ctx.forces_requested, electronic_temperature_);
    scope.publish();
}

void GFN1::destroy(const DestroyContext& ctx)
{
    if (work_)
        work_->loop.release(ctx);
    work_.reset();
}
} // namespace ATV::cuda::semiempirical
