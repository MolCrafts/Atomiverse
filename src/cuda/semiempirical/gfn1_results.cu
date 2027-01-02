/// @file cuda/semiempirical/gfn1_results.cu
/// @brief Validate and publish a completed GFN1 evaluation.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "gfn1_workspace.cuh"
#include <atomiverse/cuda/device/compat/cuda/functional.h>

namespace ATV::cuda::semiempirical
{
using gfn1::State;
using gfn1::System;
using gfn1::Vec;
namespace
{
// dA/dR [Hartree/Bohr] to force [eV/Å].
constexpr double kForceScale = -units::kHartreePerBohrInEvPerAngstrom;
__global__ void site_symmetries(System s)
{
    const int i = blockIdx.x;
    using Bounds = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Bounds::TempStorage tmp;
    __shared__ cpu::semiempirical::internal::Gfn1Symmetry symmetry;
    for (int k = 0; k < 3; ++k)
    {
        double lo = HUGE_VAL;
        double hi = -HUGE_VAL;
        for (int j = threadIdx.x; j < s.atoms; j += blockDim.x)
        {
            lo = fmin(lo, s.xyz[j].x[k]);
            hi = fmax(hi, s.xyz[j].x[k]);
        }
        lo = Bounds(tmp).Reduce(lo, ::cuda::minimum<>{});
        __syncthreads();
        hi = Bounds(tmp).Reduce(hi, ::cuda::maximum<>{});
        if (!threadIdx.x)
            symmetry.center[k] = 0.5 * (lo + hi);
        __syncthreads();
    }
    unsigned row = 0;
    for (int slot = threadIdx.x; slot < s.atoms; slot += blockDim.x)
    {
        const int j = s.g.partner(i, slot, s.atoms);
        if (s.z[i] == s.z[j])
            row |= symmetry.matches(s.xyz[i].x, s.xyz[j].x);
    }
    using Masks = cub::BlockReduce<unsigned, kDefaultBlock>;
    __shared__ Masks::TempStorage masks;
    row = Masks(masks).Reduce(row, [](unsigned a, unsigned b) { return a | b; });
    if (!threadIdx.x)
    {
        if (!i)
            s.state->symmetry = symmetry;
        atomicOr(&s.state->rejected, ~row);
    }
}
__global__ void validate(System s, bool forces)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n)
        return;
    // The energy-weighted density has consumed the spectrum in Hartree.
    // Publish levels in the energy unit of the fitted parameters.
    if (!s.g.ipea.count)
    {
        s.eps[i] *= 1. / cpu::semiempirical::basis_data::kXtbEvInHartree;
        if (!isfinite(s.eps[i]))
            atomicCAS(&s.state->error, 0, -3);
    }
    if (!isfinite(s.occ[i]) || !isfinite(s.state->energy + s.state->nuclear) ||
        (i < s.atoms &&
         (!isfinite(s.charges[i]) ||
          (forces && (!isfinite(s.grad[i].x[0]) || !isfinite(s.grad[i].x[1]) || !isfinite(s.grad[i].x[2]))))))
        atomicCAS(&s.state->error, 0, -3);
}
__global__ void publish(System s, Frame f, bool forces)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The workspace resets on every launch. The parent fault survives
    // later evaluations and prevents integration and host publication.
    if (s.state->error)
    {
        if (!i)
        {
            atomicCAS(&f.force_fault->scc_status, 0, s.state->error);
            raise_force_fault(f.force_fault, ForceFault::kScc, -1);
        }
        return;
    }
    if (i >= s.atoms)
        return;
    if (!i)
        f.scalars->energy += (s.state->energy + s.state->nuclear) * units::kHartreeInEv;
    if (f.atoms.charge)
        f.atoms.charge[i] = s.charges[i];
    if (forces)
    {
        s.state->symmetry.project(~s.state->rejected, s.xyz[i].x, s.grad[i].x);
        add_force_owned(f.atoms.fx, i, kForceScale * s.grad[i].x[0], f.force_fault);
        add_force_owned(f.atoms.fy, i, kForceScale * s.grad[i].x[1], f.force_fault);
        add_force_owned(f.atoms.fz, i, kForceScale * s.grad[i].x[2], f.force_fault);
    }
}
} // namespace

void internal::Gfn1Workspace::publish_results(Frame frame, cudaStream_t stream, bool forces) const
{
    if (forces)
    {
        site_symmetries<<<s.atoms, kDefaultBlock, 0, stream>>>(s);
        gradient(stream);
    }
    validate<<<grid_size(s.n), kDefaultBlock, 0, stream>>>(s, forces);
    publish<<<grid_size(s.atoms), kDefaultBlock, 0, stream>>>(s, frame, forces);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void internal::Gfn1Workspace::retrieve(State& state, std::vector<double>& charges, std::span<double> forces) const
{
    ATV_CUDA_CHECK(cudaMemcpy(&state, s.state, sizeof(state), cudaMemcpyDeviceToHost));
    charges.resize(s.atoms);
    ATV_CUDA_CHECK(cudaMemcpy(charges.data(), s.charges, s.atoms * sizeof(double), cudaMemcpyDeviceToHost));
    if (!forces.empty())
    {
        static_assert(sizeof(Vec) == 3 * sizeof(double));
        ATV_CUDA_CHECK(cudaMemcpy(forces.data(), s.grad, s.atoms * sizeof(Vec), cudaMemcpyDeviceToHost));
        for (double& component : forces)
            component *= kForceScale;
    }
}
void GFN1::on_retrieve(const BuildContext& ctx)
{
    clear_results_();
    State st;

    work_->retrieve(st, mutable_charges_(), mutable_standalone_forces_());
    retrieve_orbitals_();
    set_energy_ev_((st.energy + st.nuclear) * units::kHartreeInEv);
    internal_energy_ = (st.internal + st.nuclear) * units::kHartreeInEv;
    entropy_ = st.entropy;
    electron_count_ = st.trace;
    mutable_scc_iterations_() = st.iterations;
    scc_residual_ = st.metrics.residual;
    accept_results_(ctx);
}
} // namespace ATV::cuda::semiempirical
