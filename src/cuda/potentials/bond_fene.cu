/// @file src/cuda/potentials/bond_fene.cu
/// @brief CUDA BondFene — Kremer–Grest, same `fene_term` as the CPU bond.

#include "atomiverse/core/fene.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda
{
namespace kernels
{
namespace
{

__global__ __launch_bounds__(ATV::cuda::kDefaultBlock, 4) void fene_bond_k(
    const pos_t* __restrict__ x, const pos_t* __restrict__ y, const pos_t* __restrict__ z, const pos_t* __restrict__ xc,
    const pos_t* __restrict__ yc, const pos_t* __restrict__ zc, fixed_t* __restrict__ fx, fixed_t* __restrict__ fy,
    fixed_t* __restrict__ fz, ForceFault* fault, EnergyTerm energy, acc_t* __restrict__ stress,
    const int* __restrict__ bi, const int* __restrict__ bj, const int* __restrict__ bt, const force_t* __restrict__ K,
    const force_t* __restrict__ R0, int n_types, cuda::Box box_arg, int n_bonds, const int* __restrict__ live)
{
    const auto box = box_arg.current().as<mixed_t>();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    acc_t v = 0;
    acc_t my_v[6] = {};
    DeferredForceAdds<6> adds;

    if (idx < n_bonds && idx < *live)
    {
        int i = bi[idx];
        int j = bj[idx];
        int t = bt[idx];
        // A rounded endpoint shifts the steep spring energy by F times the
        // lost displacement. Reconstruct both sites before differencing.
        mixed_t dx = load_position(x, xc, j) - load_position(x, xc, i);
        mixed_t dy = load_position(y, yc, j) - load_position(y, yc, i);
        mixed_t dz = load_position(z, zc, j) - load_position(z, zc, i);
        box.min_image(dx, dy, dz);
        const mixed_t r = sqrt(dx * dx + dy * dy + dz * dz);

        const bool typed = t >= 0 && t < n_types;
        const FeneTerm<mixed_t> term = typed ? fene_term<mixed_t>(r, K[t], R0[t]) : FeneTerm<mixed_t>{0, 0, true};
        if (!typed || term.overstretched)
        {
            raise_force_fault(fault, ForceFault::kBond, i);
        }
        else
        {
            v = static_cast<acc_t>(term.energy);
            // `dx` is r_j - r_i, so fpair * dx is the force on j.
            const force_t f_x = static_cast<force_t>(term.fpair) * static_cast<force_t>(dx);
            const force_t f_y = static_cast<force_t>(term.fpair) * static_cast<force_t>(dy);
            const force_t f_z = static_cast<force_t>(term.fpair) * static_cast<force_t>(dz);
            adds.add(0, fx, j, f_x, fault);
            adds.add(1, fy, j, f_y, fault);
            adds.add(2, fz, j, f_z, fault);
            adds.add(3, fx, i, -f_x, fault);
            adds.add(4, fy, i, -f_y, fault);
            adds.add(5, fz, i, -f_z, fault);
            my_v[0] = static_cast<acc_t>(dx * f_x);
            my_v[1] = static_cast<acc_t>(dy * f_y);
            my_v[2] = static_cast<acc_t>(dz * f_z);
            my_v[3] = static_cast<acc_t>(dx * f_y);
            my_v[4] = static_cast<acc_t>(dx * f_z);
            my_v[5] = static_cast<acc_t>(dy * f_z);
        }
    }

    ::cuda::std::array<acc_t, 7> my_vals = {v, my_v[0], my_v[1], my_v[2], my_v[3], my_v[4], my_v[5]};
    // Null energy/stress: the step has no eflag/vflag. The pointers are
    // uniform, so skipping the collective is safe.
    if (energy || stress != nullptr)
    {
        using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, 7>, kDefaultBlock>;
        __shared__ Reduce::TempStorage reduction;
        const auto out = Reduce(reduction).Reduce(my_vals, SumComponents<acc_t, 7>{});
        if (threadIdx.x == 0)
        {
            if (energy)
                energy.add(out[0]);
            if (stress != nullptr)
            {
#pragma unroll
                for (int c = 0; c < 6; ++c)
                    atomicAdd(&stress[c], out[c + 1]);
            }
        }
    }
    adds.check(fault);
}

} // namespace
} // namespace kernels

struct BondFene::State
{
    force_t* d_K = nullptr;
    force_t* d_R0 = nullptr;
    int n_types = 0;
};

BondFene::BondFene(std::vector<double> K, std::vector<double> R0)
    : K_(std::move(K)), R0_(std::move(R0)), state_(std::make_unique<State>())
{
    if (K_.size() != R0_.size() || K_.empty())
        throw std::invalid_argument("BondFene: K and R0 must match and be non-empty");
    for (std::size_t t = 0; t < K_.size(); ++t)
    {
        if (!(K_[t] > 0.0) || !(R0_[t] > 0.0))
            throw std::invalid_argument("BondFene: K and R0 must be > 0");
    }
}

BondFene::~BondFene() = default;
BondFene::BondFene(BondFene&&) noexcept = default;
BondFene& BondFene::operator=(BondFene&&) noexcept = default;

void BondFene::build(const BuildContext& /*ctx*/)
{
    int nt = static_cast<int>(K_.size());
    state_->n_types = nt;
    const std::vector<force_t> device_K(K_.begin(), K_.end());
    const std::vector<force_t> device_R0(R0_.begin(), R0_.end());
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->d_K, nt * sizeof(force_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->d_R0, nt * sizeof(force_t)));
    ATV_CUDA_CHECK(cudaMemcpy(state_->d_K, device_K.data(), nt * sizeof(force_t), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(state_->d_R0, device_R0.data(), nt * sizeof(force_t), cudaMemcpyHostToDevice));
}

void BondFene::compute(const LaunchContext& ctx)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    int nb = f.n_bonds();
    if (nb == 0)
        return;
    int block = kDefaultBlock;
    int grid = grid_size(nb);
    kernels::fene_bond_k<<<grid, block, 0, stream>>>(
        f.atoms.x, f.atoms.y, f.atoms.z, f.atoms.x_corr, f.atoms.y_corr, f.atoms.z_corr, f.atoms.fx, f.atoms.fy,
        f.atoms.fz, f.force_fault, energy_term(f.scalars, EnergyKind::Bond, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr, f.bonds.atomi, f.bonds.atomj, f.bonds.type, state_->d_K,
        state_->d_R0, state_->n_types, ctx.runtime.host_box, nb, f.bonds.n_bonds);
}

void BondFene::destroy(const DestroyContext& /*ctx*/)
{
    cudaFree(state_->d_K);
    cudaFree(state_->d_R0);
    *state_ = {};
}

} // namespace ATV::cuda
