#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/potentials/bond_fene_expand.cuh"
#include <spdlog/spdlog.h>

namespace ATV::cuda
{
namespace
{
__global__ void fene_expand_k(Frame::Atoms a, BondList bonds, int count, int capacity,
                              const ATV::internal::FeneExpandCoeff* __restrict__ rows, int types, Box cell,
                              ForceFault* fault, int* clamped, EnergyTerm energy, acc_t* stress)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<acc_t, 7> sums{};
    DeferredForceAdds<6> adds;
    if (idx < count && idx < *bonds.n_bonds)
    {
        const int i = bonds.atomi[idx];
        const int j = bonds.atomj[idx];
        const int t = bonds.type[idx];
        if (i < 0 || i >= capacity || j < 0 || j >= capacity || t < 0 || t >= types)
        {
            raise_force_fault(fault, ForceFault::kFeneExpandInvalid, i);
        }
        else
        {
            const auto& c = rows[t];
            mixed_t dx = load_position(a.x, a.x_corr, i) - load_position(a.x, a.x_corr, j);
            mixed_t dy = load_position(a.y, a.y_corr, i) - load_position(a.y, a.y_corr, j);
            mixed_t dz = load_position(a.z, a.z_corr, i) - load_position(a.z, a.z_corr, j);
            cell.current().as<mixed_t>().min_image(dx, dy, dz);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double s = r - c.delta;
            if (!isfinite(r) || r == 0 || s == 0)
            {
                raise_force_fault(fault, ForceFault::kFeneExpandInvalid, i);
            }
            else if (fabs(s) >= c.max_extension)
            {
                raise_force_fault(fault, ForceFault::kFeneExpandStretch, i);
            }
            else
            {
                // Clamp the denominator, preserving the signed force even where
                // energy is constant.
                const double s2 = s * s;
                double q = 1 - s2 * c.inv_r02;
                if (q < 0.1)
                {
                    atomicExch(clamped, 1);
                    q = 0.1;
                }
                if (energy)
                    sums[0] = c.spring * log(q);
                double radial = -c.k * s / q;
                if (c.four_eps != 0 && s2 < c.cutoff2)
                {
                    const double ratio = c.sigma2 / s2;
                    const double b = ratio * ratio * ratio;
                    if (energy)
                        sums[0] += c.four_eps * (b * (b - 1) + 0.25);
                    radial += 12 * c.four_eps * b * (b - 0.5) / s;
                }
                const double factor = radial / r;
                // Keep the projection in double through fixed-point scaling.
                const double fx = factor * dx;
                const double fy = factor * dy;
                const double fz = factor * dz;
                adds.add(0, a.fx, i, fx, fault);
                adds.add(1, a.fy, i, fy, fault);
                adds.add(2, a.fz, i, fz, fault);
                adds.add(3, a.fx, j, -fx, fault);
                adds.add(4, a.fy, j, -fy, fault);
                adds.add(5, a.fz, j, -fz, fault);
                if (stress)
                {
                    sums[1] = dx * fx;
                    sums[2] = dy * fy;
                    sums[3] = dz * fz;
                    sums[4] = dx * fy;
                    sums[5] = dx * fz;
                    sums[6] = dy * fz;
                }
            }
        }
    }
    // Inactive lanes still participate. Energy-only steps need one scalar.
    if (stress)
    {
        using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, 7>, kDefaultBlock>;
        __shared__ Reduce::TempStorage storage;
        const auto out = Reduce(storage).Reduce(sums, SumComponents<acc_t, 7>{});
        if (threadIdx.x == 0)
        {
            if (energy)
                energy.add(out[0]);
            for (int k = 0; k < 6; ++k)
                atomicAdd(stress + k, out[k + 1]);
        }
    }
    else if (energy)
    {
        using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
        __shared__ Reduce::TempStorage storage;
        const auto out = Reduce(storage).Sum(sums[0]);
        if (threadIdx.x == 0)
            energy.add(out);
    }
    adds.check(fault);
}
} // namespace

BondFeneExpand::BondFeneExpand(const std::vector<double>& K, const std::vector<double>& R0,
                               const std::vector<double>& epsilon, const std::vector<double>& sigma,
                               const std::vector<double>& delta)
{
    ATV::internal::prepare_fene_expand(coeffs_, K, R0, epsilon, sigma, delta);
}

void BondFeneExpand::build(const BuildContext& /*ctx*/)
{
    const auto bytes = coeffs_.size() * sizeof(Row);
    ATV_CUDA_CHECK(device_malloc(&rows_, bytes));
    ATV_CUDA_CHECK(cudaMemcpy(rows_, coeffs_.data(), bytes, cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(device_malloc(&clamped_, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(clamped_, 0, sizeof(int)));
}

void BondFeneExpand::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (!f.n_bonds())
        return;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    fene_expand_k<<<grid_size(f.n_bonds()), kDefaultBlock, 0, stream>>>(
        f.atoms, f.bonds, f.n_bonds(), f.capacity(), rows_, static_cast<int>(coeffs_.size()), ctx.runtime.host_box,
        f.force_fault, clamped_, energy_term(f.scalars, EnergyKind::Bond, ctx.energy_requested),
        ctx.stress_requested ? f.scalars->stress : nullptr);
}

void BondFeneExpand::on_retrieve(const BuildContext& /*ctx*/)
{
    int clamped = 0;
    ATV_CUDA_CHECK(cudaMemcpy(&clamped, clamped_, sizeof(int), cudaMemcpyDeviceToHost));
    if (clamped)
        spdlog::warn("BondFeneExpand: stretched bond, clamping q to 0.1");
}

void BondFeneExpand::destroy(const DestroyContext& /*ctx*/)
{
    cudaFree(rows_);
    cudaFree(clamped_);
    rows_ = nullptr;
    clamped_ = nullptr;
}
} // namespace ATV::cuda
