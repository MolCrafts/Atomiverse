#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/potentials/bond_morse.cuh"

namespace ATV::cuda {
namespace {
__global__ void morse_k(Frame::Atoms a, BondList bonds, int count, int capacity,
                        const ATV::internal::BondMorseCoeff* __restrict__ rows,
                        std::size_t types, Box cell, ForceFault* fault,
                        bool forces, EnergyTerm energy, acc_t* stress) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<acc_t, 7> sums{};
    DeferredForceAdds<6> adds;
    if (idx < count && idx < *bonds.n_bonds) {
        const int i = bonds.atomi[idx], j = bonds.atomj[idx],
                  t = bonds.type[idx];
        if (i < 0 || i >= capacity || j < 0 || j >= capacity || t < 0
            || t >= types) {
            raise_force_fault(fault, ForceFault::kMorseInvalid, i);
        } else {
            const auto& c = rows[t];
            mixed_t dx = load_position(a.x, a.x_corr, i)
                         - load_position(a.x, a.x_corr, j);
            mixed_t dy = load_position(a.y, a.y_corr, i)
                         - load_position(a.y, a.y_corr, j);
            mixed_t dz = load_position(a.z, a.z_corr, i)
                         - load_position(a.z, a.z_corr, j);
            cell.current().as<mixed_t>().min_image(dx, dy, dz);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double q = exp(-c.alpha * (r - c.r0));
            const double u = 1 - q;
            if (!isfinite(r) || !isfinite(q)) {
                raise_force_fault(fault, ForceFault::kMorseInvalid, i);
            } else {
                if (energy)
                    sums[0] = c.depth * u * u;
                if ((forces || stress) && r > 0) {
                    const double factor = c.prefactor * u * q / r;
                    const double fx = factor * dx, fy = factor * dy,
                                 fz = factor * dz;
                    if (forces) {
                        adds.add(0, a.fx, i, fx, fault);
                        adds.add(1, a.fy, i, fy, fault);
                        adds.add(2, a.fz, i, fz, fault);
                        adds.add(3, a.fx, j, -fx, fault);
                        adds.add(4, a.fy, j, -fy, fault);
                        adds.add(5, a.fz, j, -fz, fault);
                    }
                    if (stress) {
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
    }
    // Inactive lanes still participate. Energy-only steps need one scalar.
    if (stress) {
        using Reduce =
            cub::BlockReduce<::cuda::std::array<acc_t, 7>, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage storage;
        const auto out =
            Reduce(storage).Reduce(sums, SumComponents<acc_t, 7>{});
        if (threadIdx.x == 0) {
            if (energy)
                energy.add(out[0]);
            for (int k = 0; k < 6; ++k)
                atomicAdd(stress + k, out[k + 1]);
        }
    } else if (energy) {
        using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage storage;
        const auto out = Reduce(storage).Sum(sums[0]);
        if (threadIdx.x == 0)
            energy.add(out);
    }
    adds.check(fault);
}
} // namespace

BondMorse::BondMorse(std::vector<double> D0, std::vector<double> alpha,
                     std::vector<double> r0) {
    ATV::internal::prepare_bond_morse(coeffs_, D0, alpha, r0);
}

void BondMorse::build(const BuildContext&) {
    const auto bytes = coeffs_.size() * sizeof(Row);
    ATV_CUDA_CHECK(device_malloc(&rows_, bytes));
    ATV_CUDA_CHECK(
        cudaMemcpy(rows_, coeffs_.data(), bytes, cudaMemcpyHostToDevice));
}

void BondMorse::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (!f.n_bonds())
        return;
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    morse_k<<<grid_size(f.n_bonds()), kDefaultBlock, 0, stream>>>(
        f.atoms, f.bonds, f.n_bonds(), f.capacity(), rows_, coeffs_.size(),
        ctx.runtime.host_box, f.force_fault, ctx.forces_requested,
        energy_term(f.scalars, EnergyKind::Bond, ctx.energy_requested),
        ctx.stress_requested ? f.scalars->stress : nullptr);
}

void BondMorse::destroy(const DestroyContext&) {
    cudaFree(rows_);
    rows_ = nullptr;
}
} // namespace ATV::cuda
