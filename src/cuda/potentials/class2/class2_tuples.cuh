/// @file cuda/potentials/class2/class2_tuples.cuh
/// @brief One kernel for every class2 bonded style: each thread evaluates
///        one tuple through `potentials::class2::Tuple<Row>` (the legs and
///        the law the CPU styles use) and the block reduces energy and the
///        six virial components.
///
/// Rows are looked up by the raw topology type ID through a dense map built
/// at build(). A degenerate tuple (NaN energy) writes a NaN force on its
/// first atom, which raises the frame's force fault for that row.
#pragma once

#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/potentials/class2/terms.h"

#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/std/array.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): every file that includes it compiles its own kernels.
namespace
{

/// @brief Device tuple columns of one style: atoms in tuple order and the
///        topology type.
template <class Row>
struct TupleArrays
{
    const int* atom[potentials::class2::Tuple<Row>::kAtoms];
    const int* type;
    int count;       ///< Reserved tuples (host bound of the launch).
    const int* live; ///< Device count of the live tuples (<= count).
};

template <class Row>
__global__ __launch_bounds__(kDefaultBlock) void class2_tuples_k(
    TupleArrays<Row> tuples, const Row* __restrict__ rows, const int* __restrict__ row_of, const pos_t* __restrict__ x,
    const pos_t* __restrict__ y, const pos_t* __restrict__ z, fixed_t* __restrict__ fx, fixed_t* __restrict__ fy,
    fixed_t* __restrict__ fz, ForceFault* fault, EnergyTerm energy, acc_t* __restrict__ stress, Box box_arg)
{
    using T = potentials::class2::Tuple<Row>;
    using potentials::class2::Vec;
    constexpr int A = T::kAtoms;
    constexpr int L = T::kLegs;
    const Box box = box_arg.current();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Tail lanes contribute zero and still join the block reduction.
    ::cuda::std::array<acc_t, 7> sums{};
    DeferredForceAdds<3 * A> adds;
    if (idx < tuples.count && idx < *tuples.live)
    {
        int atom[A];
#pragma unroll
        for (int k = 0; k < A; ++k)
            atom[k] = tuples.atom[k][idx];
        Vec leg[L];
#pragma unroll
        for (int l = 0; l < L; ++l)
        {
            const int i = atom[T::end(l)];
            const int j = atom[T::near(l)];
            double dx = static_cast<double>(x[i]) - static_cast<double>(x[j]);
            double dy = static_cast<double>(y[i]) - static_cast<double>(y[j]);
            double dz = static_cast<double>(z[i]) - static_cast<double>(z[j]);
            box.min_image(dx, dy, dz);
            leg[l] = {dx, dy, dz};
        }
        const auto term = T::eval(rows[row_of[tuples.type[idx]]], leg);
        Vec force[A] = {};
        if (potentials::class2::finite(term.energy))
        {
            sums[0] = acc_t(term.energy);
#pragma unroll
            for (int l = 0; l < L; ++l)
            {
                const Vec d = leg[l];
                const Vec f = term.f[l];
                force[T::end(l)] = force[T::end(l)] + f;
                force[T::near(l)] = force[T::near(l)] - f;
                sums[1] += static_cast<acc_t>(d.x * f.x);
                sums[2] += static_cast<acc_t>(d.y * f.y);
                sums[3] += static_cast<acc_t>(d.z * f.z);
                sums[4] += static_cast<acc_t>(d.x * f.y);
                sums[5] += static_cast<acc_t>(d.x * f.z);
                sums[6] += static_cast<acc_t>(d.y * f.z);
            }
        }
        else
        {
            force[0].x = potentials::class2::kNaN;
        }
#pragma unroll
        for (int k = 0; k < A; ++k)
        {
            adds.add(3 * k, fx, atom[k], force[k].x, fault);
            adds.add(3 * k + 1, fy, atom[k], force[k].y, fault);
            adds.add(3 * k + 2, fz, atom[k], force[k].z, fault);
        }
    }
    // Null energy/stress: no eflag/vflag this step; uniform across the block.
    if (energy || stress != nullptr)
    {
        using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, 7>, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage reduction;
        const auto out = Reduce(reduction).Reduce(sums, SumComponents<acc_t, 7>{});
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

/// @brief Device coefficient rows and type map of one class2 style.
template <class Row>
class Class2Tuples
{
  public:
    Class2Tuples() = default;
    Class2Tuples(const Class2Tuples&) = delete;
    Class2Tuples& operator=(const Class2Tuples&) = delete;
    ~Class2Tuples() { release(); }

    /// @brief Upload the rows and map every tuple type onto its row; refuse
    ///        a tuple type without one. Setup only (one D2H copy).
    void build(const std::vector<Row>& rows, const TupleArrays<Row>& tuples, const std::string& style)
    {
        release();
        std::vector<int> types(static_cast<std::size_t>(tuples.count));
        if (tuples.count)
            ATV_CUDA_CHECK(cudaMemcpy(types.data(), tuples.type, sizeof(int) * types.size(), cudaMemcpyDeviceToHost));
        int span = 0;
        for (const Row& r : rows)
            span = std::max(span, r.type_id + 1);
        std::vector<int> row_of(static_cast<std::size_t>(span), -1);
        for (std::size_t k = 0; k < rows.size(); ++k)
            row_of[static_cast<std::size_t>(rows[k].type_id)] = static_cast<int>(k);
        for (int t : types)
        {
            if (t < 0 || t >= span || row_of[static_cast<std::size_t>(t)] < 0)
                throw std::invalid_argument(style + ": supply coefficients for topology type " + std::to_string(t));
        }
        if (rows.empty())
            return;
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&rows_, sizeof(Row) * rows.size()));
        ATV_CUDA_CHECK(cudaMemcpy(rows_, rows.data(), sizeof(Row) * rows.size(), cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&row_of_, sizeof(int) * row_of.size()));
        ATV_CUDA_CHECK(cudaMemcpy(row_of_, row_of.data(), sizeof(int) * row_of.size(), cudaMemcpyHostToDevice));
    }

    /// @brief Enqueue the tuple kernel into `kind`'s energy term.
    void launch(const LaunchContext& ctx, const TupleArrays<Row>& tuples, EnergyKind kind) const
    {
        if (tuples.count == 0)
            return;
        auto& f = ctx.frame;
        class2_tuples_k<Row>
            <<<grid_size(tuples.count), kDefaultBlock, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
                tuples, rows_, row_of_, f.atoms.x, f.atoms.y, f.atoms.z, f.atoms.fx, f.atoms.fy, f.atoms.fz,
                f.force_fault, energy_term(f.scalars, kind, ctx.energy_requested),
                ctx.stress_requested ? &f.scalars->stress[0] : nullptr, ctx.runtime.host_box);
    }

    void release()
    {
        cudaFree(rows_);
        cudaFree(row_of_);
        rows_ = nullptr;
        row_of_ = nullptr;
    }

  private:
    Row* rows_ = nullptr;
    int* row_of_ = nullptr;
};

} // namespace
} // namespace ATV::cuda::internal
