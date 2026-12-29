/// @file cuda/dynamics/fix_addforce.cu
/// @brief Constant added force, with its energy from unwrapped coordinates in
///        an orthorhombic cell.
#include "atomiverse/cuda/dynamics/fix_addforce.cuh"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md
{
namespace
{

__global__ void addforce_k(Frame::Atoms a, int n, Box box_arg, int type_id, double fx, double fy, double fz,
                           ForceFault* fault, bool forces, acc_t* energy)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t u = 0;
    if (i < n && a.type[i] == type_id)
    {
        if (forces)
        {
            add_force_owned(a.fx, i, fx, fault);
            add_force_owned(a.fy, i, fy, fault);
            add_force_owned(a.fz, i, fz, fault);
        }
        if (energy)
        {
            const Box box = box_arg.current();
            const ImageInt* image = a.image + 3 * i;
            const acc_t x = load_position(a.x, a.x_corr, i) + static_cast<acc_t>(image[0]) * box.cell[0];
            const acc_t y = load_position(a.y, a.y_corr, i) + static_cast<acc_t>(image[1]) * box.cell[4];
            const acc_t z = load_position(a.z, a.z_corr, i) + static_cast<acc_t>(image[2]) * box.cell[8];
            u = -(fx * x + fy * y + fz * z);
        }
    }
    // All lanes participate, including unmatched types and the partial block.
    if (energy)
    {
        using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
        __shared__ Reduce::TempStorage storage;
        const acc_t sum = Reduce(storage).Sum(u);
        if (threadIdx.x == 0)
            atomicAdd(energy, sum);
    }
}

} // namespace

std::uint64_t FixAddForce::graph_epoch() const { return revision_.observe(Fx_, Fy_, Fz_, type_id_); }

void FixAddForce::build(const BuildContext& ctx)
{
    if (!ctx.runtime.host_box.ortho)
        throw std::runtime_error("cuda::md::FixAddForce requires an orthorhombic box");
    if (ctx.frame.n_local() && !ctx.frame.atoms.type)
    {
        throw std::invalid_argument(std::string("cuda::md::FixAddForce requires atom types. ") +
                                    atom_field_how_to("type"));
    }
}

void FixAddForce::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (has_input_change(changes, InputChange::Cell))
        build(ctx);
}

void FixAddForce::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = f.n_local();
    if (!n || (!ctx.forces_requested && !ctx.energy_requested))
        return;
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    addforce_k<<<grid_size(n), kDefaultBlock, 0, stream>>>(f.atoms, n, ctx.runtime.host_box, type_id_, Fx_, Fy_, Fz_,
                                                           f.force_fault, ctx.forces_requested,
                                                           ctx.energy_requested ? &f.scalars->energy : nullptr);
}

} // namespace ATV::cuda::md
