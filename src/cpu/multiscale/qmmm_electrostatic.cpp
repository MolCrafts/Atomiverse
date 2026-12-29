/// @file src/cpu/multiscale/qmmm_electrostatic.cpp
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/component/owned_range.h"

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu
{

QmmmElectrostatic::QmmmElectrostatic(const std::vector<LJTypeCoeff>& cross_lj, double lj_cutoff, double embed_cutoff)
    : vdw_(cross_lj, lj_cutoff)
{
    sub_.set_embed_cutoff(embed_cutoff);
}

void QmmmElectrostatic::build(const BuildContext& ctx)
{
    sub_.set_image_molecule(true);
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1);
}

void QmmmElectrostatic::launch(const LaunchContext& ctx)
{
    sub_.launch(ctx, e_qm_);
    e_vdw_ = vdw_.launch(ctx, sub_.qm_rows(), ctx.forces_requested);
    ctx.frame.meta.get(kEnergy) += e_vdw_;
    // VdW is classical cross term — not counted in kEnergyElectronic.
}

} // namespace ATV::cpu
