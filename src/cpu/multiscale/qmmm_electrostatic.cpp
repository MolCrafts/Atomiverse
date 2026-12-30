/// @file src/cpu/multiscale/qmmm_electrostatic.cpp
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/driver/driver_node.h"
#include "atomiverse/cpu/driver/runtime.h"

namespace ATV::cpu
{

QmmmElectrostatic::QmmmElectrostatic(const std::vector<LJTypeCoeff>& cross_lj, double lj_cutoff, double embed_cutoff)
    : vdw_(cross_lj, lj_cutoff)
{
    sub_.set_embed_cutoff(embed_cutoff);
}

bool QmmmElectrostatic::trial_invariant() const
{
    const auto* node = dynamic_cast<const DriverNode*>(sub_.engine());
    return !reset_history_each_launch() && node != nullptr && node->trial_invariant();
}

void QmmmElectrostatic::build(const BuildContext& ctx)
{
    if (ctx.runtime.exec.runtime && ctx.runtime.exec.runtime->stress_consumed())
    {
        throw std::runtime_error("QmmmElectrostatic provides no cell virial. Use a fixed cell without "
                                 "pressure or stress criteria.");
    }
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
