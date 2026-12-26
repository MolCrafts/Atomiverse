/// @file src/cpu/multiscale/qmmm_mechanical.cpp
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <tuple>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"

namespace ATV {
namespace cpu {

QmmmMechanical::QmmmMechanical(std::vector<LJTypeCoeff> cross_lj,
                               double lj_cutoff)
    : vdw_(std::move(cross_lj), lj_cutoff) {}

void QmmmMechanical::build(const BuildContext& ctx) {
    // Any QmEngine; embedding never required.
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1,
               /*require_embedding=*/false);
}

void QmmmMechanical::launch(const LaunchContext& ctx) {
    sub_.launch(ctx, e_qm_);
    std::tie(e_vdw_, e_coul_) =
        vdw_.cross(ctx.frame, sub_.qm_rows(),
                   ctx.forces_requested && ctx.runtime.exec.forces_requested,
                   ctx.runtime.units.coulomb_constant());
    ctx.frame.meta.get(kEnergy) += e_vdw_ + e_coul_;
    // Classical terms are not electronic.
}

} // namespace cpu
} // namespace ATV
