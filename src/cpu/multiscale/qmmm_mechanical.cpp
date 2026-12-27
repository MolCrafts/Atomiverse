/// @file src/cpu/multiscale/qmmm_mechanical.cpp
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <stdexcept>
#include <tuple>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/driver/runtime.h"

namespace ATV {
namespace cpu {

QmmmMechanical::QmmmMechanical(std::vector<LJTypeCoeff> cross_lj,
                               double lj_cutoff)
    : vdw_(std::move(cross_lj), lj_cutoff) {}

void QmmmMechanical::build(const BuildContext& ctx) {
    if (ctx.runtime.exec.runtime && ctx.runtime.exec.runtime->stress_consumed())
        throw std::runtime_error(
            "QmmmMechanical provides no cell virial. Use a fixed cell without "
            "pressure or stress criteria.");
    sub_.image_molecule = true;
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1,
               /*require_embedding=*/false);
}

void QmmmMechanical::launch(const LaunchContext& ctx) {
    sub_.launch(ctx, e_qm_);
    std::tie(e_vdw_, e_coul_) =
        vdw_.cross(ctx.frame, sub_.qm_rows(),
                   ctx.forces_requested && ctx.runtime.exec.forces_requested,
                   ctx.runtime.units.coulomb_constant());
    ctx.frame.meta.get(kEnergy) += last_mm_energy();
}

} // namespace cpu
} // namespace ATV
