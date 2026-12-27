/// @file src/cpu/multiscale/qmmm_mechanical.cpp
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <cmath>
#include <stdexcept>
#include <tuple>

#include "atomiverse/core/frame_schema.h"

namespace ATV {
namespace cpu {

namespace {
// Check every site before preparing the QM geometry or pruning distant pairs.
void require_finite_inputs(const Frame& frame) {
    const int n = frame.nlocal();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_charge}) {
        const auto values = frame.span(key);
        for (LocalInt row = 0; row < n; ++row)
            if (!std::isfinite(values[row]))
                throw std::invalid_argument(
                    "QmmmMechanical: atoms." + std::string(key.key)
                    + " must be finite at row " + std::to_string(row));
    }
}
} // namespace

QmmmMechanical::QmmmMechanical(std::vector<LJTypeCoeff> cross_lj,
                               double lj_cutoff)
    : vdw_(std::move(cross_lj), lj_cutoff) {}

void QmmmMechanical::build(const BuildContext& ctx) {
    require_finite_inputs(ctx.frame);
    sub_.image_molecule = true;
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1,
               /*require_embedding=*/false);
}

void QmmmMechanical::launch(const LaunchContext& ctx) {
    require_finite_inputs(ctx.frame);
    sub_.launch(ctx, e_qm_);
    std::tie(e_vdw_, e_coul_) =
        vdw_.cross(ctx.frame, sub_.qm_rows(),
                   ctx.forces_requested && ctx.runtime.exec.forces_requested,
                   ctx.runtime.units.coulomb_constant());
    ctx.frame.meta.get(kEnergy) += last_mm_energy();
}

} // namespace cpu
} // namespace ATV
