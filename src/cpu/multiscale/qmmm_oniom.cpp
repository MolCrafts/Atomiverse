/// @file src/cpu/multiscale/qmmm_oniom.cpp
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/component/owned_range.h"

#include "atomiverse/core/frame_schema.h"

namespace ATV {
namespace cpu {

QmmmOniom::QmmmOniom(std::vector<LJTypeCoeff> low_lj, double cutoff,
                     bool with_coulomb)
    : low_(std::move(low_lj), cutoff, with_coulomb) {}

void QmmmOniom::build(const BuildContext& ctx) {
    const auto& atoms = ctx.frame.blocks.at("atoms");
    if (atoms.contains(kAtomQmIntermediate.key) != has_middle_engines())
        throw std::invalid_argument(
            "Supply atoms.qm_intermediate and set_middle_engines together");
    if (middle_) {
        auto& m = *middle_;
        if (!sub_.engine() || sub_.engine() == m.model.engine()
            || sub_.engine() == m.intermediate.engine())
            throw std::invalid_argument(
                "Call set_engine with a distinct high engine");
        m.validate();
        if (!atoms.contains(kAtomQm.key))
            throw std::invalid_argument(
                "Supply binary atoms.qm (column missing)");
        const auto s = ctx.frame.span(kAtomQm);
        const auto region = ctx.frame.span(kAtomQmIntermediate);
        bool any = false;
        for (std::size_t i = 0; i < ctx.frame.nlocal(); ++i) {
            if ((s[i] != 0 && s[i] != 1) || (region[i] != 0 && region[i] != 1)
                || s[i] > region[i])
                throw std::invalid_argument("Use binary masks with atoms.qm "
                                            "nested in atoms.qm_intermediate");
            any |= s[i] == 1;
        }
        if (!any)
            throw std::invalid_argument(
                "Select a nonempty atoms.qm inside atoms.qm_intermediate");
    }
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1,
               /*require_embedding=*/false);
    if (middle_) {
        for (auto* layer : {&middle_->model, &middle_->intermediate}) {
            layer->link_scale = sub_.link_scale;
            layer->reset_history_each_launch() =
                sub_.reset_history_each_launch();
            layer->build(ctx, 1, false);
        }
    }
}

void QmmmOniom::launch(const LaunchContext& ctx) {
    // E_high(model): QmSubsystem accumulates e_high into kEnergy / electronic.
    sub_.launch(ctx, e_high_);

    if (middle_) {
        middle_->model.launch(ctx, middle_->ms);
        middle_->intermediate.launch(ctx, middle_->mi);
    }
    const auto& region = middle_ ? middle_->intermediate : sub_;
    const bool forces =
        ctx.forces_requested && ctx.runtime.exec.forces_requested;
    const double qqrd2e = ctx.runtime.units.coulomb_constant();
    e_low_real_ = low_.launch(ctx.frame, /*rows=*/{}, forces, qqrd2e,
                              /*force_sign=*/+1.0);
    e_low_model_ = low_.launch(ctx.frame, region.qm_rows(), forces, qqrd2e,
                               /*force_sign=*/-1.0);

    ctx.frame.meta.get(kEnergy) += e_low_real_ - e_low_model_;
}

} // namespace cpu
} // namespace ATV
