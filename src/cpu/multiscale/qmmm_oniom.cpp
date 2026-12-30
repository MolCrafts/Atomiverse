/// @file src/cpu/multiscale/qmmm_oniom.cpp
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/component/owned_range.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/driver/runtime.h"
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/rhf.h"
#include <tuple>
#include <typeinfo>
#endif

namespace ATV::cpu
{

QmmmOniom::QmmmOniom(const std::vector<LJTypeCoeff>& low_lj, double cutoff, bool with_coulomb)
    : low_(low_lj, cutoff, with_coulomb)
{
}

bool QmmmOniom::Middle::same_method() const
{
#ifdef ATV_HAS_HF
    if (const auto* i = dynamic_cast<const scf::RHF*>(intermediate.engine()))
    {
        const auto* s = dynamic_cast<const scf::RHF*>(model.engine());
        if (!s || i->basis() != s->basis() || i->ecp() != s->ecp() || i->x2c() != s->x2c() ||
            i->density_fitting() != s->density_fitting() || i->aux_basis() != s->aux_basis() ||
            i->coulomb() != s->coulomb() || i->periodic() || s->periodic() || !s->ghost_atoms().empty() ||
            !i->ghost_atoms().empty() || i->external_field() != s->external_field() || i->mom() != s->mom())
        {
            throw std::invalid_argument("ONIOM requires matching molecular "
                                        "middle Hamiltonians without ghosts");
        }
        // Only plain, history-independent RHF has a known cancellation rule.
        const auto settings = [](const scf::RHF& r) {
            return std::tuple(r.charge(), r.linear_dependency_threshold(), r.cfmm_order(), r.cfmm_threshold(), r.tol(),
                              r.residual_tol(), r.density_tol(), r.max_iter(), r.init_guess(), r.diis_history(),
                              r.diis_start(), r.damping(), r.mixer(), r.mixer_switch_tol(), r.level_shift(), r.soscf(),
                              r.soscf_start(), r.soscf_max_micro(), r.soscf_trust(), r.max_memory_mb(), r.mpi(),
                              r.compute_force(), r.dispersion());
        };
        return typeid(*i) == typeid(scf::RHF) && typeid(*s) == typeid(scf::RHF) && i->trial_invariant() &&
               s->trial_invariant() && i->point_charges().empty() && s->point_charges().empty() &&
               i->mom() == scf::MomStyle::Off && settings(*i) == settings(*s);
    }
#endif
    return false;
}

void QmmmOniom::build(const BuildContext& ctx)
{
    if (ctx.runtime.exec.runtime && ctx.runtime.exec.runtime->stress_consumed())
    {
        throw std::runtime_error(
            "QmmmOniom provides no cell virial. Use a fixed cell without pressure or stress criteria.");
    }
    const auto& atoms = ctx.frame.blocks.at("atoms");
    if (atoms.contains(kAtomQmIntermediate.key) != has_middle_evaluators())
        throw std::invalid_argument("Supply atoms.qm_intermediate and set_middle_evaluators together");
    if (middle_)
    {
        auto& m = *middle_;
        if (!sub_.engine() || sub_.engine() == m.model.engine() || sub_.engine() == m.intermediate.engine())
            throw std::invalid_argument("Call set_evaluator with a distinct high engine");
        m.cancel = m.same_method();
        if (!atoms.contains(kAtomQm.key))
            throw std::invalid_argument("Supply binary atoms.qm (column missing)");
        const auto s = ctx.frame.span(kAtomQm);
        const auto region = ctx.frame.span(kAtomQmIntermediate);
        bool any = false;
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
        {
            if ((s[i] != 0 && s[i] != 1) || (region[i] != 0 && region[i] != 1) || s[i] > region[i])
            {
                throw std::invalid_argument("Use binary masks with atoms.qm "
                                            "nested in atoms.qm_intermediate");
            }
            any |= s[i] == 1;
            m.cancel &= s[i] == region[i];
        }
        if (!any)
            throw std::invalid_argument("Select a nonempty atoms.qm inside atoms.qm_intermediate");
    }
    sub_.set_image_molecule(true);
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1,
               /*require_embedding=*/false);
    if (middle_)
    {
        for (auto* layer : {&middle_->model, &middle_->intermediate})
        {
            if (middle_->cancel && layer == &middle_->model)
                continue;
            layer->set_image_molecule(true);
            layer->set_link_scale(sub_.link_scale());
            layer->set_reset_history_each_launch(sub_.reset_history_each_launch());
            layer->build(ctx, 1, false);
        }
    }
}

void QmmmOniom::launch(const LaunchContext& ctx)
{
    // E_high(model): QmSubsystem accumulates e_high into kEnergy / electronic.
    sub_.launch(ctx, e_high_);

    if (middle_ && middle_->cancel)
    {
        // Both capped geometries coincide. Keep the raw energy for diagnostics.
        middle_->intermediate.launch(ctx, middle_->mi, false);
        middle_->ms = middle_->mi;
    }
    else if (middle_)
    {
        middle_->model.launch(ctx, middle_->ms);
        middle_->intermediate.launch(ctx, middle_->mi);
    }
    const auto mask = ctx.frame.span(middle_ ? kAtomQmIntermediate : kAtomQm);
    const bool forces = ctx.forces_requested && ctx.runtime.exec.forces_requested;
    const auto low = low_.launch(ctx, std::span(mask.data(), ctx.frame.nlocal()), forces);
    e_low_real_ = low.real;
    e_low_model_ = low.model;

    ctx.frame.meta.get(kEnergy) += e_low_real_ - e_low_model_;
}

} // namespace ATV::cpu
