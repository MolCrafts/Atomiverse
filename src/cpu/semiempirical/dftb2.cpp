/// @file src/cpu/semiempirical/dftb2.cpp
/// @brief DFTB2 lifecycle and entry points for standalone and mounted evaluations with built-in or imported SK tables.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "atomiverse/core/driver_template.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical
{
DFTB2::DFTB2(const std::variant<DftbSkSet, SlaterKosterSet>& sk_set, DftbBoundary boundary, int charge,
             int multiplicity, double electronic_temperature)
    : SccControls("DFTB2", 50, 0.3), sk_set_(sk_set), boundary_(boundary), charge_(charge), multiplicity_(multiplicity),
      electronic_temperature_(electronic_temperature), workspace_(std::make_unique<Workspace>(*this))
{
    if (imported_set() && (boundary != DftbBoundary::cluster || multiplicity != 1))
        throw std::invalid_argument("DFTB2: imported SKF tables require a closed shell and boundary=cluster");
    if (multiplicity < 1)
        throw std::invalid_argument("DFTB2: multiplicity must be >= 1");
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0)
        throw std::invalid_argument("DFTB2: electronic_temperature must be finite and >= 0 K");
    if (electronic_temperature > 0 && multiplicity != 1 &&
        (sk_set != DftbSkSet::MioSketch || boundary != DftbBoundary::cluster))
        throw std::invalid_argument("DFTB2: above 0 K, use a closed shell or a mio cluster");
    if (sk_set == DftbSkSet::ThreeOb && boundary == DftbBoundary::lattice && electronic_temperature > 0)
        throw std::invalid_argument("DFTB2: periodic ThreeOb requires zero electronic temperature");
    if (sk_set == DftbSkSet::ThreeOb && boundary == DftbBoundary::lattice && (multiplicity != 1 || charge != 0))
        throw std::invalid_argument("DFTB2: ThreeOb requires a closed shell and a neutral lattice");
    cpu::Driver<ATV::scc::Phase>::build();
}

DFTB2::~DFTB2()
{
    try
    {
        if (attached_runtime_)
        {
            DFTB2::destroy_on(*attached_runtime_);
        }
        else
        {
            DFTB2::shutdown();
        }
    }
    catch (...) // NOLINT(bugprone-empty-catch): the Runtime released every component before it threw
    {
    }
}

// Each base takes only its own part of `other`.
// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a mounted method refuses the move
DFTB2::DFTB2(DFTB2&& other) noexcept(false)
    : cpu::Semiempirical(static_cast<cpu::Semiempirical&&>(other)),
      cpu::Driver<ATV::scc::Phase>(static_cast<cpu::Driver<ATV::scc::Phase>&&>(other)),
      SccControls(static_cast<SccControls&&>(other)), sk_set_(std::move(other.sk_set_)), boundary_(other.boundary_),
      charge_(other.charge_), multiplicity_(other.multiplicity_),
      electronic_temperature_(other.electronic_temperature_), electric_field_(other.electric_field_),
      external_potential_(std::move(other.external_potential_)),
      external_potential_gradient_(std::move(other.external_potential_gradient_)), ewald_cutoff_(other.ewald_cutoff_),
      ewald_accuracy_(other.ewald_accuracy_), dispersion_(other.dispersion_), k_points_(other.k_points_),
      spin_w_ha_(std::move(other.spin_w_ha_)), shell_resolved_spin_(other.shell_resolved_spin_),
      shell_resolved_scc_(other.shell_resolved_scc_), last_shell_populations_(std::move(other.last_shell_populations_)),
      u_eff_(other.u_eff_), hubbard_correction_(std::move(other.hubbard_correction_)),
      onsite_(std::move(other.onsite_)), range_separation_(other.range_separation_), e_exchange_(other.e_exchange_),
      gap_(other.gap_), workspace_(std::move(other.workspace_)), occupations_(std::move(other.occupations_)),
      entropy_(other.entropy_), internal_energy_(other.internal_energy_), e_band_(other.e_band_), e_scc_(other.e_scc_),
      e_rep_(other.e_rep_), e_disp_(other.e_disp_), e_u_(other.e_u_), scc_residual_(other.scc_residual_),
      last_stress_(other.last_stress_), stress_scale_(other.stress_scale_), last_dq_(std::move(other.last_dq_)),
      last_spin_(std::move(other.last_spin_))
{
    workspace_->owner = this;
}

BigInt DFTB2::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    const ATV::detail::ScopeExit restore([this, old = workspace_->budget] { workspace_->budget = old; });
    workspace_->budget = ATV::detail::iteration_cap(budget);
    launch({ctx, frame, 0, 0, ctx.exec.forces_requested, ctx.exec.stress_requested});
    return last_scc_iterations();
}

void DFTB2::build_on(Runtime& rt)
{
    const Workspace::Preparation preparation(*workspace_);
    workspace_->prepare_dispersion(rt.frame());
    workspace_->prepare_spin(rt.frame());
    workspace_->prepare_force(rt.frame());
    // The sampled potential and its gradients follow the input rows through every rebuild.
    if (auto* sort = rt.context().md.atom_sort; external_potential_ && sort)
        sort->disable();
    cpu::Driver<ATV::scc::Phase>::build_on(rt);
}

void DFTB2::prepare(const BuildContext& ctx)
{
    const Workspace::Preparation preparation(*workspace_);
    workspace_->prepare_dispersion(ctx.frame);
    workspace_->prepare_spin(ctx.frame);
    workspace_->prepare_force(ctx.frame);
    cpu::Driver<ATV::scc::Phase>::build();
}

void DFTB2::build(const BuildContext& ctx)
{
    const Workspace::Preparation preparation(*workspace_);
    if (imported_set() && !ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
        throw std::invalid_argument("DFTB2: register a full molecular NeighborList");
    if (ctx.runtime.exec.runtime)
    {
        build_on(*ctx.runtime.exec.runtime);
    }
    else
    {
        prepare(ctx);
    }
}

void DFTB2::destroy(const DestroyContext& ctx)
{
    if (attached_runtime_)
        destroy_on(*ctx.runtime.exec.runtime);
}

ATV::electronic::EnergyResult DFTB2::calc_energy(Frame& frame)
{
    workspace_->electron_count = 0.;
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { calc_energy(native); });
        accept_units(frame);
        return result_();
    }
    workspace_->prepare_dispersion(frame);
    compute(frame, false, false, true, nullptr);
    publish(frame, false, false, false);
    return result_();
}

void DFTB2::calc_forces(Frame& frame)
{
    workspace_->electron_count = 0.;
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { calc_forces(native); });
        accept_units(frame);
        return;
    }
    workspace_->prepare_dispersion(frame);
    compute(frame, true, false, true, nullptr);
    publish(frame, true, false, false);
}

std::array<double, 6> DFTB2::calc_stress(Frame& frame)
{
    workspace_->electron_count = 0.;
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { calc_stress(native); });
        accept_units(frame);
        return last_stress();
    }
    workspace_->prepare_dispersion(frame);
    compute(frame, false, true, true, nullptr);
    publish(frame, false, true, false);
    return last_stress();
}

bool DFTB2::provides_system_stress() const
{
    return !range_separation_ && !onsite_ &&
           (!has_hubbard_u() || (boundary_ == DftbBoundary::lattice && k_points_.is_gamma_only()));
}

void DFTB2::launch(const LaunchContext& ctx)
{
    workspace_->electron_count = 0.;
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step, ctx.forces_requested, ctx.stress_requested});
        });
        accept_units(ctx.frame);
        return;
    }

    if (range_separation_ && ctx.stress_requested)
        throw std::invalid_argument("LC-DFTB does not support stress");
    const bool force = ctx.forces_requested;
    const bool stress = ctx.stress_requested && provides_system_stress();
    compute(ctx.frame, force, stress, !(ctx.runtime.exec.initializing_forces || ctx.runtime.exec.trial_evaluation),
            &ctx);
    publish(ctx.frame, force, stress, true);
}

} // namespace ATV::cpu::semiempirical
