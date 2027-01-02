/// @file src/cpu/semiempirical/dftb2_result_state.cpp
/// @brief Invalidation and unit tracking for stored DFTB2 results.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"
#include "result_units.h"

namespace ATV::cpu::semiempirical
{
void DFTB2::invalidate_results() noexcept
{
    workspace_->band_frame.reset();
    Semiempirical::clear_results_();
    e_exchange_ = 0.;
    gap_.reset();
    workspace_->electron_count = 0.;
    workspace_->e_gb = workspace_->e_surface = 0.;
    e_disp_ = 0.;
    e_u_ = 0.;
    occupations_.clear();
    entropy_ = internal_energy_ = 0;
    last_dq_.clear();
    workspace_->cm5.clear();
    last_spin_.clear();
    last_shell_populations_.clear();
    last_stress_.fill(0.);
    stress_scale_ = 1.;
    scc_residual_ = 0.;
    mutable_scc_iterations_() = 0;
    mutable_outer_status().reset();
}

void DFTB2::accept_units(const Frame& frame)
{
    accept_results_(frame);
    stress_scale_ = internal::pressure_per_ev_a3(frame);
}

} // namespace ATV::cpu::semiempirical
