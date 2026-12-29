/// @file cpu/dynamics/temp_rescale.cpp
/// @brief Periodic deterministic velocity rescaling.
#include "atomiverse/cpu/dynamics/temp_rescale.h"

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"

#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md
{

TempRescale::TempRescale(BigInt every, double T_start, double T_stop, double window, double fraction)
    : every_(every), start_(T_start), stop_(T_stop), window_(window), fraction_(fraction)
{
    if (every <= 0)
        throw std::invalid_argument("TempRescale: every must be positive");
    if (!std::isfinite(start_) || !std::isfinite(stop_) || start_ < 0 || stop_ < 0)
        throw std::invalid_argument("TempRescale: targets must be finite and nonnegative");
    if (!std::isfinite(window) || window < 0)
        throw std::invalid_argument("TempRescale: window must be finite and nonnegative");
    if (!std::isfinite(fraction) || fraction <= 0)
        throw std::invalid_argument("TempRescale: fraction must be finite and positive");
}

void TempRescale::set_run_span(BigInt first, BigInt last)
{
    if (last <= first)
        throw std::invalid_argument("TempRescale: last must be greater than first");
    span_.emplace(first, last);
}

void TempRescale::initialize_forces(const cpu::LaunchContext& ctx)
{
    auto& meta = ctx.frame.meta;
    meta.get(kConserved) = meta.get(kEnergy) + meta.get(kKinetic) + meta.get(kThermostatEnergy);
}

void TempRescale::launch(const cpu::LaunchContext& ctx)
{
    if (!ctx.at(ATV::md::Phase::end_of_step))
        return;

    auto& f = ctx.frame;
    auto& kinetic = f.meta.get(kKinetic);
    auto& bath = f.meta.get(kThermostatEnergy);
    const BigInt step = ctx.step + 1;
    const int dof = ctx.runtime.md.n_dof_global;
    if (step % every_ == 0 && dof > 0)
    {
        if (!span_ && start_ != stop_)
            throw std::logic_error("TempRescale: call set_run_span before running a ramp");
        const double target = span_ ? ATV::md::ramp_target(start_, stop_, step, span_->first, span_->second) : start_;
        const double capacity = 0.5 * dof * ctx.runtime.units.boltzmann_constant();
        const double temperature = kinetic / capacity;
        if (!(temperature > 0) || !std::isfinite(temperature))
            throw std::runtime_error("TempRescale: measured temperature must be finite and positive");
        const double delta = temperature - target;
        if (std::abs(delta) > window_)
        {
            const double next = temperature - fraction_ * delta;
            const double ratio = next / temperature;
            if (next < 0 || !std::isfinite(ratio))
                throw std::runtime_error("TempRescale: correction gives an invalid temperature or scale");

            // One O(N_owned) pass only on a correction. All kinetic moments
            // are quadratic in v, so the global sums need no second reduction.
            const double scale = std::sqrt(ratio);
            const int n = owned_count(ctx);
            StorageReal* __restrict vx = f.span(kAtom_vx);
            StorageReal* __restrict vy = f.span(kAtom_vy);
            StorageReal* __restrict vz = f.span(kAtom_vz);
            constexpr int kRowsPerThread = 16384;
            [[maybe_unused]] const int team = device::team_for(n, kRowsPerThread);
#pragma omp parallel for simd schedule(static) num_threads(team) if (parallel : team > 1)
            for (int i = 0; i < n; ++i)
            {
                vx[i] *= scale;
                vy[i] *= scale;
                vz[i] *= scale;
            }
            kinetic *= ratio;
            ATV::md::rescale_kinetic_stress(f.meta.get(kStressKinetic).data(), scale, scale, scale);
            bath += capacity * (temperature - next);
        }
    }
    initialize_forces(ctx);
}

} // namespace ATV::cpu::md
