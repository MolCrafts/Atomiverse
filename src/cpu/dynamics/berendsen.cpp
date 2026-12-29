/// @file cpu/dynamics/berendsen.cpp
/// @brief CPU Berendsen weak-coupling thermostat.
#include "atomiverse/cpu/dynamics/berendsen.h"

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/internal/rescale.h"

namespace ATV::cpu::md
{

Berendsen::Berendsen(double T_start, double tau, double dt, std::optional<double> T_stop)
    : T_start_(T_start), T_stop_(T_stop.value_or(T_start)), tau_(tau), T_live_(T_start)
{
    if (!std::isfinite(T_start_) || T_start_ <= 0 || !std::isfinite(T_stop_) || T_stop_ <= 0)
        throw std::invalid_argument("Berendsen: targets must be finite and positive");
    if (!std::isfinite(tau) || tau <= 0)
        throw std::invalid_argument("Berendsen: tau must be finite and positive");
    set_timestep(dt);
}

void Berendsen::set_run_span(BigInt first, BigInt last)
{
    if (last <= first)
        throw std::invalid_argument("Berendsen: last must be greater than first");
    span_.emplace(first, last);
}

void Berendsen::set_ramp(double T_stop, BigInt nfirst, BigInt nlast)
{
    if (!std::isfinite(T_stop) || T_stop <= 0)
        throw std::invalid_argument("Berendsen: T_stop must be finite and positive");
    set_run_span(nfirst, nlast);
    T_stop_ = T_stop;
}

void Berendsen::initialize_forces(const cpu::LaunchContext& ctx)
{
    auto& meta = ctx.frame.meta;
    thermostat_energy_ = meta.get(kThermostatEnergy);
    meta.get(kConserved) = meta.get(kEnergy) + meta.get(kKinetic) + thermostat_energy_;
}

void Berendsen::launch(const cpu::LaunchContext& ctx)
{
    if (!ctx.at(ATV::md::Phase::end_of_step))
        return;

    const int dof = ctx.runtime.md.n_dof_global;
    if (dof > 0)
    {
        if (!span_ && T_start_ != T_stop_)
            throw std::logic_error("Berendsen: call set_run_span before running a ramp");
        if (span_)
        {
            const auto [first, last] = *span_;
            const BigInt completed = ctx.step < last ? ctx.step + 1 : ctx.step;
            T_live_ = ATV::md::ramp_target(T_start_, T_stop_, completed, first, last);
        }

        auto& meta = ctx.frame.meta;
        const double kinetic = meta.get(kKinetic);
        const double temperature = kinetic / (0.5 * dof * ctx.runtime.units.boltzmann_constant());
        if (!(temperature > 0) || !std::isfinite(temperature))
            throw std::runtime_error("Berendsen: measured temperature must be finite and positive");

        // Berendsen et al. (1984), Eq. 11. Heat removed is K - K' with K' = lambda² K.
        const double ratio = 1 + (dt_ / tau_) * (T_live_ / temperature - 1);
        if (ratio < 0 || !std::isfinite(ratio))
            throw std::runtime_error("Berendsen: invalid squared velocity scale");
        internal::rescale_velocities(ctx, ratio);
        meta.get(kThermostatEnergy) += kinetic - meta.get(kKinetic);
    }
    initialize_forces(ctx);
}

} // namespace ATV::cpu::md
