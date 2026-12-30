/// @file cpu/electronic/car_parrinello.h
/// @brief CarParrinello — force-slot evaluator: fictitious-mass CP on a GPW method.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/electronic/electronic_thermostat.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"

namespace ATV::cpu::electronic
{

/// @brief Car–Parrinello MD evaluator: owns a pure `GPWEvaluator` + \(\mu\).
///
/// All CP parameters are constructor arguments. Register with `sim.set_evaluator(std::move(cp))`.
class CarParrinello : public cpu::GPW, public cpu::TimestepConsumer
{
  public:
    /// @brief Construct with fictitious mass; electronic NVE (no e-thermostat).
    /// @param method Pure GPW single-point/BOMD evaluator (moved in).
    /// @param mu_au Fictitious mass \(\mu\) [a.u. electron mass]; must be > 0.
    CarParrinello(gpw::GPWEvaluator method, double mu_au) : method_(std::move(method))
    {
        if (!(mu_au > 0.0) || !std::isfinite(mu_au))
            throw std::invalid_argument("CarParrinello: mu_au must be finite and > 0");
        method_.set_mode_(gpw::GPWEvaluator::CarParrinelloMode{mu_au});
    }

    /// @brief Construct with fictitious mass + electronic Nosé–Hoover.
    CarParrinello(gpw::GPWEvaluator method, double mu_au, ElectronicThermostat thermostat)
        : CarParrinello(std::move(method), mu_au)
    {
        method_.mode_ = gpw::GPWEvaluator::CarParrinelloMode{mu_au, thermostat};
    }

    std::string name() const override { return "car_parrinello"; }

    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return true; }
    bool timestep_in_femtoseconds() const override { return method_.timestep_in_femtoseconds(); }
    void set_timestep(double dt_fs) override { method_.set_timestep(dt_fs); }

    void build(const cpu::BuildContext& ctx) override { method_.build(ctx); }
    void launch(const cpu::LaunchContext& ctx) override { method_.launch(ctx); }

    gpw::GPWEvaluator& method() { return method_; }
    const gpw::GPWEvaluator& method() const { return method_; }

    double last_energy_hartree() const { return method_.last_energy_hartree(); }
    double last_electronic_ke_ev() const { return method_.last_electronic_ke_ev(); }
    double last_electronic_thermostat_ev() const { return method_.last_electronic_thermostat_ev(); }
    const gpw::GpwResult& last_result() const { return method_.last_result(); }

  private:
    gpw::GPWEvaluator method_;
};

} // namespace ATV::cpu::electronic
