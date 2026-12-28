#include "atomiverse/cpu/vibration/thermochem.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/internal/rrho.h"

namespace ATV::cpu::vib
{
Thermochem::Thermochem(HessianWorkspace* ws, double temperature, double pressure, int multiplicity, int symmetry_number)
    : ws_(ws), temperature_(temperature), pressure_(pressure), multiplicity_(multiplicity),
      symmetry_number_(symmetry_number)
{
    if (!(temperature >= 0.0) || !std::isfinite(temperature))
        throw std::invalid_argument("Thermochem: temperature must be finite and >= 0");
    if (!(pressure > 0.0) || !std::isfinite(pressure))
        throw std::invalid_argument("Thermochem: pressure must be finite and > 0");
    if (multiplicity < 1 || symmetry_number < 1)
        throw std::invalid_argument("Thermochem: multiplicity and symmetry_number must be >= 1");
}

void Thermochem::launch(const cpu::LaunchContext& ctx)
{
    if (ws_ == nullptr)
        return; // test-only role-check ctor.
    const int n = ws_->n_atoms;
    const int dim = 3 * n;
    if (ctx.step < BigInt{2} * dim)
        return; // not the finalize pass yet.

    internal::Rrho model{};
    model.prepare(internal::Rotor(ws_->mass_amu, ws_->r0), ctx.runtime.units.physical(), temperature_, pressure_,
                  multiplicity_, symmetry_number_);
    double sum[3]{};
    for (double freq : ws_->frequencies)
    {
        if (freq <= 0)
            continue; // Only the diagonalizer counts imaginary modes.
        auto mode = ATV::cpu::vib::internal::Rrho::mode(freq, model.temperature);
        sum[0] += mode.theta;
        sum[1] += mode.energy;
        sum[2] += mode.entropy;
    }
    double thermal[internal::Rrho::kThermalFields];
    model.totals(sum, thermal);
    ATV::cpu::vib::internal::Rrho::publish(thermal, *ws_);
    ws_->thermo_ready = true;
}

} // namespace ATV::cpu::vib
