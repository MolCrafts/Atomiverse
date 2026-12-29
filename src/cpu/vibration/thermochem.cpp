#include "atomiverse/cpu/vibration/thermochem.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/vibration/hessian_result.h"
#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/internal/rrho.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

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

std::pair<double, double> Thermochem::heat_capacities(const HessianResult& result, double temperature)
{
    if (!std::isfinite(temperature) || temperature <= 0)
        throw std::invalid_argument("Thermochem: heat capacities require a finite positive temperature in K");

    // Each classical translation or rotation contributes kB/2.
    const std::size_t rigid = result.n_atoms == 1 ? 3 : (result.is_linear ? 5 : 6);
    if (result.n_atoms < 1 || (result.n_atoms == 2 && !result.is_linear) ||
        result.frequencies.size() != std::size_t{3} * result.n_atoms - rigid)
        throw std::invalid_argument("Thermochem: expected a complete projected molecular spectrum");

    constexpr double kb = nist::BOLTZMANN / nist::HARTREE2J;
    constexpr double half_theta = 50 * nist::LIGHT_SPEED_SI * nist::PLANCK / nist::BOLTZMANN;
    double sum = 0.5 * static_cast<double>(rigid);
    for (double frequency : result.frequencies)
    {
        if (!std::isfinite(frequency))
            throw std::invalid_argument("Thermochem: frequencies must be finite");
        if (frequency <= 0)
            continue;

        // dU/dT per oscillator in units of kB is (y/sinh(y))^2, y = theta/(2T).
        // This avoids subtracting nearly equal exponentials for soft modes.
        const double y = half_theta * (frequency / temperature);
        if (y > 50)
            continue; // Below 4e-40, and sinh can overflow for frozen modes.
        const double ratio = y == 0 ? 1 : y / std::sinh(y);
        sum += ratio * ratio;
    }
    const double cv = kb * sum;
    return {cv, cv + kb};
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
