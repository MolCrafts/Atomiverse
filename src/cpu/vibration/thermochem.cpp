#include "atomiverse/cpu/vibration/thermochem.h"

#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/internal/rrho.h"

namespace ATV::cpu::vib
{
void Thermochem::launch(const cpu::LaunchContext& ctx)
{
    if (ws_ == nullptr)
        return; // test-only role-check ctor.
    const int n = ws_->n_atoms;
    const int dim = 3 * n;
    if (ctx.step < 2 * dim)
        return; // not the finalize pass yet.

    internal::Rrho model{};
    model.prepare(internal::Rotor(ws_->mass_amu, ws_->r0), ctx.runtime.units.physical(), temperature, pressure,
                  multiplicity, symmetry_number);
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
    double thermal[internal::Rrho::FieldCount];
    model.totals(sum, thermal);
    ATV::cpu::vib::internal::Rrho::publish(thermal, *ws_);
    ws_->thermo_ready = true;
}

} // namespace ATV::cpu::vib
