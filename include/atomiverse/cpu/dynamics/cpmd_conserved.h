/// @file cpu/dynamics/cpmd_conserved.h
/// @brief cpu::md::CpmdConserved — Car–Parrinello conserved energy assembler.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief End-of-step assembler publishing the Car–Parrinello conserved
///        energy onto `frame.meta[kConserved]` [eV].
///
/// \f[
///   E_{\mathrm{cons}} = E_{\mathrm{KS}} + T_{\mathrm{nuc}}
///                     + T_e + E_{\mathrm{therm}}^{e}
/// \f]
///
/// i.e. `kConserved = kEnergy + kKinetic + kEnergyElectronKinetic
/// + kEnergyElectronThermostat`, all four terms in eV. `kConserved` is
/// **replaced**, never accumulated into: it is a state channel with exactly
/// one owner per run.
///
/// Bound at end_of_step @ -90, the slot where all four terms are current:
///
/// - `KineticEnergy` runs at `end_of_step @ -100`, so `kKinetic` is stale anywhere earlier, in
///   particular in the `force` phase of the CPMD evaluator.
/// - `mpi::Reduce` (`@ -50`), the thermo/record components and a user `Criterion` run after -90, so
///   they see this step's value.
///
/// `launch()` throws `std::runtime_error` naming the missing key when an electronic key is absent
/// (no CPMD-enabled evaluator ran); treating it as 0 would drop the fictitious term silently.
/// A refused launch writes nothing.
///
/// The user adds this component; it is never added by default:
///
/// ```cpp
/// cpu::md::MD cpmd_md;
/// cpmd_md.set_integrator(cpu::md::VelocityVerlet{0.25});
/// cpmd_md.on(md::Phase::force).add(std::move(gpw_cpmd_evaluator));
/// cpmd_md.add(cpu::md::CpmdConserved{});   // default binding: end_of_step @ -90
/// ```
///
/// (`on(end_of_step).add(...)` would bind at order 0, after `mpi::Reduce @ -50`.)
///
/// `NoseHooverNH`, `ParrinelloRahmanNPT` and `FixCSVR` write `kConserved` themselves; do not combine
/// them with `CpmdConserved`. Run CPMD with NVE nuclei (an electronic Nosé–Hoover thermostat
/// contributes through `kEnergyElectronThermostat`).
class CpmdConserved : public cpu::Component
{
  public:
    /// @brief Plan / timing label.
    /// @return `"cpmd_conserved"`.
    [[nodiscard]] std::string name() const override { return "cpmd_conserved"; }

    /// @brief One binding: `md::Phase::end_of_step @ -90` (see class doc).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, -90)};
    }

    /// @brief Sum the four energy terms onto `kConserved` [eV].
    /// @param ctx Launch context; only `ctx.frame.meta` is touched.
    /// @throws std::runtime_error when `kEnergyElectronKinetic` or
    ///         `kEnergyElectronThermostat` is absent from the frame meta.
    void launch(const cpu::LaunchContext& ctx) override;
};

} // namespace ATV::cpu::md
