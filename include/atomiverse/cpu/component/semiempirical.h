/// @file cpu/component/semiempirical.h
/// @brief cpu::Semiempirical — tight-binding methods and their Frame entries.
#pragma once

#include <limits>
#include <span>
#include <vector>

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Semiempirical electronic structure (GFN-xTB, IPEA-xTB, DFTB).
///
/// Mounted on a driver phase, `launch` adds the energy, writes the atomic
/// charges, and computes forces only when the driver requests them. On its
/// own, `calc_energy(frame)` gives the energy and `calc_forces(frame)` also the forces.
/// The results of the last evaluation stay on the method in the energy unit
/// of the Frame that asked.
class Semiempirical : public Component
{
  public:
    /// @brief Kind default: an electronic method reports under Electronic.
    /// @return `ProfileCategory::electronic`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::electronic; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }
    /// @brief Declare the atomic charge publication to the parent driver.
    /// @return True.
    [[nodiscard]] bool updates_owned_charges() const override { return true; }

    /// @brief Overwrite energy and charges; keep the forces of the Frame.
    /// @param frame Geometry in, results out, in Frame units. A failed
    ///        evaluation leaves it unchanged.
    virtual void calc_energy(Frame& frame);
    /// @brief Overwrite energy, charges and forces.
    /// @param frame Geometry in, results out, in Frame units. A failed
    ///        evaluation leaves it unchanged.
    virtual void calc_forces(Frame& frame);

    /// @brief Last energy, equal to the value added to the Frame.
    /// @return Energy in the units of the last Frame [eV without units]; NaN
    ///         before the first evaluation and after a failed one.
    [[nodiscard]] double last_energy() const { return energy_ * energy_scale_; }
    /// @brief Last gross atomic charges.
    /// @return Charges [e] in Frame order, valid until the next evaluation;
    ///         empty before the first evaluation and after a failed one.
    [[nodiscard]] std::span<const double> last_charges() const { return charges_; }

  protected:
    /// @brief Drop the last results: energies read as NaN, charges as empty.
    void clear_results_();
    /// @brief Accept a finished evaluation and report it in Frame units.
    /// @param frame Frame that receives the results.
    void accept_results_(const Frame& frame);

    /// @brief Energy of the running or last evaluation.
    /// @return Energy [eV].
    [[nodiscard]] double energy_ev_() const { return energy_; }
    /// @brief Set the energy of the running evaluation.
    /// @param value Energy [eV].
    void set_energy_ev_(double value) { energy_ = value; }
    /// @brief One energy term of the last evaluation in Frame units.
    /// @param value Energy [eV].
    /// @return NaN while there is no result.
    [[nodiscard]] double in_frame_units_(double value) const { return value * energy_scale_; }
    /// @brief Gross atomic charges [e] of the running evaluation, to fill.
    /// @return The storage behind `last_charges`.
    [[nodiscard]] std::vector<double>& mutable_charges_() { return charges_; }

  private:
    void evaluate_alone_(Frame& frame, bool forces);

    /// Last energy [eV].
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): every method writes its result here
    double energy_ = 0;
    /// Run energy units per eV; NaN while there is no result.
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): every method writes its result here
    double energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    /// Last gross atomic charges [e].
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): every method writes its result here
    std::vector<double> charges_;
};

} // namespace ATV::cpu
