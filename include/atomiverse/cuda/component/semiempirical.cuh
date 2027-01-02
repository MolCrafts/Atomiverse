/// @file cuda/component/semiempirical.cuh
/// @brief cuda::Semiempirical — tight-binding electronic structure on one GPU.
#pragma once

#include <limits>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cuda
{

/// @brief Semiempirical electronic structure (GFN-xTB, DFTB).
///
/// Mounted on a driver phase, `launch` adds the energy, writes the atomic
/// charges, and computes forces only when the driver requests them. On its
/// own, `calc_energy(frame)` gives the energy and `calc_forces(frame)` also the forces.
/// The results of the last evaluation stay on the method in the energy unit
/// of the Frame that asked. Same contract as `cpu::Semiempirical`.
class Semiempirical : public Component
{
  public:
    /// @brief An electronic method reports under Electronic.
    /// @return `ProfileCategory::electronic`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::electronic; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }
    [[nodiscard]] bool updates_owned_charges() const override { return true; }

    /// @brief Register full molecular coverage for a standalone pair evaluator.
    /// @param pass One-pass driver owned by the helper.
    /// @param frame Geometry in run units.
    void register_standalone_neighbors(Evaluate& pass, cpu::Frame& frame) override;

    /// @brief Overwrite energy and charges; keep the forces of the Frame.
    /// @param frame Geometry in, results out, in Frame units. A failed
    ///        evaluation leaves it unchanged.
    /// @return Total energy [Hartree] and iterations of the converged solve.
    ATV::electronic::EnergyResult calc_energy(cpu::Frame& frame);
    /// @brief Evaluate the energy and charges without writing the Frame.
    /// @param frame Geometry; the results stay on the method.
    /// @return As above.
    ATV::electronic::EnergyResult calc_energy(const cpu::Frame& frame);
    /// @brief Overwrite energy, charges and forces.
    /// @param frame Geometry in, results out, in Frame units. A failed
    ///        evaluation leaves it unchanged.
    void calc_forces(cpu::Frame& frame);

    /// @brief Last energy, equal to the value added to the Frame.
    /// @return Energy in the units of the last Frame [eV without units]; NaN
    ///         before the first evaluation and after a failed one.
    [[nodiscard]] double last_energy() const { return energy_ * energy_scale_; }
    /// @brief Last gross atomic charges.
    /// @return Charges [e] in Frame order, valid until the next evaluation;
    ///         empty before the first evaluation and after a failed one.
    [[nodiscard]] std::span<const double> last_charges() const { return charges_; }
    /// @brief Self-consistency iterations of the last solve.
    /// @return Count through convergence; 0 for a method without a loop.
    [[nodiscard]] int last_scc_iterations() const { return scc_iterations_; }

  protected:
    /// @brief Drop the last results: energies read as NaN, charges as empty.
    void clear_results_();
    /// @brief Accept retrieved results and report them in the run units.
    /// @param ctx Context whose run units the energies use.
    void accept_results_(const BuildContext& ctx);

    /// @brief Set the energy of the running evaluation.
    /// @param value Energy [eV].
    void set_energy_ev_(double value) { energy_ = value; }
    /// @brief One energy term of the last evaluation in the units of the run.
    /// @param value Energy [eV].
    /// @return NaN while there is no result.
    [[nodiscard]] double in_run_units_(double value) const { return value * energy_scale_; }
    /// @brief Gross atomic charges [e] of the running evaluation, to fill.
    /// @return The storage behind `last_charges`.
    [[nodiscard]] std::vector<double>& mutable_charges_() { return charges_; }
    /// @brief Iteration count of the running evaluation, to fill.
    /// @return The storage behind `last_scc_iterations`.
    [[nodiscard]] int& mutable_scc_iterations_() { return scc_iterations_; }
    /// @brief What `calc_energy` returns after an accepted evaluation. A solve that
    ///        does not converge throws, so an accepted one has converged.
    /// @return Energy [Hartree] and iterations.
    [[nodiscard]] ATV::electronic::EnergyResult result_() const;
    /// @brief Interleaved forces [eV/Å] of the running evaluation, to fill.
    /// @return Empty unless a standalone `forces` call asks for them. They keep the
    ///         digits that a single-precision device Frame rounds away.
    [[nodiscard]] std::vector<double>& mutable_standalone_forces_() { return standalone_forces_; }

  private:
    void evaluate_alone_(cpu::Frame& frame, bool forces);

    /// Last energy [eV].
    double energy_ = 0;
    /// Run energy units per eV; NaN while there is no result.
    double energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    /// Last gross atomic charges [e].
    std::vector<double> charges_;
    /// Self-consistency iterations of the last solve.
    int scc_iterations_ = 0;
    /// Interleaved forces [eV/Å] of a standalone `forces` call.
    std::vector<double> standalone_forces_;
};

} // namespace ATV::cuda
