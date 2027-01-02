/// @file cpu/semiempirical/gfn0.h
/// @brief GFN0-xTB energy, analytic nuclear forces, and FD Hessian.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/frame_evaluation.h"

namespace ATV::cpu::semiempirical
{

/// @brief GFN0-xTB non-SCC energy, EEQ charges and analytic forces for H/B/C/N/O/F/Si/P/S/Cl/Br/I.
///
/// Each evaluation replaces kAtom_charge with the Hamiltonian EEQ charges
/// [e], including energy-only calls. D4 uses its own internal charges.
///
/// Production GFN0 (Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv 2019,
/// DOI 10.26434/chemrxiv.8326202.v1): erf coordination number, electronegativity
/// equilibration charges, one extended-Hückel diagonalization of a
/// CN- and charge-shifted Hamiltonian, classical repulsion, two-body D4(BJ)
/// and the polar-bond short-range correction. Not SCC-DFTB; not GFN1/GFN2.
/// Static tables: `basis_data/gfn0_tables.h`. Unsupported Z throws.
///
/// Standalone calls and private QM models own their lists. On a driver register
/// a full list covering 40 Bohr with skin or extra reach for the inclusive endpoint.
/// Every row must also cover the entire molecule, including partners beyond
/// 40 Bohr. EEQ, orbital assembly and their derivatives use those same owners.
/// Coordination, repulsion, short-range bonds and D4 retain their own cutoffs.
///
/// Units on the public surface: energy [eV], positions [Å], forces [eV/Å].
///
/// @code
///   cpu::semiempirical::GFN0 gfn0;
///   gfn0.calc_forces(frame);
///   eval.set_neighbor(cpu::NeighborList<>{22., 0.3}); // metal lengths in Å
///   eval.on(evaluate::Phase::evaluate).add(std::move(gfn0));
///   // FD Hessian of the analytic G: cpu::vib::Hessian + on(vib::Phase::force).
/// @endcode
class GFN0 : public cpu::Semiempirical, public cpu::QmEvaluator, public cpu::NeighborConsumer
{
  public:
    /// @brief Restricted GFN0-xTB with fixed spin populations.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless), at least one.
    /// @param electronic_temperature Electronic temperature [K]. Integer occupations through 0.1 K.
    /// @throws std::invalid_argument for nonpositive multiplicity or negative or nonfinite temperature.
    explicit GFN0(int charge = 0, int multiplicity = 1, double electronic_temperature = 0);

    /// @brief Net molecular charge, the constraint of the charge equilibration.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Spin multiplicity.
    /// @return One plus the difference between alpha and beta electron counts.
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    /// @brief Electronic temperature for Fermi filling.
    /// @return Temperature [K].
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }

    /// @brief Spatial orbital energies in ascending order, including unoccupied levels.
    /// @return Levels [eV] until the next evaluation, empty without a result.
    [[nodiscard]] std::span<const double> last_orbital_energies() const { return orbital_energies_; }

    /// @brief HOMO-LUMO gap at the integer alpha electron count before thermal filling.
    /// @return Gap [eV], or NaN without a result or a frontier pair.
    [[nodiscard]] double last_homo_lumo_gap() const;

    /// @brief Spin-summed occupations in ascending orbital energy order.
    /// @return Electrons per orbital until the next evaluation, empty without a result.
    [[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }

    /// @brief Integrated occupation of both spin populations.
    /// @return Electron count [e].
    [[nodiscard]] double last_electron_count() const;

    /// @brief Electronic entropy of both spin populations.
    /// @return Entropy in units of the Boltzmann constant.
    [[nodiscard]] double last_entropy() const { return entropy_; }

    /// @brief Total energy before the electronic entropy correction.
    /// @return Internal energy in the units of last_energy(), the Helmholtz free energy.
    [[nodiscard]] double last_internal_energy() const { return in_frame_units_(internal_energy_); }

    [[nodiscard]] std::string name() const override { return "gfn0"; }

    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @brief Minimum list radius for finite-range terms. EEQ also requires complete rows.
    /// @return Radius [Å], before conversion to the provider's length unit.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override
    {
        return run.length_from_angstrom;
    }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    /// @brief Prepare a dedicated full list on the QM geometry.
    /// @param qm_ctx Private model with link atoms in electronic units.
    void prepare(const BuildContext& qm_ctx) override;
    /// @brief Evaluate the current private geometry with its complete molecular rows.
    /// @param qm_ctx Model receiving energy [eV], charges [e] and requested forces [eV/Å].
    void evaluate(const LaunchContext& qm_ctx) override;

  private:
    [[nodiscard]] std::optional<double> native_neighbor_cutoff_(Frame& frame) const override;
    void before_neighbor_wrap(const Frame& frame) const override;
    void initialize_(const Frame& frame);
    void compute_(Frame& f, const LaunchContext& ctx, bool do_f);
    void clear_results_() override;
    // Frame validation can fail before build or launch.
    friend class cpu::internal::FrameEvaluation<GFN0>;
    void invalidate_results() noexcept override { clear_results_(); }
    std::vector<double> orbital_energies_, occupations_, scaled_;
    std::size_t n_alpha_ = 0;
    double entropy_ = 0, internal_energy_ = 0;
    std::vector<double> eeq_lu_;
    std::vector<int> eeq_pivots_;
    struct Basis;
    std::shared_ptr<Basis> basis_;
    std::vector<double> gradient_, cn_gradient_, lambda_;
    int charge_;
    int multiplicity_;
    double electronic_temperature_;
};

} // namespace ATV::cpu::semiempirical
