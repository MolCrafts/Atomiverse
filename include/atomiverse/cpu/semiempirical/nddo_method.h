/// @file cpu/semiempirical/nddo_method.h
/// @brief Shared NDDO self-consistency Driver for AM1, RM1, MNDO and PM3.
#pragma once

#include "atomiverse/core/evaluation_history.h"

#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/semiempirical/nddo_controls.h"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cpu::semiempirical
{

class NDDOSolver;

/// @brief `cpu::Driver<nddo::Phase>` shared by `AM1`, `RM1`, `MNDO` and `PM3`.
///
/// One iteration is `diagonalize → density → fock → check`. The guess Fock
/// is built in `NDDOSolver::scf_prepare` before the first iteration. Stages
/// and criterion persist across solves; the active solver is borrowed only
/// during `drive_`, so replacing the electronic engine cannot leave stale refs.
///
/// Mounted in an outer loop (`md.on(md::Phase::force).add(AM1{})`), the
/// parent must register a NeighborList covering the whole unwrapped
/// molecule at every geometry. Each launch runs the SCF on the parent Runtime
/// and accumulates energy [eV], Mulliken charges [e] and — when the phase
/// requests forces — analytic forces [eV/Å] onto the Frame.
class NddoMethod : public cpu::Driver<ATV::nddo::Phase>,
                   public ATV::semiempirical::NddoControls,
                   private EvaluationHistory
{
  public:
    bool uses_electronic_frame() const override { return true; }

    bool requires_full_frame() const override { return true; }
    ~NddoMethod() override;
    /// @brief Cover the current molecule in a borrowed single-point evaluation.
    void register_standalone_neighbors(cpu::Evaluate& pass, cpu::Frame& frame) override;
    void invalidate_inputs(InputChange changes, cpu::Runtime& runtime) override;
    /// @brief Withdraw the current result before importing a new Frame.
    /// The accepted density remains available for the next solve.
    void invalidate_result();
    /// @brief Drop the accepted density and the last results.
    virtual void reset_history() = 0;

    /// @brief Energy source for an outer loop's validation.
    /// @return true.
    bool provides_energy() const override { return true; }
    /// @brief Force source for an outer loop's validation.
    /// @return true.
    bool provides_force() const override { return true; }

    /// @brief Last total energy, equal to the value given to the Frame.
    /// @return Electrons plus core repulsion in the units of the last Frame
    ///         [eV without units]; NaN before the first evaluation and after a
    ///         failed one.
    double last_energy() const { return energy_ * energy_scale_; }
    /// @brief Last heat of formation, the quantity these methods are fitted to.
    /// @return Heat of formation in the units of last_energy().
    double last_heat_of_formation() const { return heat_of_formation_ * energy_scale_; }
    /// @brief Last Mulliken charges.
    /// @return Charges [e] in Frame order, valid until the next evaluation;
    ///         empty before the first evaluation and after a failed one.
    std::span<const double> last_charges() const { return charges_; }
    /// @brief SCF iterations of the last solve.
    int last_scc_iterations() const { return iterations_; }
    /// @brief Last SCF density residual max|ΔP| [dimensionless].
    double last_scc_residual() const;

    /// @brief A minimizer may keep the accepted line-search trial: trials stage
    ///        their density in the step's evaluation transaction like a
    ///        committed solve, so the last evaluated geometry's density is the
    ///        one the step commits.
    bool trial_invariant() const override { return true; }

    /// @brief Run the SCF and write every result channel onto the frame:
    ///        total energy [eV] to `kEnergy` and `kEnergyElectronic`, Mulliken
    ///        charges [e] to `kAtom_charge`, and — when asked — forces [eV/Å]
    ///        to `kAtom_f{x,y,z}`.
    /// @param frame Target frame; geometry in, results out.
    /// @param forces_requested Also compute analytic forces.
    /// @param accumulate true → `+=` energy/forces (a co-author in a driver
    ///        phase); false → `=`. Charges are always last-writer-wins.
    virtual void publish(cpu::Frame& frame, bool forces_requested, bool accumulate) = 0;

    /// @brief Build the persistent stage plan on the parent Runtime.
    /// @param rt Parent Runtime.
    void build_on(cpu::Runtime& rt) override;
    /// @brief One nested solve at the frame's geometry (molecule unwrapped
    ///        around atom 0 for the solve), accumulated onto the frame.
    /// @param ctx Parent Context (force request read from `ctx.exec`).
    /// @param frame Parent Frame.
    /// @param budget Negative uses max_iter(); nonnegative caps this solve.
    ///        A zero budget fails without publishing a result.
    /// @return Iterations of the solve.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;
    /// @brief Detach from the parent Runtime.
    /// @param rt Parent Runtime.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Defer the default nested budget to the method's current max_iter().
    /// @return -1 (method-controlled budget).
    BigInt default_budget() const override { return -1; }

    NddoMethod(const NddoMethod&) = delete;
    NddoMethod& operator=(const NddoMethod&) = delete;
    /// @brief Move an idle method and its stable stage workspace.
    /// @param other Method that is not attached to a Runtime or solving.
    NddoMethod(NddoMethod&& other) noexcept(false);
    NddoMethod& operator=(NddoMethod&&) = delete;

  protected:
    /// @param method Parameter set.
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    NddoMethod(ATV::semiempirical::SemiEmpiricalMethod method, int charge, int multiplicity);
    /// @brief An idle method with the state and controls of another one.
    /// @param controls Values to copy.
    explicit NddoMethod(const ATV::semiempirical::NddoControls& controls);

    /// Replace the solver and build its orbital layout in electronic units.
    void rebuild_(const cpu::Frame& reference, bool sto6g = false);
    NDDOSolver* engine() const noexcept { return engine_.get(); }

    /// @brief Run the NDDO self-consistency loop on an already-built solver.
    /// @param solver Inner NDDO engine. Must already be `build()`-ed.
    /// @param frame Whole molecule in the electronic unit profile, see `publish_`. Not modified.
    /// @return The solver result. Energies [eV] and Mulliken charges [e].
    /// @throws std::runtime_error if the SCF does not converge.
    ATV::semiempirical::NDDOResult& drive_(NDDOSolver& solver, const cpu::Frame& frame);

    /// @brief Write a finished SCF onto a Frame.
    ///
    /// Calls `drive_`, then optionally the analytic fixed-density
    /// forces. Charges always overwrite. Energy and forces assign or
    /// accumulate.
    /// @param solver Inner engine.
    /// @param frame Geometry in; energy [eV], charges [e], forces [eV/Å] out.
    /// @param forces_requested Also write `kAtom_f*`.
    /// @param accumulate True → `+=` energy and forces. False → `=`.
    void publish_(NDDOSolver& solver, cpu::Frame& frame, bool forces_requested, bool accumulate);

    /// Borrow the caller Runtime and history policy for one private/outer solve.
    /// Only the outer-plan entry accumulates; QmEvaluator evaluates overwrite.
    void publish_in_context_(const cpu::LaunchContext& ctx, bool accumulate, int budget = -1);

    /// Clear the candidate before replacing a concrete method engine.
    void discard_evaluation() noexcept override;

    /// Forget the last results: energies read as NaN, charges as empty.
    void clear_results_();

    void validate_components() const override {}

  private:
    /// Solve and publish in electronic units before accepting the density.
    void publish_native_(NDDOSolver& solver, cpu::Frame& frame, bool forces_requested, bool accumulate);
    int iterations_ = 0;
    /// Last total energy and heat of formation [eV].
    double energy_ = 0, heat_of_formation_ = 0;
    /// Run energy units per eV; NaN while there is no result.
    double energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> charges_;
    void commit_evaluation() noexcept override;
    std::unique_ptr<NDDOSolver> engine_;
    NDDOSolver* pending_solver_ = nullptr;
    /// Parent Runtime while nested (`build_on`); null for standalone entries.
    cpu::Runtime* host_runtime_ = nullptr;
    /// True during a nested solve: `drive_` steps on `host_runtime_`.
    bool nested_active_ = false;
    /// Initial-force and trial solves produce results without accepting a guess.
    bool accept_history_ = true;
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
};

} // namespace ATV::cpu::semiempirical
