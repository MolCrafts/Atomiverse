/// @file cpu/semiempirical/mndo.h
/// @brief MNDO concrete method — public members + Frame build/run.
#pragma once

#include <memory>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/nddo_method.h"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV {
namespace cpu {
namespace semiempirical {

using MNDOResult = ATV::semiempirical::NDDOResult;

/// @brief MNDO molecular CHNO semiempirical method.
/// Current envelope: neutral closed-shell molecules, analytic energy/charges/forces.
/// Unsupported elements, charge, and multiplicity are rejected before solving.
///
/// Same public shape as `AM1`: parameters as members, `calc_energy` / `calc_forces` on a
/// Frame, and `cpu::QmEvaluator` for multiscale couplings (no embedding path).
/// The self-consistency loop is `NddoMethod`.
class MNDO : public NddoMethod, public cpu::QmEvaluator {
  public:
    const int charge;
    const int multiplicity;
    int max_iter = 200;
    double density_tol = 1.0e-8;
    double energy_tol = 1.0e-10;

    /// @brief Construct with SCF parameters assigned immediately.
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless).
    /// @param max_iter SCF iteration cap (dimensionless).
    /// @param density_tol Density residual tolerance (dimensionless).
    /// @param energy_tol Energy residual tolerance [eV].
    explicit MNDO(int charge = 0, int multiplicity = 1, int max_iter = 200,
                  double density_tol = 1.0e-8, double energy_tol = 1.0e-10);
    ~MNDO();
    MNDO(MNDO&&);
    MNDO& operator=(MNDO&&) = delete;
    MNDO(const MNDO&) = delete;
    MNDO& operator=(const MNDO&) = delete;

    void build(const cpu::Frame& reference);
    MNDOResult& calc_energy(const cpu::Frame& frame);
    /// @brief Write total energy and Mulliken charges, preserving forces.
    /// @param frame Geometry [Å]; energy and charges out (overwritten).
    /// @return `last_result()`.
    /// @throws std::runtime_error if the SCF does not converge in `max_iter`.
    MNDOResult& calc_energy(cpu::Frame& frame);

    /// @brief SCF + analytic nuclear forces \(F = -\partial E/\partial R\) [eV/Å]
    ///        contracted from pair-integral derivatives at converged density.
    ///
    /// See `NDDOSolver::compute_forces` for the stationary-density derivative. Writes
    /// `kAtom_fx/fy/fz` [eV/Å] (overwritten, not accumulated) and
    /// `frame.meta[kEnergy]` [eV].
    /// @param frame Geometry [Å]; forces and energy out.
    /// @return `last_result()` with `forces_ev_a` filled (3 · nlocal).
    /// @throws std::runtime_error if the SCF does not converge.
    MNDOResult& calc_forces(cpu::Frame& frame);

    const MNDOResult& last_result() const;
    bool built() const noexcept;
    bool has_density() const noexcept;

    /// @brief Engine label.
    /// @return `"mndo"`.
    /// @brief Display name in plan dumps and binding diagnostics.
    /// @return `"mndo"`.
    std::string name() const { return "mndo"; }
    std::string qm_evaluator_name() const override { return "mndo"; }
    void prepare(const cpu::BuildContext& qm_ctx) override;
    void evaluate(const cpu::LaunchContext& qm_ctx) override;
    void reset_history() override;

    /// @brief Run the SCF and write every result channel onto the frame.
    ///
    /// Same contract as `AM1::publish`: total energy [eV] to `kEnergy` and
    /// `kEnergyElectronic`, Mulliken charges [e] to `kAtom_charge`, and —
    /// when asked — forces [eV/Å] to `kAtom_f{x,y,z}`.
    /// @param frame Target frame; geometry in, results out.
    /// @param forces_requested Also compute analytic forces.
    /// @param accumulate true → `+=` energy/forces; false → `=`. Charges
    ///        always overwrite.
    void publish(cpu::Frame& frame, bool forces_requested,
                 bool accumulate) override;

  private:
    void sync_engine_();
    std::unique_ptr<NDDOSolver> engine_;
};

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
