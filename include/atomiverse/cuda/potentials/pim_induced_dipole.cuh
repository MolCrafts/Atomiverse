#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include <memory>
#include <span>
#include <vector>

namespace ATV::cuda {
/// @brief Single-device minimum-image polarization, excluding charge-charge energy.
/// Install a cluster neighbor list. Diagnostics are available after retrieval.
class PimInducedDipole final : public Potential, public NeighborConsumer {
  public:
    /// @brief Set the bulk ion model and self-consistency threshold.
    /// @param cutoff Real-space multipole cutoff [Å] (must be > 0).
    /// @param alpha_by_type Isotropic polarizability [Å³] per atom type index
    ///        (`kAtom_type`). Types outside the vector → α = 0 (non-polarizable).
    /// @param thole_a Thole exponential damping factor (dimensionless; 0 = off;
    ///        typical 0.39).
    /// @param pol_tol Induced-dipole SCC threshold on max |\Deltaμ| [e·Å].
    /// @param pol_max_iter Maximum SCC iterations.
    PimInducedDipole(double cutoff, std::vector<double> alpha_by_type,
                     double thole_a = 0.39, double pol_tol = 1e-10,
                     int pol_max_iter = 100);

    /// Cutoff [Å] — public (no Config bag).
    double cutoff = 0.0;
    /// Thole a (dimensionless); 0 disables Thole damping.
    double thole_a = 0.39;
    /// Tang–Toennies range parameter b [Å⁻¹]; 0 disables TT damping.
    double tt_b = 0.0;
    /// SCC tolerance [e·Å].
    double pol_tol = 1e-10;
    /// SCC iteration budget.
    int pol_max_iter = 100;
    /// α [Å³] by type index.
    std::vector<double> alpha_by_type;
    /// Optional packed xyz seed [e·Å] in input row order, used once per run.
    std::vector<double> mu_guess;

    /// @brief Last polarization energy.
    /// @return Energy in run units.
    double last_pol_energy() const { return energy_; }
    /// @brief Last iteration count.
    /// @return Zero for an inactive system.
    int last_pol_iters() const { return iterations_; }
    /// @brief Last SCC status.
    /// @return True after successful convergence or an inactive solve.
    bool last_pol_converged() const { return converged_; }
    /// @brief Retrieved moments.
    /// @return Packed xyz [e·Å] in evaluation row order.
    const std::vector<double>& last_mu() const { return moments_; }
    /// @brief Atom identifiers for last_mu().
    /// @return Tags in evaluation row order.
    std::span<const TagInt> dipole_tags() const { return tags_; }

    std::string name() const override { return "pim_induced_dipole"; }
    double neighbor_cutoff() const override { return cutoff; }
    const NeighborConsumer* as_neighbor_consumer() const override {
        return this;
    }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    ~PimInducedDipole() override;
    PimInducedDipole(PimInducedDipole&&) noexcept;

  private:
    struct State;
    std::unique_ptr<State> state_;
    std::vector<double> moments_;
    std::vector<TagInt> tags_;
    double energy_ = 0;
    int iterations_ = 0;
    bool converged_ = false;
};
} // namespace ATV::cuda
