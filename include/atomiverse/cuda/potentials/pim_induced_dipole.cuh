#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/potentials/internal/pim.h"
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ATV::cuda
{
/// @brief Single-device minimum-image polarization, excluding charge-charge energy.
/// Install a cluster neighbor list. Diagnostics are available after retrieval.
class PimInducedDipole final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Set the ion model.
    /// @param cutoff Real-space multipole cutoff [Å] (must be > 0).
    /// @param alpha_by_type Isotropic polarizability [Å³] per atom type index
    ///        (`kAtom_type`). Types outside the vector → α = 0 (non-polarizable).
    /// @throws std::invalid_argument for a cutoff or polarizability outside its range.
    PimInducedDipole(double cutoff, std::vector<double> alpha_by_type);

    /// @return Cutoff [Å].
    [[nodiscard]] double cutoff() const { return cutoff_; }
    /// @return α [Å³] by type index.
    [[nodiscard]] const std::vector<double>& alpha_by_type() const { return alpha_by_type_; }

    /// @brief Set the short-range damping of the dipole tensor.
    /// @param thole_a Thole exponential factor (dimensionless, > 0); `std::nullopt` for none.
    /// @param tt_b Tang–Toennies range parameter [Å⁻¹] (> 0); `std::nullopt` for none.
    /// @throws std::invalid_argument if a given value is not finite and positive.
    void set_damping(std::optional<double> thole_a, std::optional<double> tt_b = {})
    {
        potentials::internal::check_pim_damping(thole_a, tt_b);
        thole_a_ = thole_a;
        tt_b_ = tt_b;
    }
    /// @return Thole factor, 0.39 unless set.
    [[nodiscard]] std::optional<double> thole_a() const { return thole_a_; }
    /// @return Tang–Toennies range parameter [Å⁻¹], none unless set.
    [[nodiscard]] std::optional<double> tt_b() const { return tt_b_; }

    /// @brief Set the threshold of the induced-dipole iteration.
    /// @param tol Largest accepted change of a dipole component [e·Å], > 0.
    /// @throws std::invalid_argument if `tol` is not finite and positive.
    void set_convergence(double tol) { tol_ = potentials::internal::checked_pim_tol(tol); }
    /// @return Convergence threshold [e·Å].
    [[nodiscard]] double tol() const { return tol_; }

    /// @brief Set the iteration cap.
    /// @param max_iter At least 1.
    /// @throws std::invalid_argument if `max_iter < 1`.
    void set_max_iter(int max_iter) { max_iter_ = potentials::internal::checked_pim_max_iter(max_iter); }
    /// @return Iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Give the initial dipoles of the next run, which uses them once.
    /// @param dipoles Packed xyz [e·Å] in input row order; another count than that of the atoms is ignored.
    void set_initial_dipoles(std::vector<double> dipoles) { guess_ = std::move(dipoles); }

    /// @brief Last polarization energy.
    /// @return Energy in run units.
    [[nodiscard]] double last_pol_energy() const { return energy_; }
    /// @brief Last iteration count.
    /// @return Zero for an inactive system.
    [[nodiscard]] int last_pol_iters() const { return iterations_; }
    /// @brief Last SCC status.
    /// @return True after successful convergence or an inactive solve.
    [[nodiscard]] bool last_pol_converged() const { return converged_; }
    /// @brief Retrieved moments.
    /// @return Packed xyz [e·Å] in evaluation row order.
    [[nodiscard]] const std::vector<double>& last_mu() const { return moments_; }
    /// @brief Atom identifiers for last_mu().
    /// @return Tags in evaluation row order.
    [[nodiscard]] std::span<const TagInt> dipole_tags() const { return tags_; }

    [[nodiscard]] std::string name() const override { return "pim_induced_dipole"; }
    [[nodiscard]] double neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    ~PimInducedDipole() override;
    PimInducedDipole(const PimInducedDipole&) = delete;
    PimInducedDipole& operator=(const PimInducedDipole&) = delete;
    PimInducedDipole& operator=(PimInducedDipole&&) = delete;
    PimInducedDipole(PimInducedDipole&&) noexcept;

  private:
    struct State;
    std::unique_ptr<State> state_;
    double cutoff_;
    std::vector<double> alpha_by_type_;
    std::optional<double> thole_a_ = 0.39;
    std::optional<double> tt_b_;
    double tol_ = 1e-10;
    int max_iter_ = 100;
    std::vector<double> guess_;
    std::vector<double> moments_;
    std::vector<TagInt> tags_;
    double energy_ = 0;
    int iterations_ = 0;
    bool converged_ = false;
};
} // namespace ATV::cuda
