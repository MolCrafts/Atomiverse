/// @file cpu/observe/widom.h
/// @brief Widom test-particle insertion estimator for μ_ex (classical NVT).
///
/// Accumulates the Boltzmann factor of a ghost particle that never enters
/// the host Markov chain:
///
///   μ_ex = −k_B T ln ⟨exp(−β ΔU)⟩
///
/// where the average is over (host configurations × uniform insertion sites)
/// and ΔU is the interaction of the test particle with the host only.
///
/// v1: single species, cut-and-shifted LJ or hard-sphere ΔU, single-rank.
/// Snapshot / conditional estimator — average Boltzmann factors, never
/// average per-insertion μ values (Jensen bias).
///
/// Refs: Widom, J. Chem. Phys. 39, 2808 (1963), DOI 10.1063/1.1734110;
///       Frenkel & Smit, Understanding Molecular Simulation, §7.2.1.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "atomiverse/core/observe/internal/widom_grid.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"

namespace ATV
{
namespace cuda
{
class Widom;
}
namespace cpu
{

/// @brief Test-particle interaction model for Widom ΔU.
enum class WidomPotential
{
    /// Cut-and-shifted LJ 12-6 (same V_shift convention as PairLJCut).
    lj_cut,
    /// Hard sphere: ΔU = ∞ on overlap (r < σ), else 0.
    hard_sphere,
};

/// @brief Widom insertion Observer — Frame-immutable free-energy estimator.
///
/// Bind at MD or MC `end_of_step` (default), or call `sample(frame)` once on a
/// fixed host. Standalone snapshots use reduced LJ units with k_B = 1.
/// A driver sets the run unit system at build time.
class Widom : public Observer
{
  public:
    /// @brief Construct a cut-and-shifted LJ Widom estimator.
    /// @param temperature_K Host temperature [temperature].
    /// @param epsilon_ev LJ ε [energy].
    /// @param sigma_a LJ σ [length].
    /// @param cutoff_a Cutoff [length].
    /// @param n_trials Ghost insertions per launch/sample.
    /// @param seed RNG seed.
    Widom(double temperature_K, double epsilon_ev, double sigma_a, double cutoff_a, int n_trials = 1000,
          std::uint64_t seed = 1);

    /// @brief Construct a hard-sphere Widom estimator.
    /// @param temperature_K Host temperature [temperature].
    /// @param diameter_a Hard-sphere diameter σ [length].
    /// @param n_trials Ghost insertions per launch/sample.
    /// @param seed RNG seed.
    /// @param tag Must be WidomPotential::hard_sphere.
    Widom(double temperature_K, double diameter_a, int n_trials, std::uint64_t seed, WidomPotential tag);

    /// @return Host temperature [temperature].
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Ghost insertions per sample.
    [[nodiscard]] int n_trials() const { return n_trials_; }
    /// @return Seed of the insertion positions.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    /// @return Interaction of the ghost particle.
    [[nodiscard]] WidomPotential potential() const { return potential_; }
    /// @return LJ well depth [energy], 0 for a hard sphere.
    [[nodiscard]] double epsilon() const { return epsilon_; }
    /// @return LJ σ or hard-sphere diameter [length].
    [[nodiscard]] double sigma() const { return sigma_; }
    /// @return LJ cutoff or hard-sphere diameter [length].
    [[nodiscard]] double cutoff() const { return cutoff_; }

    /// @brief This analysis consumes a complete system, not a spatial shard.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "widom"; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // Prefer explicit bind for dual MD/MC; defaults cover MD end_of_step.
        // Sampling: users also `on(sampling::Phase::end_of_step).add_ref(*this)`.
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +50)};
    }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Sample insertions on a host Frame without a full Driver.
    /// @param frame Host configuration (positions + box); not modified.
    void sample(const Frame& frame);

    /// @brief Clear totals and restart the seeded insertion sequence.
    void reset();

    /// @brief Excess chemical potential μ_ex [energy].
    /// @return −kT ln⟨e^{−βΔU}⟩; NaN until a finite insertion energy is sampled.
    [[nodiscard]] double mu_ex() const;

    /// @brief Running average ⟨exp(−β ΔU)⟩ (dimensionless).
    /// @return Mean weight or zero before sampling. Finite energies can give
    ///         zero or infinity by rounding without affecting mu_ex().
    [[nodiscard]] double boltzmann_avg() const;

    /// @brief Number of ghost insertions accumulated so far.
    /// @return Attempts since reset, including overlaps.
    [[nodiscard]] long long n_insertions() const { return n_insertions_; }

  private:
    // Share the snapshot RNG and running statistics.
    friend class cuda::Widom;
    double boltz_ = 1.0; ///< The run's boltz, cached at build().
    void validate_params_() const;
    void validate_snapshot_(const Frame& frame) const;
    void accumulate_frame_(const Frame& frame, bool snapshot);

    double temperature_;
    int n_trials_;
    std::uint64_t seed_;
    WidomPotential potential_;
    double epsilon_;
    double sigma_;
    double cutoff_;
    double v_shift_ = 0; ///< Hard LJ at cutoff [energy].
    std::mt19937_64 rng_{1};
    long long n_insertions_ = 0;
    observe::internal::WidomWeights weights_{};
};

} // namespace cpu
} // namespace ATV
